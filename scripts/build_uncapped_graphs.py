"""
AnchorIDS Uncapped 10s Inductive Graph Generation Pipeline
==========================================================
Creates completely UNCAPPED (MAX_EDGES=None, zero flow drops) 10-second
micro-snapshot graphs in `<out_dir>/<Dataset>_uncapped_10s/graphs/` (default: `<repo>/datasets/`).

Features:
  - ZERO MAX_EDGES truncation on Train, Val, and Test (100% of raw flows retained)
  - 10-second micro-snapshots (1 non-empty 10s window = 1 PyG Data graph)
  - 15-D edge features (with L4_SRC_PORT & L4_DST_PORT) + 8-D node features
  - Supports two zero-leakage split protocols:
      1. 'block_1h_30_15_15' (default): Active 1-hour blocks (360 x 10s windows)
         split chronologically per block into 29m Train | 1m Purge | 14m Val | 1m Purge | 15m Test
      2. 'global_60_20_20': Strict global chronological 60/20/20 split with 60s purge buffers
  - Train-only Z-score normalization statistics saved to norm_stats.json
"""

import os
import sys
import gc
import time
import json
import pickle
import argparse
from typing import Tuple, List, Dict, Any, Optional
from collections import Counter
import numpy as np
import polars as pl
import torch
from torch_geometric.data import Data

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW_DIR = os.environ.get("ANCHORIDS_RAW_DIR", os.path.join(REPO_ROOT, "raw_data"))
DEFAULT_OUT_DIR = os.environ.get("ANCHORIDS_OUT_DIR", os.path.join(REPO_ROOT, "datasets"))
CLASS_MAP_DIR = os.path.join(REPO_ROOT, "metadata", "class_mappings")

PURGE_SEC = 60.0
WINDOW_SEC = 10
SPLIT_FRACS = (0.60, 0.20, 0.20)

EDGE_COLS = [
    "in_pkts", "out_pkts", "in_bytes", "out_bytes", "dur",
    "min_ip_pkt_len", "max_ip_pkt_len", "pkt_size_mean",
    "src_port", "dst_port", "tcp_win_in", "tcp_win_out",
    "client_tcp_flags", "server_tcp_flags", "proto",
]

NODE_COLS = [
    "in_degree", "out_degree", "in_flow_cnt", "out_flow_cnt",
    "in_pkts", "out_pkts", "flow_concentration", "mean_ttl",
]

DATASET_CONFIGS = {
    "Edge-IIoTset": {
        "type": "edge_iiotset",
        "rel_csv": os.path.join("Edge-IIoTset", "DNN-EdgeIIoT-dataset.csv"),
        "out_subdir": "EdgeIIoTset_uncapped_10s",
        "class_meta_src": os.path.join(CLASS_MAP_DIR, "edge_iiotset.json"),
    },
    "NF-UNSW-NB15": {
        "type": "netflow",
        "rel_csv": os.path.join("NF-UNSW-NB15-v3", "NF-UNSW-NB15-v3.csv"),
        "out_subdir": "NFUNSW_NB15_uncapped_10s",
        "class_meta_src": os.path.join(CLASS_MAP_DIR, "nf_unsw_nb15.json"),
    },
    "NF-BoT-IoT": {
        "type": "netflow",
        "rel_csv": os.path.join("NF-BoT-IoT-v3", "NF-BoT-IoT-v3.csv"),
        "out_subdir": "NFBoTIoT_uncapped_10s",
        "class_meta_src": os.path.join(CLASS_MAP_DIR, "nf_bot_iot.json"),
    },
    "NF-ToN-IoT": {
        "type": "netflow",
        "rel_csv": os.path.join("NF-ToN-IoT-v3", "NF-ToN-IoT-v3.csv"),
        "out_subdir": "NFToNIoT_uncapped_10s",
        "class_meta_src": os.path.join(CLASS_MAP_DIR, "nf_ton_iot.json"),
    },
    "NF-CSE-CIC-IDS2018": {
        "type": "netflow",
        "rel_csv": os.path.join("NF-CSE-CIC-IDS2018-v3", "NF-CICIDS2018-v3.csv"),
        "out_subdir": "NFCSE_CICIDS2018_uncapped_10s",
        "class_meta_src": os.path.join(CLASS_MAP_DIR, "nf_cse_cic_ids2018.json"),
    },
}


def resolve_dataset_cfg(
    target: str,
    raw_dir: str = DEFAULT_RAW_DIR,
    out_root: str = DEFAULT_OUT_DIR,
    raw_csv_override: Optional[str] = None,
    out_dir_override: Optional[str] = None,
    class_meta_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a portable per-dataset config dict with resolved filesystem paths."""
    base = dict(DATASET_CONFIGS[target])
    base["raw_csv"] = raw_csv_override if raw_csv_override else os.path.join(raw_dir, base["rel_csv"])
    base["out_dir"] = out_dir_override if out_dir_override else os.path.join(out_root, base["out_subdir"], "graphs")
    base["class_meta_src"] = class_meta_override if class_meta_override else base["class_meta_src"]
    return base


def block_1h_chronological_split(
    times: np.ndarray,
    block_windows: int = 360,
    purge_windows: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Splits sorted 10s windows into active 1-hour blocks (360 windows = 60 active min).
    Within each block (chronologically):
      - First 174 windows (~29 min): Train
      - 6 windows (1 min)         : Purge 1
      - Next 84 windows (~14 min) : Val
      - 6 windows (1 min)         : Purge 2
      - Last 90 windows (~15 min) : Test
    """
    order = np.argsort(times, kind="stable")
    N = len(order)
    tr_list, va_list, te_list = [], [], []
    p1_cnt, p2_cnt, num_blocks = 0, 0, 0

    for start in range(0, N, block_windows):
        blk = order[start : min(start + block_windows, N)]
        m = len(blk)
        num_blocks += 1
        if m < 20:
            # Tiny trailing remainder: assign 60/20/20 cleanly
            i1 = max(1, int(0.60 * m))
            i2 = max(i1 + 1, int(0.80 * m))
            tr_list.append(blk[:i1])
            va_list.append(blk[i1:i2])
            te_list.append(blk[i2:])
            continue

        # Standard 30:15:15 proportions with 1-min (6-window) purge buffers
        n_tr = max(1, int(round(m * (174.0 / 360.0))))
        p1 = min(purge_windows, max(0, (m - n_tr) // 4))
        n_va = max(1, int(round(m * (84.0 / 360.0))))
        p2 = min(purge_windows, max(0, (m - n_tr - p1 - n_va) // 2))

        i_p1_end = min(m, n_tr + p1)
        i_va_end = min(m, i_p1_end + n_va)
        i_p2_end = min(m, i_va_end + p2)

        tr_list.append(blk[:n_tr])
        p1_cnt += i_p1_end - n_tr
        va_list.append(blk[i_p1_end:i_va_end])
        p2_cnt += i_va_end - i_p2_end if i_p2_end < i_va_end else (i_p2_end - i_va_end)
        te_list.append(blk[i_p2_end:])

    tr_idx = np.concatenate(tr_list) if tr_list else np.array([], dtype=np.int64)
    va_idx = np.concatenate(va_list) if va_list else np.array([], dtype=np.int64)
    te_idx = np.concatenate(te_list) if te_list else np.array([], dtype=np.int64)

    split_meta = {
        "split_protocol": "block_1h_30_15_15",
        "block_windows": block_windows,
        "purge_windows_per_boundary": purge_windows,
        "num_blocks": num_blocks,
        "total_windows": N,
        "train_count": len(tr_idx),
        "purge1_count": p1_cnt,
        "val_count": len(va_idx),
        "purge2_count": p2_cnt,
        "test_count": len(te_idx),
    }
    return tr_idx, va_idx, te_idx, split_meta


def global_chronological_split(
    times: np.ndarray,
    purge_sec: float = PURGE_SEC,
    split_fracs: Tuple[float, float, float] = SPLIT_FRACS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Strict global forward chronological 60/20/20 split with 60s purge buffers."""
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    N = len(sorted_times)

    idx_tr = min(max(1, int(split_fracs[0] * N)), N - 2)
    t_tr_end = float(sorted_times[idx_tr])
    idx_va_start = int(np.searchsorted(sorted_times, t_tr_end + purge_sec, side="left"))

    idx_va_target = min(max(idx_va_start + 1, int((split_fracs[0] + split_fracs[1]) * N)), N - 1)
    t_va_end = float(sorted_times[idx_va_target])
    idx_te_start = int(np.searchsorted(sorted_times, t_va_end + purge_sec, side="left"))

    tr_idx = order[:idx_tr]
    va_idx = order[idx_va_start:idx_va_target]
    te_idx = order[idx_te_start:]

    split_meta = {
        "split_protocol": "global_60_20_20",
        "purge_sec": purge_sec,
        "total_windows": N,
        "train_count": len(tr_idx),
        "purge1_count": idx_va_start - idx_tr,
        "val_count": len(va_idx),
        "purge2_count": idx_te_start - idx_va_target,
        "test_count": len(te_idx),
    }
    return tr_idx, va_idx, te_idx, split_meta


def build_uncapped_graphs_for_split(
    parts: Dict[tuple, pl.DataFrame],
    sorted_keys: List[tuple],
    indices: np.ndarray,
    src_col: str,
    dst_col: str,
    split_label: str = "split",
) -> List[Data]:
    """Builds 10s micro-snapshot PyG Data graphs with ZERO MAX_EDGES truncation."""
    graphs: List[Data] = []
    t_loop = time.time()
    max_e_seen = 0

    for step, idx in enumerate(indices):
        key = sorted_keys[int(idx)]
        sub = parts[key]
        if len(sub) < 1:
            continue
        if len(sub) > max_e_seen:
            max_e_seen = len(sub)

        srcs = sub[src_col].to_numpy()
        dsts = sub[dst_col].to_numpy()
        all_ips = np.concatenate([srcs, dsts])
        _, inv = np.unique(all_ips, return_inverse=True)
        N = int(inv.max()) + 1
        src_idx = inv[: len(srcs)].astype(np.int64)
        dst_idx = inv[len(srcs) :].astype(np.int64)

        in_pkts = sub["in_pkts"].to_numpy()
        out_pkts = sub["out_pkts"].to_numpy()
        min_ttl = sub["min_ttl"].to_numpy()

        pairs = np.column_stack([src_idx, dst_idx])
        u_pairs = np.unique(pairs, axis=0)

        in_deg = np.bincount(u_pairs[:, 1], minlength=N).astype(np.float32)
        out_deg = np.bincount(u_pairs[:, 0], minlength=N).astype(np.float32)
        in_flows = np.bincount(dst_idx, minlength=N).astype(np.float32)
        out_flows = np.bincount(src_idx, minlength=N).astype(np.float32)
        in_p = np.bincount(dst_idx, weights=in_pkts, minlength=N).astype(np.float32)
        out_p = np.bincount(src_idx, weights=out_pkts, minlength=N).astype(np.float32)
        flow_conc = in_flows / np.clip(in_deg, 1.0, None)
        tot_flows = np.clip(out_flows + in_flows, 1.0, None)
        ttl = (
            np.bincount(src_idx, weights=min_ttl, minlength=N)
            + np.bincount(dst_idx, weights=min_ttl, minlength=N)
        ) / tot_flows

        node_feat = np.column_stack([in_deg, out_deg, in_flows, out_flows, in_p, out_p, flow_conc, ttl]).astype(np.float32)
        edge_feat = sub.select(EDGE_COLS).to_numpy().astype(np.float32)
        edge_index = np.vstack([src_idx, dst_idx]).astype(np.int64)

        g = Data(
            x=torch.from_numpy(node_feat),
            edge_index=torch.from_numpy(edge_index).long(),
            edge_attr=torch.from_numpy(edge_feat),
        )
        g.edge_attack_names = sub["Attack"].to_list()
        g.window_start_unix = float(key[0])
        graphs.append(g)

        if (step + 1) % 5000 == 0:
            print(f"    [{split_label}] {step + 1:,}/{len(indices):,} windows ({time.time() - t_loop:.1f}s)...")

    print(f"  -> {split_label}: {len(graphs):,} graphs built in {time.time() - t_loop:.2f}s [UNCAPPED, max_edges_in_window={max_e_seen:,}]")
    return graphs


def finalize_and_save_splits(
    name: str,
    cfg: Dict[str, Any],
    parts: Dict[tuple, pl.DataFrame],
    sorted_keys: List[tuple],
    src_col: str,
    dst_col: str,
    split_protocol: str,
    t0: float,
):
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    times = np.array([float(k[0]) for k in sorted_keys], dtype=np.float64)
    if split_protocol == "block_1h_30_15_15":
        tr_idx, va_idx, te_idx, split_meta = block_1h_chronological_split(times)
    else:
        tr_idx, va_idx, te_idx, split_meta = global_chronological_split(times)

    print(f"Building UNCAPPED graphs ({split_protocol})...")
    train_graphs = build_uncapped_graphs_for_split(parts, sorted_keys, tr_idx, src_col, dst_col, split_label="TRAIN")
    val_graphs = build_uncapped_graphs_for_split(parts, sorted_keys, va_idx, src_col, dst_col, split_label="VAL")
    test_graphs = build_uncapped_graphs_for_split(parts, sorted_keys, te_idx, src_col, dst_col, split_label="TEST")

    del parts
    gc.collect()

    tr_flows = sum(g.edge_index.size(1) for g in train_graphs)
    va_flows = sum(g.edge_index.size(1) for g in val_graphs)
    te_flows = sum(g.edge_index.size(1) for g in test_graphs)
    tot_flows = tr_flows + va_flows + te_flows

    print(f"\nUncapped Split Summary ({name} | {split_protocol}):")
    print(f"  Train: {len(train_graphs):,} graphs ({tr_flows:,} flows, {tr_flows / tot_flows * 100:.1f}%)")
    print(f"  Val:   {len(val_graphs):,} graphs ({va_flows:,} flows, {va_flows / tot_flows * 100:.1f}%)")
    print(f"  Test:  {len(test_graphs):,} graphs ({te_flows:,} flows, {te_flows / tot_flows * 100:.1f}%)")

    tr_edge = np.concatenate([g.edge_attr.numpy() for g in train_graphs], axis=0)
    tr_node = np.concatenate([g.x.numpy() for g in train_graphs], axis=0)

    norm_stats = {
        "dataset": name,
        "protocol": split_protocol,
        "purge_buffer_sec": PURGE_SEC,
        "micro_snapshot_sec": WINDOW_SEC,
        "max_edges": None,
        "n_edge_feats": len(EDGE_COLS),
        "edge_cols": EDGE_COLS,
        "edge_mean": tr_edge.mean(axis=0).tolist(),
        "edge_std": (tr_edge.std(axis=0) + 1e-8).tolist(),
        "n_node_feats": len(NODE_COLS),
        "node_cols": NODE_COLS,
        "node_mean": tr_node.mean(axis=0).tolist(),
        "node_std": (tr_node.std(axis=0) + 1e-8).tolist(),
        "split_meta": split_meta,
        "flow_counts": {"train": tr_flows, "val": va_flows, "test": te_flows, "total": tot_flows},
    }

    meta_src = cfg["class_meta_src"]
    if os.path.exists(meta_src):
        with open(meta_src, "r") as f:
            meta = json.load(f)
    else:
        tr_attacks = Counter([n for g in train_graphs for n in g.edge_attack_names])
        va_attacks = Counter([n for g in val_graphs for n in g.edge_attack_names])
        te_attacks = Counter([n for g in test_graphs for n in g.edge_attack_names])
        all_classes = sorted(list(set(tr_attacks.keys()) | set(va_attacks.keys()) | set(te_attacks.keys())))
        meta = {
            "dataset": name,
            "class_names": all_classes,
            "num_classes": len(all_classes),
            "benign_idx": all_classes.index("Benign") if "Benign" in all_classes else 0,
        }

    with open(os.path.join(out_dir, "class_names.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(out_dir, "norm_stats.json"), "w") as f:
        json.dump(norm_stats, f, indent=2)

    t_save = time.time()
    print(f"Saving uncapped graph pickles to {out_dir}...")
    with open(os.path.join(out_dir, "train_graphs.pkl"), "wb") as f:
        pickle.dump(train_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(out_dir, "val_graphs.pkl"), "wb") as f:
        pickle.dump(val_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(out_dir, "test_graphs.pkl"), "wb") as f:
        pickle.dump(test_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved in {time.time() - t_save:.2f}s. Total {name} time: {time.time() - t0:.1f}s.")

    del train_graphs, val_graphs, test_graphs, tr_edge, tr_node
    gc.collect()


def process_netflow_dataset(name: str, cfg: Dict[str, Any], split_protocol: str):
    print(f"\n{'=' * 80}\n[{name}] Building UNCAPPED 10s Graphs (15-D Edge / 8-D Node)\n{'=' * 80}")
    t0 = time.time()
    cols = [
        "FLOW_START_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
        "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL",
        "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS",
        "MIN_TTL", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
        "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
        "Attack",
    ]
    print(f"Reading CSV via Polars: {cfg['raw_csv']}...")
    df = pl.read_csv(cfg["raw_csv"], columns=cols)
    print(f"Loaded {len(df):,} flows in {time.time() - t0:.2f}s.")

    df = df.with_columns([
        ((pl.col("FLOW_START_MILLISECONDS") // 10000) * 10).alias("window_sec"),
        pl.col("IN_PKTS").cast(pl.Float32).alias("in_pkts"),
        pl.col("OUT_PKTS").cast(pl.Float32).alias("out_pkts"),
        pl.col("IN_BYTES").cast(pl.Float32).alias("in_bytes"),
        pl.col("OUT_BYTES").cast(pl.Float32).alias("out_bytes"),
        (pl.col("FLOW_DURATION_MILLISECONDS") / 1000.0).clip(upper_bound=10.0).cast(pl.Float32).alias("dur"),
        pl.col("MIN_IP_PKT_LEN").cast(pl.Float32).alias("min_ip_pkt_len"),
        pl.col("MAX_IP_PKT_LEN").cast(pl.Float32).alias("max_ip_pkt_len"),
        ((pl.col("IN_BYTES") + pl.col("OUT_BYTES")) / (pl.col("IN_PKTS") + pl.col("OUT_PKTS")).clip(lower_bound=1)).cast(pl.Float32).alias("pkt_size_mean"),
        (pl.col("L4_SRC_PORT").cast(pl.Float32).log1p() / 11.1).cast(pl.Float32).alias("src_port"),
        (pl.col("L4_DST_PORT").cast(pl.Float32).log1p() / 11.1).cast(pl.Float32).alias("dst_port"),
        pl.col("MIN_TTL").cast(pl.Float32).alias("min_ttl"),
        pl.col("TCP_WIN_MAX_IN").cast(pl.Float32).alias("tcp_win_in"),
        pl.col("TCP_WIN_MAX_OUT").cast(pl.Float32).alias("tcp_win_out"),
        pl.col("CLIENT_TCP_FLAGS").cast(pl.Float32).alias("client_tcp_flags"),
        pl.col("SERVER_TCP_FLAGS").cast(pl.Float32).alias("server_tcp_flags"),
        pl.col("PROTOCOL").cast(pl.Float32).alias("proto"),
    ])

    parts = df.partition_by(["window_sec"], as_dict=True)
    sorted_keys = sorted(parts.keys())
    print(f"Identified {len(sorted_keys):,} unique 10s windows.")
    del df
    gc.collect()

    finalize_and_save_splits(name, cfg, parts, sorted_keys, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", split_protocol, t0)


def process_edge_iiotset(name: str, cfg: Dict[str, Any], split_protocol: str):
    print(f"\n{'=' * 80}\n[{name}] Building UNCAPPED 10s Graphs (15-D Edge / 8-D Node)\n{'=' * 80}")
    t0 = time.time()
    cols = [
        "frame.time", "ip.src_host", "ip.dst_host", "tcp.srcport", "tcp.dstport", "udp.port",
        "tcp.len", "tcp.flags", "icmp.checksum", "Attack_type",
    ]
    print(f"Reading CSV via Polars: {cfg['raw_csv']}...")
    df = pl.read_csv(
        cfg["raw_csv"],
        columns=cols,
        schema_overrides={
            "frame.time": pl.Utf8, "ip.src_host": pl.Utf8, "ip.dst_host": pl.Utf8,
            "tcp.srcport": pl.Utf8, "tcp.dstport": pl.Utf8, "udp.port": pl.Utf8,
            "tcp.len": pl.Utf8, "tcp.flags": pl.Utf8, "icmp.checksum": pl.Utf8,
        },
        ignore_errors=True,
    )
    print(f"Loaded {len(df):,} raw packet frames in {time.time() - t0:.2f}s.")

    df = df.with_columns(df["frame.time"].str.strip_chars().alias("clean_time"))
    df = df.filter(
        pl.col("clean_time").str.starts_with("2021")
        & (~pl.col("ip.src_host").is_in(["0", "0.0", "0.0.0.0", "nan", ""]))
        & (~pl.col("ip.dst_host").is_in(["0", "0.0", "0.0.0.0", "nan", ""]))
    )

    h = pl.col("clean_time").str.slice(5, 2).cast(pl.Int64, strict=False).fill_null(0)
    m = pl.col("clean_time").str.slice(8, 2).cast(pl.Int64, strict=False).fill_null(0)
    s = pl.col("clean_time").str.slice(11, 2).cast(pl.Int64, strict=False).fill_null(0)
    frac = pl.col("clean_time").str.slice(13, 7).cast(pl.Float64, strict=False).fill_null(0.0)
    total_sec = (h * 3600 + m * 60 + s).cast(pl.Float64) + frac
    win_sec = ((h * 3600 + m * 60 + s) // 10) * 10

    df = df.with_columns([
        total_sec.alias("time_sec"),
        win_sec.alias("window_sec"),
        pl.col("tcp.srcport").cast(pl.Float32, strict=False).fill_null(0.0),
        pl.col("tcp.dstport").cast(pl.Float32, strict=False).fill_null(0.0),
        pl.col("udp.port").cast(pl.Float32, strict=False).fill_null(0.0),
        pl.col("tcp.len").cast(pl.Float32, strict=False).fill_null(0.0),
        pl.col("tcp.flags").cast(pl.Float32, strict=False).fill_null(0.0),
        pl.col("icmp.checksum").cast(pl.Float32, strict=False).fill_null(0.0),
    ])

    df = df.with_columns([
        pl.when(pl.col("tcp.srcport") > 0).then(6.0)
        .when(pl.col("udp.port") > 0).then(17.0)
        .when(pl.col("icmp.checksum") > 0).then(1.0)
        .otherwise(0.0).alias("proto"),
        (pl.col("tcp.len") + 40.0).alias("pkt_len"),
        pl.when(pl.col("Attack_type") == "Normal").then(pl.lit("Benign")).otherwise(pl.col("Attack_type")).alias("Attack"),
        (pl.max_horizontal(["tcp.srcport", "udp.port"]).log1p() / 11.1).cast(pl.Float32).alias("src_port"),
        (pl.max_horizontal(["tcp.dstport", "udp.port"]).log1p() / 11.1).cast(pl.Float32).alias("dst_port"),
    ])

    flow_df = df.group_by(["window_sec", "ip.src_host", "ip.dst_host", "proto"]).agg([
        pl.len().cast(pl.Float32).alias("in_pkts"),
        pl.lit(0.0, dtype=pl.Float32).alias("out_pkts"),
        pl.col("pkt_len").sum().cast(pl.Float32).alias("in_bytes"),
        pl.lit(0.0, dtype=pl.Float32).alias("out_bytes"),
        (pl.col("time_sec").max() - pl.col("time_sec").min()).cast(pl.Float32).alias("dur"),
        pl.col("pkt_len").min().cast(pl.Float32).alias("min_ip_pkt_len"),
        pl.col("pkt_len").max().cast(pl.Float32).alias("max_ip_pkt_len"),
        pl.col("pkt_len").mean().cast(pl.Float32).alias("pkt_size_mean"),
        pl.col("src_port").first().alias("src_port"),
        pl.col("dst_port").first().alias("dst_port"),
        pl.lit(64.0, dtype=pl.Float32).alias("min_ttl"),
        pl.lit(0.0, dtype=pl.Float32).alias("tcp_win_in"),
        pl.lit(0.0, dtype=pl.Float32).alias("tcp_win_out"),
        pl.col("tcp.flags").max().cast(pl.Float32).alias("client_tcp_flags"),
        pl.lit(0.0, dtype=pl.Float32).alias("server_tcp_flags"),
        pl.col("Attack").mode().first().alias("Attack"),
    ]).with_columns(pl.col("dur").clip(upper_bound=10.0))

    del df
    gc.collect()

    parts = flow_df.partition_by(["window_sec"], as_dict=True)
    sorted_keys = sorted(parts.keys())
    print(f"Identified {len(sorted_keys):,} unique 10s windows.")
    del flow_df
    gc.collect()

    finalize_and_save_splits(name, cfg, parts, sorted_keys, "ip.src_host", "ip.dst_host", split_protocol, t0)


def main():
    parser = argparse.ArgumentParser(description="Build Uncapped 10s Inductive Graphs")
    parser.add_argument("--dataset", type=str, default="all", choices=["all"] + list(DATASET_CONFIGS.keys()))
    parser.add_argument("--raw_dir", type=str, default=DEFAULT_RAW_DIR,
                        help="Base directory containing raw dataset CSV folders (env: ANCHORIDS_RAW_DIR)")
    parser.add_argument("--raw_csv", type=str, default=None,
                        help="Explicit CSV path for a single --dataset run")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output graphs dir (single dataset) or root output dir (--dataset all; env: ANCHORIDS_OUT_DIR)")
    parser.add_argument("--class_meta", type=str, default=None,
                        help="Optional override path to class_names.json for a single --dataset run")
    parser.add_argument(
        "--split_protocol", type=str, default="block_1h_30_15_15",
        choices=["block_1h_30_15_15", "global_60_20_20"],
        help="Chronological split protocol (default: block_1h_30_15_15)",
    )
    args = parser.parse_args()

    if args.dataset == "all" and (args.raw_csv or args.class_meta):
        parser.error("--raw_csv and --class_meta can only be used with a single --dataset (use --raw_dir / --out_dir for --dataset all).")

    targets = list(DATASET_CONFIGS.keys()) if args.dataset == "all" else [args.dataset]
    out_root = args.out_dir if (args.dataset == "all" and args.out_dir) else DEFAULT_OUT_DIR
    print(f"=== AnchorIDS Uncapped Graph Builder | Targets: {targets} | Protocol: {args.split_protocol} | MAX_EDGES: NONE ===")

    for target in targets:
        cfg = resolve_dataset_cfg(
            target,
            raw_dir=args.raw_dir,
            out_root=out_root,
            raw_csv_override=(args.raw_csv if args.dataset != "all" else None),
            out_dir_override=(args.out_dir if args.dataset != "all" else None),
            class_meta_override=(args.class_meta if args.dataset != "all" else None),
        )
        if not os.path.isfile(cfg["raw_csv"]):
            raise FileNotFoundError(
                f"[{target}] Raw CSV not found: {cfg['raw_csv']}. "
                f"Pass --raw_csv <path> (single dataset) or --raw_dir <dir> / set ANCHORIDS_RAW_DIR."
            )
        if cfg["type"] == "edge_iiotset":
            process_edge_iiotset(target, cfg, args.split_protocol)
        else:
            process_netflow_dataset(target, cfg, args.split_protocol)

    print("\nALL UNCAPPED DATASETS SUCCESSFULLY GENERATED!")


if __name__ == "__main__":
    main()
