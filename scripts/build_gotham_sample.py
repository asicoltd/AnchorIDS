"""
Build 10s Chronological Multigraphs from GothamDataset2025 Packet CSVs
======================================================================
Reads the first 8 processed packet CSVs, aggregates into 10-second flows
matching the 15-D EDGE_COLS schema, and applies per-CSV chronological splitting
(60% Train | 60s Purge | 20% Val | 60s Purge | 20% Test, train capped at 25K/win).
"""

import os
import glob
import json
import pickle
import time
import argparse
import polars as pl
import torch
from torch_geometric.data import Data

EDGE_COLS = [
    "in_pkts", "out_pkts", "in_bytes", "out_bytes", "dur",
    "min_ip_pkt_len", "max_ip_pkt_len", "pkt_size_mean",
    "src_port", "dst_port", "tcp_win_in", "tcp_win_out",
    "client_tcp_flags", "server_tcp_flags", "proto",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dir", required=True, help="Path to GothamDataset2025/processed")
    ap.add_argument("--out_dir", default=os.path.join("datasets", "gotham_10s", "graphs"))
    ap.add_argument("--num_csvs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))[: args.num_csvs]
    print(f"Loading {len(files)} GothamDataset2025 CSVs...")

    dfs = [
        pl.read_csv(fp, infer_schema_length=2000, ignore_errors=True).with_columns(pl.lit(i).alias("csv_idx"))
        for i, fp in enumerate(files)
    ]
    raw = pl.concat(dfs, how="diagonal_relaxed")
    raw = raw.filter(pl.col("ip.src").is_not_null() & pl.col("ip.dst").is_not_null() & pl.col("label").is_not_null())
    raw = raw.filter(pl.col("label") != "Unknown")
    raw = raw.with_columns([
        pl.col("frame.time").str.slice(0, 20).str.strptime(pl.Datetime, "%b %d, %Y %H:%M:%S", strict=False).dt.epoch("s").alias("ts"),
        pl.col("frame.len").cast(pl.Float32).fill_null(0.0).alias("plen"),
        pl.col("ip.ttl").cast(pl.Float32).fill_null(64.0).alias("ttl"),
        pl.col("ip.proto").cast(pl.Float32).fill_null(6.0).alias("proto"),
        (pl.coalesce([pl.col("tcp.srcport").cast(pl.Float32), pl.col("udp.srcport").cast(pl.Float32)]).fill_null(0.0).log1p() / 11.1).alias("src_port"),
        (pl.coalesce([pl.col("tcp.dstport").cast(pl.Float32), pl.col("udp.dstport").cast(pl.Float32)]).fill_null(0.0).log1p() / 11.1).alias("dst_port"),
        pl.col("tcp.window_size_value").cast(pl.Float32).fill_null(0.0).alias("win"),
    ]).filter(pl.col("ts").is_not_null())

    raw = raw.with_columns(((pl.col("ts") // 10) * 10).alias("win_10s"))
    flows = raw.group_by(["csv_idx", "win_10s", "ip.src", "ip.dst", "src_port", "dst_port", "proto"]).agg([
        pl.len().cast(pl.Float32).alias("in_pkts"),
        pl.lit(0.0, dtype=pl.Float32).alias("out_pkts"),
        pl.col("plen").sum().cast(pl.Float32).alias("in_bytes"),
        pl.lit(0.0, dtype=pl.Float32).alias("out_bytes"),
        (pl.col("ts").max() - pl.col("ts").min()).cast(pl.Float32).clip(lower_bound=1e-3).alias("dur"),
        pl.col("plen").min().cast(pl.Float32).alias("min_ip_pkt_len"),
        pl.col("plen").max().cast(pl.Float32).alias("max_ip_pkt_len"),
        pl.col("plen").mean().cast(pl.Float32).alias("pkt_size_mean"),
        pl.col("win").mean().cast(pl.Float32).alias("tcp_win_in"),
        pl.lit(0.0, dtype=pl.Float32).alias("tcp_win_out"),
        pl.lit(0.0, dtype=pl.Float32).alias("client_tcp_flags"),
        pl.lit(0.0, dtype=pl.Float32).alias("server_tcp_flags"),
        pl.col("ttl").mean().cast(pl.Float32).alias("mean_ttl"),
        pl.col("label").mode().first().alias("label"),
    ]).sort(["csv_idx", "win_10s"])

    cnames = sorted(flows["label"].unique().to_list())
    if "Benign" in cnames:
        cnames.remove("Benign")
        cnames = ["Benign"] + cnames
    c2i = {c: i for i, c in enumerate(cnames)}
    print(f"Aggregated {len(flows):,} flows | Classes ({len(cnames)}): {cnames}")

    split_windows = {"train": set(), "val": set(), "test": set()}
    for csv_idx in flows["csv_idx"].unique().to_list():
        wins = sorted(flows.filter(pl.col("csv_idx") == csv_idx)["win_10s"].unique().to_list())
        n_w = len(wins)
        tr_end = max(1, int(0.60 * n_w))
        va_start = tr_end + 6
        va_end = va_start + max(1, int(0.20 * n_w))
        te_start = va_end + 6
        split_windows["train"].update((csv_idx, w) for w in wins[:tr_end])
        split_windows["val"].update((csv_idx, w) for w in wins[va_start:va_end])
        split_windows["test"].update((csv_idx, w) for w in wins[te_start:])

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "class_names.json"), "w") as f:
        json.dump({"class_names": cnames}, f, indent=2)

    part_by_win = flows.partition_by(["csv_idx", "win_10s"], as_dict=True)
    tr_x_list = []
    split_graphs = {"train": [], "val": [], "test": []}

    for w_key, wdf in part_by_win.items():
        w_val = (int(w_key[0]), int(w_key[1]))
        sp = "train" if w_val in split_windows["train"] else ("val" if w_val in split_windows["val"] else ("test" if w_val in split_windows["test"] else None))
        if sp is None:
            continue
        if sp == "train" and len(wdf) > 25000:
            wdf = wdf.sample(n=25000, seed=42)
        ips = list(set(wdf["ip.src"].to_list()) | set(wdf["ip.dst"].to_list()))
        ip2id = {ip: idx for idx, ip in enumerate(ips)}
        src = torch.tensor([ip2id[s] for s in wdf["ip.src"].to_list()], dtype=torch.long)
        dst = torch.tensor([ip2id[d] for d in wdf["ip.dst"].to_list()], dtype=torch.long)
        ei = torch.stack([src, dst], dim=0)
        ea = torch.tensor(wdf.select(EDGE_COLS).to_numpy(), dtype=torch.float32)
        y = torch.tensor([c2i[l] for l in wdf["label"].to_list()], dtype=torch.long)
        N = len(ips)
        x = torch.zeros((N, 8), dtype=torch.float32)
        ones = torch.ones(len(src), dtype=torch.float32)
        x[:, 0].index_add_(0, dst, ones)
        x[:, 1].index_add_(0, src, ones)
        x[:, 2] = x[:, 0]
        x[:, 3] = x[:, 1]
        x[:, 4].index_add_(0, dst, ea[:, 0])
        x[:, 5].index_add_(0, src, ea[:, 0])
        x[:, 6] = (x[:, 0] + x[:, 1]) / max(1, len(src))
        x[:, 7] = 64.0
        g = Data(x=x, edge_index=ei, edge_attr=ea, edge_y=y, y=y)
        split_graphs[sp].append(g)
        if sp == "train":
            tr_x_list.append(x)

    tr_x = torch.cat(tr_x_list, dim=0)
    xm, xs = tr_x.mean(0), tr_x.std(0).clamp(min=1e-6)
    for sp in ["train", "val", "test"]:
        for g in split_graphs[sp]:
            g.x = (g.x - xm) / xs
        with open(os.path.join(args.out_dir, f"{sp}_graphs.pkl"), "wb") as f:
            pickle.dump(split_graphs[sp], f)
        print(f"  {sp}: {len(split_graphs[sp])} graphs, {sum(g.y.numel() for g in split_graphs[sp]):,} flows")
    print(f"Done in {time.time()-t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
