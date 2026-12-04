"""
benchmark_inference.py
======================
Measures standalone inference latency (us/flow), throughput (M flows/sec),
and model memory footprint for AnchorIDS on CPU and CUDA GPU (if available)
using synthetic 10-second micro-snapshot batches.
"""

import os
import sys
import time
import argparse
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.anchorids import AnchorIDS, precompute_edge_descriptors


def make_synthetic_batch(num_graphs: int, nodes_per_g: int, edges_per_g: int, device: torch.device):
    total_nodes = num_graphs * nodes_per_g
    total_edges = num_graphs * edges_per_g
    x = torch.randn(total_nodes, 8, device=device)
    src_list, dst_list, eb_list, nb_list = [], [], [], []
    for g in range(num_graphs):
        off = g * nodes_per_g
        src_list.append(torch.randint(off, off + nodes_per_g, (edges_per_g,), device=device))
        dst_list.append(torch.randint(off, off + nodes_per_g, (edges_per_g,), device=device))
        eb_list.append(torch.full((edges_per_g,), g, dtype=torch.long, device=device))
        nb_list.append(torch.full((nodes_per_g,), g, dtype=torch.long, device=device))
    edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0)
    raw_ea = torch.randn(total_edges, 15, device=device).abs()
    raw_ea[:, 4] = raw_ea[:, 4].clamp(min=1e-3)
    raw_ea[:, 8] = torch.rand(total_edges, device=device)
    raw_ea[:, 9] = torch.rand(total_edges, device=device)
    raw_ea[:, 14] = torch.randint(0, 52, (total_edges,), device=device).float()
    static_desc, proto_idx, norm_ea = precompute_edge_descriptors(raw_ea)
    return x, edge_index, norm_ea, torch.cat(nb_list), torch.cat(eb_list), static_desc, proto_idx, raw_ea, total_edges


@torch.no_grad()
def bench_device(device: torch.device, num_classes: int, bidir_gat: bool,
                 num_graphs: int, nodes_per_g: int, edges_per_g: int,
                 warmup: int, iters: int):
    model = AnchorIDS(num_classes=num_classes, benign_idx=0, bidir_gat=bidir_gat).to(device).eval()
    params = model.total_params()
    batch = make_synthetic_batch(num_graphs, nodes_per_g, edges_per_g, device)
    x, ei, ea, bn, eb, sd, pidx, raw_ea, total_edges = batch

    for _ in range(warmup):
        precompute_edge_descriptors(raw_ea)
        model.forward_flow(x, ei, ea, batch_nodes=bn, edge_batch=eb,
                           static_desc=sd, proto_idx=pidx, num_g=num_graphs)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t_p0 = time.perf_counter()
    for _ in range(iters):
        precompute_edge_descriptors(raw_ea)
    if device.type == "cuda":
        torch.cuda.synchronize()
    prep_elapsed = time.perf_counter() - t_p0

    t0 = time.perf_counter()
    for _ in range(iters):
        model.forward_flow(x, ei, ea, batch_nodes=bn, edge_batch=eb,
                           static_desc=sd, proto_idx=pidx, num_g=num_graphs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    flows = total_edges * iters
    prep_us = (prep_elapsed / flows) * 1e6
    us_per_flow = (elapsed / flows) * 1e6
    e2e_us = prep_us + us_per_flow
    m_flows_sec = (flows / elapsed) / 1e6
    e2e_m_flows_sec = (flows / (prep_elapsed + elapsed)) / 1e6
    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return {
        "device": str(device),
        "params": params,
        "fp32_kb": round(params * 4 / 1024, 2),
        "fp16_kb": round(params * 2 / 1024, 2),
        "int8_kb": round(params / 1024, 2),
        "prep_us": round(prep_us, 4),
        "us_per_flow": round(us_per_flow, 4),
        "e2e_us": round(e2e_us, 4),
        "m_flows_sec": round(m_flows_sec, 3),
        "e2e_m_flows_sec": round(e2e_m_flows_sec, 3),
        "peak_vram_mb": round(peak_mb, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark AnchorIDS inference latency & throughput")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--graphs", type=int, default=32)
    parser.add_argument("--nodes", type=int, default=45)
    parser.add_argument("--edges", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    print(f"Benchmarking AnchorIDS (C={args.num_classes}, batch={args.graphs}x{args.edges}={args.graphs*args.edges} flows/step)")
    cpu_res = bench_device(torch.device("cpu"), args.num_classes, False, args.graphs, args.nodes, args.edges, args.warmup, min(args.iters, 30))
    print(f"  CPU : {cpu_res['params']}p ({cpu_res['fp32_kb']} KB FP32 / {cpu_res['fp16_kb']} KB FP16 / {cpu_res['int8_kb']} KB INT8)")
    print(f"        model-only={cpu_res['us_per_flow']} us/flow ({cpu_res['m_flows_sec']} M/s) | prep={cpu_res['prep_us']} us/flow | e2e={cpu_res['e2e_us']} us/flow ({cpu_res['e2e_m_flows_sec']} M/s)")

    if torch.cuda.is_available():
        gpu_res = bench_device(torch.device("cuda"), args.num_classes, False, args.graphs, args.nodes, args.edges, args.warmup, args.iters)
        print(f"  CUDA: {gpu_res['params']}p | model-only={gpu_res['us_per_flow']} us/flow ({gpu_res['m_flows_sec']} M/s) | prep={gpu_res['prep_us']} us/flow | e2e={gpu_res['e2e_us']} us/flow ({gpu_res['e2e_m_flows_sec']} M/s) | Peak VRAM={gpu_res['peak_vram_mb']} MB")


if __name__ == "__main__":
    main()
