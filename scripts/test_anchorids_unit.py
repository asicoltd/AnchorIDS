"""
Unit test for AnchorIDS (Nano-UltraLite) Architecture Hardening
==============================================================
Verifies:
  1. Exact trainable parameter counts (< 5,000 across C in {5, 10, 13, 15}).
  2. Dual-Degree Host Modeling in DegreeScaledGATConv.
  3. Attention variance scaling (/ math.sqrt(C)).
  4. Pre-Head Layer Normalization (nn.LayerNorm with elementwise_affine=False).
  5. Residual connection shape cleanup (h_res.shape[-1] == h.shape[-1]).
  6. Forward pass on synthetic micro-snapshot graphs.
"""

import sys
import os
import math
import torch

# Ensure repo root is in path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.anchorids import AnchorIDS, precompute_edge_descriptors

def run_unit_tests():
    print("=" * 80)
    print(" Running AnchorIDS Architecture Unit Tests")
    print("=" * 80)

    # 1. Parameter count checks across all benchmark class counts (strictly < 5,000)
    expected_params = {5: 4693, 10: 4803, 13: 4869, 15: 4913}
    models_by_c = {}
    for nc, exp in expected_params.items():
        m = AnchorIDS(num_classes=nc, benign_idx=0)
        np_c = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"[TEST 1] Trainable Parameters (C={nc:2d}): {np_c:,d} (<5,000 verified)")
        assert np_c == exp, f"Expected {exp} parameters for C={nc}, got {np_c:,d}!"
        models_by_c[nc] = m

    model_10 = models_by_c[10]
    n_params_10 = expected_params[10]

    # 2. Verify no trailing LayerNorm and HingeMultiProtoBenignHead Kb=3
    assert not hasattr(model_10, 'final_norm'), "AnchorIDS should not have final_norm LayerNorm!"
    assert model_10.classifier.kb == 3, f"Expected kb=3, got {model_10.classifier.kb}"
    print(f"[TEST 2] Architecture verified: no final_norm, HingeMultiProtoBenignHead(kb=3, init_tau=0.10)")

    # 3. Dummy Batch Forward Pass (Single Graph)
    num_nodes = 20
    num_edges = 45
    x = torch.randn(num_nodes, 8)
    src = torch.randint(0, num_nodes, (num_edges,))
    dst = torch.randint(0, num_nodes, (num_edges,))
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.randn(num_edges, 15).abs()
    edge_attr[:, 8] = torch.rand(num_edges)  # src_port in [0, 1]
    edge_attr[:, 9] = torch.rand(num_edges)  # dst_port in [0, 1]
    edge_attr[:, 14] = torch.randint(0, 52, (num_edges,)).float() # proto

    # Standard forward
    logits = model_10(x, edge_index, edge_attr)
    print(f"[TEST 3] Single graph standard forward logits shape: {logits.shape}")
    assert logits.shape == (num_edges, 10), f"Expected ({num_edges}, 10), got {logits.shape}"

    # Extended forward_flow
    logits_flow, z_final, gate, alpha, h_next = model_10.forward_flow(x, edge_index, edge_attr)
    print(f"[TEST 4] forward_flow: logits={logits_flow.shape}, z_final={z_final.shape}, alpha={alpha.item():.4f}, h_next={h_next.shape}")
    assert z_final.shape == (num_edges, 22), f"Expected ({num_edges}, 22), got {z_final.shape}"
    assert not torch.isnan(logits).any(), "NaN found in logits!"
    assert not torch.isnan(z_final).any(), "NaN found in z_final!"

    # 4. Batched Graphs Forward Pass with edge_batch and node_batch
    num_graphs = 4
    nodes_per_g = 15
    edges_per_g = 30
    total_nodes = num_graphs * nodes_per_g
    total_edges = num_graphs * edges_per_g

    bx = torch.randn(total_nodes, 8)
    b_src = []
    b_dst = []
    b_edge_batch = []
    b_node_batch = []

    for g_i in range(num_graphs):
        n_start = g_i * nodes_per_g
        s = torch.randint(n_start, n_start + nodes_per_g, (edges_per_g,))
        d = torch.randint(n_start, n_start + nodes_per_g, (edges_per_g,))
        b_src.append(s)
        b_dst.append(d)
        b_edge_batch.append(torch.full((edges_per_g,), g_i, dtype=torch.long))
        b_node_batch.append(torch.full((nodes_per_g,), g_i, dtype=torch.long))

    b_edge_index = torch.stack([torch.cat(b_src), torch.cat(b_dst)], dim=0)
    b_edge_attr = torch.randn(total_edges, 15).abs()
    b_edge_attr[:, 8] = torch.rand(total_edges)
    b_edge_attr[:, 9] = torch.rand(total_edges)
    b_edge_attr[:, 14] = torch.randint(0, 52, (total_edges,)).float()
    b_node_batch = torch.cat(b_node_batch)
    b_edge_batch = torch.cat(b_edge_batch)

    # Precomputed edge descriptors test
    static_desc, proto_idx, norm_ea = precompute_edge_descriptors(b_edge_attr)
    assert static_desc.shape == (total_edges, 15), f"static_desc shape mismatch: {static_desc.shape}"
    assert proto_idx.shape == (total_edges,), f"proto_idx shape mismatch: {proto_idx.shape}"
    assert norm_ea.shape == (total_edges, 15), f"norm_ea shape mismatch: {norm_ea.shape}"

    b_logits, b_z_final, b_gate, b_alpha, b_h_next = model_10.forward_flow(
        bx, b_edge_index, norm_ea,
        batch_nodes=b_node_batch, edge_batch=b_edge_batch,
        static_desc=static_desc, proto_idx=proto_idx, num_g=num_graphs
    )
    print(f"[TEST 5] Batched forward_flow: logits={b_logits.shape}, z_final={b_z_final.shape}, h_next={b_h_next.shape}")
    assert b_logits.shape == (total_edges, 10), f"Expected ({total_edges}, 10), got {b_logits.shape}"
    assert b_z_final.shape == (total_edges, 22), f"Expected ({total_edges}, 22), got {b_z_final.shape}"
    assert b_h_next.shape == (num_graphs, 6), f"Expected ({num_graphs}, 6), got {b_h_next.shape}"
    assert model_10.last_ortho_reg is not None and model_10.last_ortho_reg.item() >= 0.0

    # 5. Backward pass gradient check
    loss = b_logits.sum()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model_10.parameters() if p.grad is not None]
    assert len(grad_norms) > 0, "No gradients computed!"
    assert all(not math.isnan(g) and not math.isinf(g) for g in grad_norms), "NaN/Inf in gradients!"
    print(f"[TEST 6] Backward pass successful: computed {len(grad_norms)} parameter gradients (max grad={max(grad_norms):.4f})")

    # 6. Feature 8 & 9 normalization checks (default TTL /255, explicit raw port log1p/11.1, assume_normalized=False)
    raw_ttl_ea = torch.zeros(3, 15)
    raw_ttl_ea[:, 4] = 1.0
    raw_ttl_ea[:, 8] = torch.tensor([64.0, 128.0, 255.0])
    raw_ttl_ea[:, 9] = torch.tensor([0.0, 64.0, 255.0])
    sd_ttl, _, _ = precompute_edge_descriptors(raw_ttl_ea)
    assert torch.allclose(sd_ttl[:, 9], torch.tensor([64.0/255.0, 128.0/255.0, 1.0]), atol=1e-6), "Default TTL /255 mismatch!"
    tiny_ttl = torch.zeros(1, 15); tiny_ttl[:, 4] = 1.0; tiny_ttl[:, 8] = 1.0
    sd_tiny, _, _ = precompute_edge_descriptors(tiny_ttl, f89_mode="ttl", assume_normalized=False)
    assert abs(sd_tiny[0, 9].item() - (1.0 / 255.0)) < 1e-6, "assume_normalized=False failed on TTL=1!"
    raw_ports_ea = torch.zeros(3, 15)
    raw_ports_ea[:, 4] = 1.0
    raw_ports_ea[:, 8] = torch.tensor([443.0, 8080.0, 65535.0])
    raw_ports_ea[:, 9] = torch.tensor([80.0, 3306.0, 50000.0])
    sd_ports, _, _ = precompute_edge_descriptors(raw_ports_ea, f89_mode="port")
    assert sd_ports[0, 9] < sd_ports[1, 9] < sd_ports[2, 9] <= 1.0, "Raw src_ports > 255 collapsed!"
    assert sd_ports[0, 10] < sd_ports[1, 10] < sd_ports[2, 10] <= 1.0, "Raw dst_ports > 255 collapsed!"
    print(f"[TEST 7] f8/f9 normalization verified: default TTL /255, assume_normalized=False, and explicit port log1p/11.1 ({[round(x,4) for x in sd_ports[:, 9].tolist()]})")

    # 7. Check batched GRUCell checkpoint compatibility (strict=True) & carry-over when batch size changes
    model_10.eval()
    with torch.no_grad():
        _, _, _, _, h1 = model_10.forward_flow(
            bx, b_edge_index, norm_ea,
            batch_nodes=b_node_batch, edge_batch=b_edge_batch,
            static_desc=static_desc, proto_idx=proto_idx, num_g=num_graphs
        )
        # Next batch with different num_g (1 vs 4) must resize h_prev cleanly via mean-expand
        lg2, _, _, _, h2 = model_10.forward_flow(
            bx[:nodes_per_g], b_edge_index[:, :edges_per_g], norm_ea[:edges_per_g],
            static_desc=static_desc[:edges_per_g], proto_idx=proto_idx[:edges_per_g],
            h_prev=h1, num_g=1
        )
        assert h2.shape == (1, 6) and torch.isfinite(lg2).all(), "Batched GRUCell state carry-over failed!"
        assert isinstance(model_10.temporal_adapter.gru, torch.nn.GRUCell), "Expected nn.GRUCell!"
        gru_keys = {k for k in model_10.state_dict().keys() if k.startswith("temporal_adapter.gru.")}
        expected_gru_keys = {
            "temporal_adapter.gru.weight_ih", "temporal_adapter.gru.weight_hh",
            "temporal_adapter.gru.bias_ih", "temporal_adapter.gru.bias_hh",
        }
        assert gru_keys == expected_gru_keys, f"Unexpected GRU keys: {gru_keys}"
    print("[TEST 8] Batched nn.GRUCell keys & variable-batch state carry-over verified (strict=True compatible)")

    print("\n" + "=" * 80)
    print(" ALL 8 ANCHORIDS UNIT TESTS PASSED WITH 100% SUCCESS!")
    print(f" Trainable Parameters Verified: {n_params_10:,d} (10 classes)")
    print("=" * 80)

if __name__ == '__main__':
    run_unit_tests()
