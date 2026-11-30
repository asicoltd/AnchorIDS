"""
Unit Test for ContinuousPowerLawFocalLoss (Minority Scaling & Denominator Collapse Fix)
=======================================================================================
Verifies:
  1. Majority class weight anchored at min_clip (0.25).
  2. Rarest class weight reaches max_clip (12.0).
  3. Strict monotonic increase from majority to rarest minority class.
  4. Proper support for list, dict, and torch.Tensor inputs.
  5. Unseen classes (count=0) handled safely (weight=0.0).
  6. Finite loss and valid backward() gradients on GPU/CPU.
"""

import sys
import os
import torch

# Ensure repo root is in path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.loss import ContinuousPowerLawFocalLoss

def run_loss_unit_tests():
    print("=" * 80)
    print(" Running ContinuousPowerLawFocalLoss Unit Tests")
    print("=" * 80)

    # 1. Realistic NF-UNSW-NB15 Class Distribution
    counts = [1800000, 200000, 50000, 10000, 3000, 1200, 800, 300, 150, 50]
    class_names = [
        "Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
        "DoS", "Backdoor", "Shellcode", "Analysis", "Worms"
    ]

    loss_fn = ContinuousPowerLawFocalLoss(
        class_counts=counts,
        alpha=0.35,
        gamma=1.5,
        min_clip=0.25,
        max_clip=12.0
    )

    weights = loss_fn.alpha_weights.tolist()
    print("\n[TEST 1] Power-Law Alpha Weights Breakdown:")
    print(f"  {'Class Name':<16} {'Count':>10} {'Weight':>10}")
    print(f"  {'-'*16} {'-'*10} {'-'*10}")
    for name, c, w in zip(class_names, counts, weights):
        print(f"  {name:<16} {c:>10,d} {w:>10.4f}")

    # Assertions on weight properties
    assert abs(weights[0] - 0.25) < 1e-5, f"Majority weight should be 0.25, got {weights[0]}"
    assert abs(weights[-1] - 12.0) < 1e-5, f"Rarest weight should be 12.0, got {weights[-1]}"
    
    # Check strict monotonic increase
    for i in range(len(weights) - 1):
        assert weights[i] < weights[i+1], (
            f"Strict monotonicity violated at class {i} ({weights[i]:.4f}) vs class {i+1} ({weights[i+1]:.4f})"
        )
    print("\n  -> Strict Monotonic Increase Verified: Zero Denominator Collapse!")
    print(f"  -> Dynamic Focusing Ratio: {weights[-1] / weights[0]:.1f}x (from {weights[0]:.2f} to {weights[-1]:.2f})")

    # 2. Input Type Flexibility Test (dict, tuple, Tensor)
    dict_counts = {i: c for i, c in enumerate(counts)}
    tensor_counts = torch.tensor(counts)
    loss_dict = ContinuousPowerLawFocalLoss(dict_counts, alpha=0.35)
    loss_tensor = ContinuousPowerLawFocalLoss(tensor_counts, alpha=0.35)

    assert torch.allclose(loss_fn.alpha_weights, loss_dict.alpha_weights), "Dict input mismatch!"
    assert torch.allclose(loss_fn.alpha_weights, loss_tensor.alpha_weights), "Tensor input mismatch!"
    print("\n[TEST 2] Input Type Flexibility Verified (List, Dict, Tensor produce identical weights).")

    # 3. Unseen Class Handling Test (count == 0)
    counts_with_unseen = counts + [0]
    loss_unseen = ContinuousPowerLawFocalLoss(counts_with_unseen, alpha=0.35)
    assert loss_unseen.alpha_weights[-1].item() == 0.0, "Unseen class should have weight 0.0!"
    print("[TEST 3] Unseen Class Handling Verified (count=0 -> weight=0.0).")

    # 4. Forward and Backward Pass Gradient Test
    batch_size = 64
    num_classes = len(counts)
    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    targets = torch.randint(0, num_classes, (batch_size,))

    loss_val = loss_fn(logits, targets)
    print(f"\n[TEST 4] Synthetic Forward Loss Value: {loss_val.item():.4f}")
    assert not torch.isnan(loss_val) and not torch.isinf(loss_val), "Loss is NaN/Inf!"
    assert loss_val.item() > 0.0, "Loss must be positive!"

    loss_val.backward()
    assert logits.grad is not None, "Logits gradient is None!"
    assert not torch.isnan(logits.grad).any(), "NaN in logits gradient!"
    grad_norm = logits.grad.norm().item()
    print(f"[TEST 5] Backward Pass Successful (Gradient Norm: {grad_norm:.4f})")
    assert grad_norm > 0.0, "Gradient norm must be non-zero!"

    print("\n" + "=" * 80)
    print(" ALL CONTINUOUS POWER-LAW FOCAL LOSS UNIT TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 80)

if __name__ == '__main__':
    run_loss_unit_tests()
