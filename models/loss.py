"""
AnchorIDS: Continuous Power-Law Focal Loss with Minority Class Scaling
============================================================================
Resolves Reviewer 2 Flaw ("Denominator Collapse"):
  - Eliminates the division of raw power-law weights by mean_seen, which previously
    compressed minority class weights down to ~3.12 while majority was clamped up to 0.25.
  - Implements direct monotonic scaling anchored between min_clip (default 0.25)
    for the majority class and max_clip (default 12.0) for the rarest minority class.
  - Guarantees strict monotonic gradient focusing without arbitrary class tiering.
"""

from typing import Union, List, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousPowerLawFocalLoss(nn.Module):
    """
    Canonical Continuous Power-Law Focal Loss.
    Scales class weights monotonically according to inverse class frequency
    r_c = (max_c / count_c)^alpha anchored between min_clip and max_clip.
    """
    def __init__(
        self,
        class_counts: Union[List[int], Tuple[int, ...], Dict[int, int], torch.Tensor],
        alpha: float = 0.35,
        gamma: float = 1.5,
        min_clip: float = 0.25,
        max_clip: float = 12.0,
        device: torch.device = None,
    ):
        super().__init__()

        # Parameter validation
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if min_clip <= 0.0:
            raise ValueError(f"min_clip must be > 0, got {min_clip}")
        if max_clip <= min_clip:
            raise ValueError(f"max_clip must be > min_clip, got max_clip={max_clip}, min_clip={min_clip}")

        # Parse class_counts from dict, list, tuple, or torch.Tensor
        if isinstance(class_counts, dict):
            if not class_counts:
                raise ValueError("class_counts dict cannot be empty")
            max_k = max(class_counts.keys())
            counts_list = [float(class_counts.get(i, 0)) for i in range(max_k + 1)]
            counts = torch.tensor(counts_list, dtype=torch.float64)
        elif isinstance(class_counts, (list, tuple)):
            if len(class_counts) == 0:
                raise ValueError("class_counts list/tuple cannot be empty")
            counts = torch.tensor(class_counts, dtype=torch.float64)
        elif isinstance(class_counts, torch.Tensor):
            if class_counts.numel() == 0:
                raise ValueError("class_counts tensor cannot be empty")
            counts = class_counts.detach().clone().to(dtype=torch.float64).flatten()
        else:
            raise TypeError(f"Unsupported class_counts type: {type(class_counts)}")

        self.gamma = gamma
        self.alpha = alpha
        self.min_clip = min_clip
        self.max_clip = max_clip

        # Compute per-class power-law alpha weights without denominator collapse
        seen_mask = counts > 0
        weights = torch.ones_like(counts, dtype=torch.float32)

        if seen_mask.any():
            max_c = torch.max(counts[seen_mask])
            ratio = max_c / torch.clamp(counts[seen_mask], min=1.0)
            raw_weights = torch.pow(ratio, alpha)
            max_raw = raw_weights.max()

            if max_raw > 1.0:
                # Monotonic scaling: maps ratio=1.0 -> min_clip, and ratio=max_ratio -> max_clip
                scaled_weights = min_clip + (max_clip - min_clip) * ((raw_weights - 1.0) / (max_raw - 1.0))
            else:
                # Balanced classes
                scaled_weights = torch.full_like(raw_weights, 1.0)

            weights[seen_mask] = torch.clamp(scaled_weights.float(), min=min_clip, max=max_clip)
            weights[~seen_mask] = 0.0

        if device is not None:
            weights = weights.to(device)
        self.register_buffer("alpha_weights", weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward focal loss computation.
        
        Args:
            logits: Predicted class logits [N, num_classes]
            targets: Ground-truth class indices [N]
        """
        if self.alpha_weights.device != logits.device:
            self.alpha_weights = self.alpha_weights.to(logits.device)

        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        # Numerical guard against extreme outliers
        ce_loss = ce_loss.clamp(max=50.0)

        pt = torch.exp(-ce_loss)
        focal_weight = (1.0 - pt).pow(self.gamma)
        alpha_t = self.alpha_weights[targets]

        focal_loss = alpha_t * focal_weight * ce_loss
        return focal_loss.mean()
