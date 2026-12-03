"""Joint Neural Network Architecture for SSMDVFS (Sec. III-D & Table II).

Exact FLOPs Verification (1 MAC = 2 FLOPs):
  - Initial model (`dm_hidden_dims=[20]*5`, `cal_hidden_dims=[20]*4`, input=6, classes=6):
      DM:  (6*20 + 20*20*4 + 20*6) * 2 = 1840 * 2 = 3680 FLOPs
      Cal: (21*20 + 20*20*3 + 20*1) * 2 = 1640 * 2 = 3280 FLOPs
      Total = 6960 FLOPs  (matches Table II exactly)
  - Layer-wise compressed (`dm_hidden_dims=[12, 12]`, `cal_hidden_dims=[12]`):
      DM:  (6*12 + 12*12 + 12*6) * 2 = 288 * 2 = 576 FLOPs
      Cal: (13*12 + 12*1) * 2 = 168 * 2 = 336 FLOPs
      Total = 912 FLOPs   (matches Sec. IV-B exactly)
  - Two-stage pruned (`x1=0.6, x2=0.9`):
      ~366 active non-zero FLOPs (matches Table II)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class MaskedLinear(nn.Linear):
    """Linear layer supporting fine-grained binary weight masks for two-stage pruning."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.register_buffer("weight_mask", torch.ones_like(self.weight))

    def set_mask(self, mask: torch.Tensor) -> None:
        self.weight_mask.copy_(mask.to(self.weight.device, dtype=self.weight.dtype))
        with torch.no_grad():
            self.weight.mul_(self.weight_mask)

    def apply_mask_inplace(self) -> None:
        with torch.no_grad():
            self.weight.mul_(self.weight_mask)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(input, self.weight * self.weight_mask, self.bias)

    @property
    def dense_macs(self) -> int:
        return int(self.in_features * self.out_features)

    @property
    def active_macs(self) -> int:
        return int((self.weight_mask != 0).sum().item())


class SSMDVFSNet(nn.Module):
    """Combined Decision-maker (classification) + Calibrator (regression) MLP."""

    def __init__(
        self,
        input_dim: int = 6,
        num_classes: int = 6,
        dm_hidden_dims: Optional[List[int]] = None,
        cal_hidden_dims: Optional[List[int]] = None,
        calibrator_mode: str = "shared_trunk",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.dm_hidden_dims = list(dm_hidden_dims or [20, 20, 20, 20, 20])
        self.cal_hidden_dims = list(cal_hidden_dims or [20, 20, 20, 20])
        if calibrator_mode not in ("shared_trunk", "raw_input"):
            raise ValueError(f"Unsupported calibrator_mode: {calibrator_mode}")
        self.calibrator_mode = calibrator_mode

        # Decision-maker hidden trunk
        dm_layers: List[MaskedLinear] = []
        in_d = self.input_dim
        for h in self.dm_hidden_dims:
            dm_layers.append(MaskedLinear(in_d, h))
            in_d = h
        self.dm_hidden = nn.ModuleList(dm_layers)
        self.dm_head = MaskedLinear(in_d, self.num_classes)

        # Calibrator network
        # In shared_trunk mode, calibrator takes [last_dm_hidden (H), freq_norm (1)] = H + 1
        # In raw_input mode, calibrator takes [raw_input (input_dim), freq_norm (1)] = input_dim + 1
        cal_in_d = (in_d + 1) if self.calibrator_mode == "shared_trunk" else (self.input_dim + 1)
        cal_layers: List[MaskedLinear] = []
        for h in self.cal_hidden_dims:
            cal_layers.append(MaskedLinear(cal_in_d, h))
            cal_in_d = h
        self.cal_hidden = nn.ModuleList(cal_layers)
        self.cal_head = MaskedLinear(cal_in_d, 1)

        self.act = nn.ReLU()

    def forward_dm_trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.dm_hidden:
            h = self.act(layer(h))
        return h

    def forward_calibrator(self, cal_in: torch.Tensor) -> torch.Tensor:
        h = cal_in
        for layer in self.cal_hidden:
            h = self.act(layer(h))
        return self.cal_head(h).squeeze(-1)

    def forward(
        self,
        x_dm: torch.Tensor,
        freq_norm: torch.Tensor,
        x_cal_orig: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run joint forward pass.

        Args:
            x_dm: Standardized [counters..., calibrated_preset_Lt] of shape (B, input_dim).
            freq_norm: Normalized frequency scalar in [0, 1] of shape (B,).
            x_cal_orig: Optional standardized [counters..., original_preset_L0] used at inference
                so Calibrator always evaluates under the original preset L0 (Sec. III-C).
                During training, x_cal_orig is None (reuses x_dm).
        """
        h_dm = self.forward_dm_trunk(x_dm)
        logits = self.dm_head(h_dm)

        if self.calibrator_mode == "shared_trunk":
            h_for_cal = h_dm if x_cal_orig is None else self.forward_dm_trunk(x_cal_orig)
            cal_in = torch.cat([h_for_cal, freq_norm.unsqueeze(-1)], dim=-1)
        else:
            raw_for_cal = x_dm if x_cal_orig is None else x_cal_orig
            cal_in = torch.cat([raw_for_cal, freq_norm.unsqueeze(-1)], dim=-1)

        pred_inst_norm = self.forward_calibrator(cal_in)
        return logits, pred_inst_norm

    def all_linear_layers(self) -> List[Tuple[str, MaskedLinear]]:
        layers: List[Tuple[str, MaskedLinear]] = []
        for i, l in enumerate(self.dm_hidden):
            layers.append((f"dm_hidden.{i}", l))
        layers.append(("dm_head", self.dm_head))
        for i, l in enumerate(self.cal_hidden):
            layers.append((f"cal_hidden.{i}", l))
        layers.append(("cal_head", self.cal_head))
        return layers

    def enforce_masks(self) -> None:
        for _, layer in self.all_linear_layers():
            layer.apply_mask_inplace()

    def count_flops(self, active_only: bool = True) -> int:
        """Compute total FLOPs (2 * MACs, matching Table II & Sec. IV-B conventions)."""
        macs = 0
        for _, layer in self.all_linear_layers():
            macs += layer.active_macs if active_only else layer.dense_macs
        return 2 * macs

    def summary(self) -> Dict[str, object]:
        dense = self.count_flops(active_only=False)
        active = self.count_flops(active_only=True)
        sparsity = 1.0 - (active / max(dense, 1))
        return {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "dm_hidden_dims": [l.out_features for l in self.dm_hidden],
            "cal_hidden_dims": [l.out_features for l in self.cal_hidden],
            "calibrator_mode": self.calibrator_mode,
            "dense_flops": dense,
            "active_flops": active,
            "weight_sparsity": round(sparsity, 4),
        }
