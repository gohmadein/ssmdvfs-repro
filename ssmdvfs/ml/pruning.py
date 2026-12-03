"""Two-stage Model Pruning (SSMDVFS Sec. IV-C).

Stage 1 (Fine-grained unstructured pruning):
  Zero out fraction x1 in [0, 1] of the smallest-magnitude weights across linear layers.

Stage 2 (Neuron-level structured pruning):
  Inspect every hidden neuron's weight vector (incoming weights, plus outgoing weights where
  applicable). If its zero-weight ratio >= x2 in [0, 1], structurally remove that neuron
  from the layer and adjust downstream layer input channels accordingly.
"""

from __future__ import annotations

import copy
from typing import List, Tuple

import torch
import torch.nn as nn

from ssmdvfs.ml.model import MaskedLinear, SSMDVFSNet


def apply_fine_grained_pruning(model: SSMDVFSNet, x1: float) -> SSMDVFSNet:
    """Stage 1: Zero out the smallest x1 fraction of weights globally across all linear layers."""
    if not (0.0 <= x1 < 1.0):
        raise ValueError(f"x1 must be in [0, 1), got {x1}")
    pruned = copy.deepcopy(model)
    if x1 == 0.0:
        return pruned

    all_weights = torch.cat(
        [layer.weight.detach().abs().reshape(-1) for _, layer in pruned.all_linear_layers()]
    )
    k = int(round(x1 * all_weights.numel()))
    if k <= 0:
        return pruned
    if k >= all_weights.numel():
        k = all_weights.numel() - 1
    threshold = torch.kthvalue(all_weights, k).values.item()

    for _, layer in pruned.all_linear_layers():
        mask = (layer.weight.detach().abs() > threshold).to(layer.weight.dtype)
        # Keep at least one active weight per output neuron in final heads to avoid dead outputs
        if layer is pruned.dm_head or layer is pruned.cal_head:
            for row in range(mask.shape[0]):
                if mask[row].sum() == 0:
                    best_col = int(layer.weight.detach()[row].abs().argmax().item())
                    mask[row, best_col] = 1.0
        layer.set_mask(mask)

    return pruned


def _slice_linear(
    layer: MaskedLinear,
    keep_in: List[int] | None = None,
    keep_out: List[int] | None = None,
) -> MaskedLinear:
    in_idx = keep_in if keep_in is not None else list(range(layer.in_features))
    out_idx = keep_out if keep_out is not None else list(range(layer.out_features))
    new_layer = MaskedLinear(len(in_idx), len(out_idx), bias=(layer.bias is not None))
    with torch.no_grad():
        w = layer.weight.detach()[out_idx][:, in_idx]
        m = layer.weight_mask.detach()[out_idx][:, in_idx]
        new_layer.weight.copy_(w)
        new_layer.weight_mask.copy_(m)
        if layer.bias is not None and new_layer.bias is not None:
            new_layer.bias.copy_(layer.bias.detach()[out_idx])
    new_layer.apply_mask_inplace()
    return new_layer


def apply_neuron_pruning(model: SSMDVFSNet, x2: float) -> SSMDVFSNet:
    """Stage 2: Structurally remove hidden neurons whose zero-weight fraction >= x2."""
    if not (0.0 < x2 <= 1.0):
        raise ValueError(f"x2 must be in (0, 1], got {x2}")

    # Determine surviving hidden neuron indices for DM hidden layers
    dm_keeps: List[List[int]] = []
    for layer in model.dm_hidden:
        zero_ratio = (layer.weight_mask == 0).float().mean(dim=1)
        keep = [i for i, r in enumerate(zero_ratio.tolist()) if r < x2]
        if not keep:
            # Always retain at least 1 neuron with lowest zero ratio
            keep = [int(zero_ratio.argmin().item())]
        dm_keeps.append(keep)

    # Determine surviving hidden neuron indices for Calibrator hidden layers
    cal_keeps: List[List[int]] = []
    for layer in model.cal_hidden:
        zero_ratio = (layer.weight_mask == 0).float().mean(dim=1)
        keep = [i for i, r in enumerate(zero_ratio.tolist()) if r < x2]
        if not keep:
            keep = [int(zero_ratio.argmin().item())]
        cal_keeps.append(keep)

    compacted = SSMDVFSNet(
        input_dim=model.input_dim,
        num_classes=model.num_classes,
        dm_hidden_dims=[len(k) for k in dm_keeps],
        cal_hidden_dims=[len(k) for k in cal_keeps],
        calibrator_mode=model.calibrator_mode,
    )

    # Rebuild DM hidden layers
    prev_keep: List[int] | None = None
    for i, old_layer in enumerate(model.dm_hidden):
        compacted.dm_hidden[i] = _slice_linear(old_layer, keep_in=prev_keep, keep_out=dm_keeps[i])
        prev_keep = dm_keeps[i]
    compacted.dm_head = _slice_linear(model.dm_head, keep_in=prev_keep, keep_out=None)

    # Rebuild Calibrator layers (preserving appended freq_norm channel at the end!)
    if model.calibrator_mode == "shared_trunk":
        last_dm_dim_old = model.dm_hidden[-1].out_features
        # Keep surviving DM hidden channels + the trailing freq_norm scalar index
        cal_in_keep: List[int] | None = list(dm_keeps[-1]) + [last_dm_dim_old]
    else:
        cal_in_keep = None

    for i, old_layer in enumerate(model.cal_hidden):
        compacted.cal_hidden[i] = _slice_linear(old_layer, keep_in=cal_in_keep, keep_out=cal_keeps[i])
        cal_in_keep = cal_keeps[i]
    compacted.cal_head = _slice_linear(model.cal_head, keep_in=cal_in_keep, keep_out=None)

    return compacted


def two_stage_prune(model: SSMDVFSNet, x1: float = 0.60, x2: float = 0.90) -> Tuple[SSMDVFSNet, dict]:
    """Execute full two-stage pruning (Sec. IV-C) and return (pruned_model, stats)."""
    before_flops = model.count_flops(active_only=True)
    s1 = apply_fine_grained_pruning(model, x1=x1)
    s2 = apply_neuron_pruning(s1, x2=x2)
    after_flops = s2.count_flops(active_only=True)
    stats = {
        "x1": x1,
        "x2": x2,
        "before_flops": before_flops,
        "after_dense_flops": s2.count_flops(active_only=False),
        "after_active_flops": after_flops,
        "compression_ratio": 1.0 - after_flops / max(before_flops, 1),
        "dm_hidden_dims": [l.out_features for l in s2.dm_hidden],
        "cal_hidden_dims": [l.out_features for l in s2.cal_hidden],
    }
    return s2, stats
