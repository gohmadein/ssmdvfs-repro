"""Permutation-based Recursive Feature Elimination (SSMDVFS Sec. IV-A).

Paper description:
  "We employed Recursive Feature Elimination (RFE) to refine the two indirect feature
   categories. RFE works by measuring the impact on model accuracy when a specific
   feature's values are shuffled. A significant decrease in accuracy indicates the
   importance of that feature to the model."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ssmdvfs.ml.dataset import NormalizationStats, SSMDVFSDataset
from ssmdvfs.ml.model import SSMDVFSNet


@dataclass
class RFEResult:
    baseline_acc: float
    baseline_mape: float
    feature_importance: List[Tuple[str, float, float]]  # (name, acc_drop, mape_increase)
    top_features: List[str]


@torch.no_grad()
def evaluate_model(
    model: SSMDVFSNet,
    dataset: SSMDVFSDataset,
    norm_stats: NormalizationStats,
    batch_size: int = 256,
    device: str = "cpu",
    shuffle_feature_idx: int | None = None,
    seed: int = 42,
) -> Tuple[float, float]:
    """Return (classification_accuracy_pct, regression_mape_pct)."""
    model.eval()
    x_all = dataset.x.clone()
    if shuffle_feature_idx is not None:
        rng = np.random.default_rng(seed + shuffle_feature_idx)
        perm = torch.from_numpy(rng.permutation(x_all.shape[0]))
        x_all[:, shuffle_feature_idx] = x_all[perm, shuffle_feature_idx]

    correct = 0
    total = 0
    abs_pct_err_sum = 0.0

    n = x_all.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x_all[start:end].to(device)
        yb = dataset.vf_labels[start:end].to(device)
        fb = dataset.freq_norm[start:end].to(device)
        inst_raw = dataset.inst_raw[start:end].to(device)

        logits, pred_norm = model(xb, fb)
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
        total += int(yb.numel())

        pred_raw = pred_norm * norm_stats.inst_std + norm_stats.inst_mean
        ape = torch.abs(pred_raw - inst_raw) / torch.clamp(torch.abs(inst_raw), min=1.0)
        abs_pct_err_sum += float(ape.sum().item())

    acc_pct = 100.0 * correct / max(total, 1)
    mape_pct = 100.0 * abs_pct_err_sum / max(total, 1)
    return acc_pct, mape_pct


def run_permutation_rfe(
    model: SSMDVFSNet,
    val_dataset: SSMDVFSDataset,
    norm_stats: NormalizationStats,
    top_k: int = 5,
    device: str = "cpu",
    seed: int = 42,
) -> RFEResult:
    """Measure per-feature accuracy drop and MAPE increase upon shuffling each counter."""
    base_acc, base_mape = evaluate_model(model, val_dataset, norm_stats, device=device)

    results: List[Tuple[str, float, float]] = []
    # Only score hardware counters (exclude the last column which is perf_loss preset)
    for idx, feat_name in enumerate(norm_stats.feature_names):
        acc_s, mape_s = evaluate_model(
            model,
            val_dataset,
            norm_stats,
            device=device,
            shuffle_feature_idx=idx,
            seed=seed,
        )
        acc_drop = base_acc - acc_s
        mape_inc = mape_s - base_mape
        results.append((feat_name, acc_drop, mape_inc))

    # Rank primarily by combined normalized degradation (accuracy drop + MAPE increase)
    results.sort(key=lambda item: (item[1] + 0.5 * item[2]), reverse=True)
    top_features = [r[0] for r in results[:top_k]]
    return RFEResult(
        baseline_acc=base_acc,
        baseline_mape=base_mape,
        feature_importance=results,
        top_features=top_features,
    )
