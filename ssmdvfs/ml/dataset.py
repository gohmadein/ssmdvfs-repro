"""PyTorch Dataset and feature standardization utilities for SSMDVFS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NormalizationStats:
    """Z-score normalization statistics exported alongside weights for C++ inference."""
    feature_names: List[str]
    x_mean: np.ndarray        # shape (num_counters + 1,) -> [counters..., perf_loss]
    x_std: np.ndarray         # shape (num_counters + 1,)
    inst_mean: float
    inst_std: float
    loss_horizon_ratio: float # T_scaling / T0 (default 10/100 = 0.1) for runtime preset alignment

    def to_dict(self) -> Dict:
        return {
            "feature_names": self.feature_names,
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "inst_mean": float(self.inst_mean),
            "inst_std": float(self.inst_std),
            "loss_horizon_ratio": float(self.loss_horizon_ratio),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "NormalizationStats":
        return cls(
            feature_names=list(d["feature_names"]),
            x_mean=np.array(d["x_mean"], dtype=np.float32),
            x_std=np.array(d["x_std"], dtype=np.float32),
            inst_mean=float(d["inst_mean"]),
            inst_std=float(d["inst_std"]),
            loss_horizon_ratio=float(d.get("loss_horizon_ratio", 0.1)),
        )


class SSMDVFSDataset(Dataset):
    """Joint dataset for Decision-maker (classification) and Calibrator (regression)."""

    def __init__(
        self,
        x_counters: np.ndarray,
        perf_loss: np.ndarray,
        vf_labels: np.ndarray,
        freq_norm: np.ndarray,
        inst_targets: np.ndarray,
        norm_stats: NormalizationStats,
    ):
        raw_x = np.concatenate([x_counters, perf_loss[:, None]], axis=1).astype(np.float32)
        self.x = torch.from_numpy((raw_x - norm_stats.x_mean) / norm_stats.x_std)
        self.vf_labels = torch.from_numpy(vf_labels.astype(np.int64))
        self.freq_norm = torch.from_numpy(freq_norm.astype(np.float32))
        self.inst_raw = torch.from_numpy(inst_targets.astype(np.float32))
        self.inst_norm = torch.from_numpy(
            ((inst_targets - norm_stats.inst_mean) / norm_stats.inst_std).astype(np.float32)
        )

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return (
            self.x[idx],
            self.vf_labels[idx],
            self.freq_norm[idx],
            self.inst_norm[idx],
            self.inst_raw[idx],
        )


def load_npz_dataset(
    npz_path: Path,
    selected_features: Optional[List[str]] = None,
    loss_horizon_ratio: float = 0.1,
    val_split_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[SSMDVFSDataset, SSMDVFSDataset, SSMDVFSDataset, NormalizationStats]:
    """Load dataset npz, optionally slice to selected_features, and compute NormalizationStats."""
    data = np.load(npz_path, allow_pickle=True)
    all_names = [str(x) for x in data["feature_names"].tolist()]

    if selected_features is not None:
        indices = [all_names.index(name) for name in selected_features]
        used_names = list(selected_features)
    else:
        indices = list(range(len(all_names)))
        used_names = all_names

    train_X = data["train_X"][:, indices].astype(np.float32)
    train_pl = data["train_perf_loss"].astype(np.float32)
    train_vf = data["train_vf_labels"].astype(np.int64)
    train_fn = data["train_freq_norm"].astype(np.float32)
    train_inst = data["train_inst_targets"].astype(np.float32)

    test_X = data["test_X"][:, indices].astype(np.float32)
    test_pl = data["test_perf_loss"].astype(np.float32)
    test_vf = data["test_vf_labels"].astype(np.int64)
    test_fn = data["test_freq_norm"].astype(np.float32)
    test_inst = data["test_inst_targets"].astype(np.float32)

    # Split train into train + validation
    rng = np.random.default_rng(seed)
    n_train = train_X.shape[0]
    perm = rng.permutation(n_train)
    n_val = max(1, int(round(n_train * val_split_ratio)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    raw_tr = np.concatenate([train_X[tr_idx], train_pl[tr_idx, None]], axis=1)
    x_mean = raw_tr.mean(axis=0).astype(np.float32)
    x_std = np.maximum(raw_tr.std(axis=0), 1e-6).astype(np.float32)
    inst_mean = float(train_inst[tr_idx].mean())
    inst_std = float(max(train_inst[tr_idx].std(), 1e-6))

    stats = NormalizationStats(
        feature_names=used_names,
        x_mean=x_mean,
        x_std=x_std,
        inst_mean=inst_mean,
        inst_std=inst_std,
        loss_horizon_ratio=loss_horizon_ratio,
    )

    tr_ds = SSMDVFSDataset(
        train_X[tr_idx], train_pl[tr_idx], train_vf[tr_idx], train_fn[tr_idx], train_inst[tr_idx], stats
    )
    val_ds = SSMDVFSDataset(
        train_X[val_idx], train_pl[val_idx], train_vf[val_idx], train_fn[val_idx], train_inst[val_idx], stats
    )
    test_ds = SSMDVFSDataset(test_X, test_pl, test_vf, test_fn, test_inst, stats)
    return tr_ds, val_ds, test_ds, stats
