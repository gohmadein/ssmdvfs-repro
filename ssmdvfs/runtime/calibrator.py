"""Python reference implementation of SSMDVFS Runtime Controller + Self-Calibrator (Sec. II & III-C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from ssmdvfs.config import HardwareConfig
from ssmdvfs.data_gen.simulator_adapter import EpochObservation
from ssmdvfs.ml.dataset import NormalizationStats
from ssmdvfs.ml.model import SSMDVFSNet


@dataclass
class CalibratorParams:
    k_down: float = 0.12
    k_up: float = 0.008
    min_preset: float = 0.0
    deadband_ratio: float = 0.01


class PerClusterCalibratorState:
    def __init__(self, initial_preset_l0: float, params: CalibratorParams):
        self.l0 = float(initial_preset_l0)
        self.lt = float(initial_preset_l0)
        self.params = params
        self.last_pred_inst: float | None = None

    def update(self, actual_inst: float) -> float:
        if self.last_pred_inst is not None and self.last_pred_inst > 1.0:
            rel_err = (self.last_pred_inst - actual_inst) / self.last_pred_inst
            if rel_err > self.params.deadband_ratio:
                self.lt = max(self.params.min_preset, self.lt - self.params.k_down * rel_err)
            elif rel_err < -self.params.deadband_ratio:
                self.lt = min(self.l0, self.lt + self.params.k_up)
        return self.lt

    def record_prediction(self, pred_inst: float) -> None:
        self.last_pred_inst = float(pred_inst)


class SSMDVFSRuntimeController:
    """Runs trained PyTorch SSMDVFSNet in closed loop over 24 SM clusters."""

    def __init__(
        self,
        model: SSMDVFSNet,
        norm_stats: NormalizationStats,
        hw: HardwareConfig,
        perf_loss_preset: float,
        enable_calibrator: bool = True,
        cal_params: CalibratorParams | None = None,
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.norm = norm_stats
        self.hw = hw
        self.l0 = float(perf_loss_preset)
        self.enable_calibrator = bool(enable_calibrator)
        self.device = device
        params = cal_params or CalibratorParams()
        self.states: Dict[int, PerClusterCalibratorState] = {
            cid: PerClusterCalibratorState(self.l0, params) for cid in range(hw.num_clusters)
        }

    def _standardize(self, counters: Dict[str, float], preset_val: float) -> torch.Tensor:
        raw = [float(counters[name]) for name in self.norm.feature_names] + [
            float(preset_val) * self.norm.loss_horizon_ratio
        ]
        arr = (np.array(raw, dtype=np.float32) - self.norm.x_mean) / self.norm.x_std
        return torch.from_numpy(arr).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def decide(self, cluster_id: int, epoch_idx: int, obs: EpochObservation) -> int:
        state = self.states[cluster_id]
        preset_for_dm = state.update(obs.inst_executed) if self.enable_calibrator else self.l0

        x_dm = self._standardize(obs.counters, preset_for_dm)
        h_dm = self.model.forward_dm_trunk(x_dm)
        logits = self.model.dm_head(h_dm)
        chosen_vf = int(logits.argmax(dim=-1).item())

        if self.enable_calibrator:
            freq_norm = torch.tensor([self.hw.normalize_freq(chosen_vf)], dtype=torch.float32, device=self.device)
            # Paper Sec. III-C: Calibrator consistently uses the originally set performance loss preset L0
            x_orig = self._standardize(obs.counters, self.l0)
            _, pred_norm = self.model(x_dm, freq_norm, x_cal_orig=x_orig)
            pred_inst = max(0.0, float(pred_norm.item()) * self.norm.inst_std + self.norm.inst_mean)
            state.record_prediction(pred_inst)

        return chosen_vf
