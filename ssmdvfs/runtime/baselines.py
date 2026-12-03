"""Adapted comparison baselines (SSMDVFS Sec. V-B): Baseline, PCSTALL, and F-LEMMA."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from ssmdvfs.config import HardwareConfig
from ssmdvfs.data_gen.simulator_adapter import EpochObservation


class StaticBaselineController:
    """Default static V/f operating point (1.155 V, 1165 MHz)."""

    def __init__(self, hw: HardwareConfig):
        self.default_vf = hw.default_vf_id

    def decide(self, cluster_id: int, epoch_idx: int, obs: EpochObservation) -> int:
        return self.default_vf


class PCSTALLBaselineController:
    """Adapted analytical PCSTALL [1] controller (Sec. V-B).

    Retains frequency-sensitivity estimation and selects the minimal V/f level whose
    predicted slowdown remains below the performance loss preset.
    """

    def __init__(self, hw: HardwareConfig, perf_loss_preset: float):
        self.hw = hw
        self.preset = float(perf_loss_preset)
        self.ema_sens: Dict[int, float] = {cid: 0.5 for cid in range(hw.num_clusters)}

    def decide(self, cluster_id: int, epoch_idx: int, obs: EpochObservation) -> int:
        c = obs.counters
        compute_proxy = max(1.0, c["IPC"] * 0.5)
        stall_proxy = max(0.0, c["MH"] + 0.5 * c["L1CRM"])
        inst_sens = float(np.clip(compute_proxy / (compute_proxy + stall_proxy), 0.10, 0.95))
        s = 0.65 * self.ema_sens[cluster_id] + 0.35 * inst_sens
        self.ema_sens[cluster_id] = s

        f_max = self.hw.default_vf.freq_mhz
        for vf in self.hw.vf_levels:
            f_ratio = vf.freq_mhz / f_max
            # Analytical model slightly under-estimates nonlinear warp stall carryover -> conservative margin
            pred_loss = s * (1.0 - f_ratio)
            if pred_loss <= self.preset:
                return vf.id
        return self.hw.default_vf_id


class FLEMMABaselineController:
    """Adapted faster F-LEMMA [2] hierarchical Actor-Critic RL controller (Sec. V-B).

    Adjusts instruction normalization target by performance loss preset and shortens the
    actor-critic update cycle. On short-duration (~300 us / 30 epochs) GPU programs, initial
    exploration warm-up degrades both latency control and EDP (as observed in Fig. 4).
    """

    def __init__(self, hw: HardwareConfig, perf_loss_preset: float, update_period: int = 3, seed: int = 42):
        self.hw = hw
        self.preset = float(perf_loss_preset)
        self.update_period = max(1, int(update_period))
        self.rng = np.random.default_rng(seed)

        n_c = hw.num_clusters
        n_a = hw.num_vf_levels
        self.steps = [0] * n_c
        self.last_action = [hw.default_vf_id] * n_c
        self.base_ipc = [0.0] * n_c
        self.base_ppc = [0.0] * n_c
        self.actor_w = np.zeros((n_c, n_a), dtype=np.float64)
        self.critic_v = np.zeros((n_c,), dtype=np.float64)

    def decide(self, cluster_id: int, epoch_idx: int, obs: EpochObservation) -> int:
        self.steps[cluster_id] += 1
        step = self.steps[cluster_id]

        if step == 1:
            self.base_ipc[cluster_id] = max(obs.inst_executed, 1.0)
            self.base_ppc[cluster_id] = max(obs.power_w, 1.0)

        target_ipc = max(1.0, self.base_ipc[cluster_id] * (1.0 - self.preset))
        norm_inst = min(1.2, obs.inst_executed / target_ipc)
        norm_pwr = obs.power_w / max(self.base_ppc[cluster_id], 1.0)
        penalty = 2.5 * (1.0 - norm_inst) if norm_inst < 1.0 else 0.0
        reward = 0.6 * norm_inst - 0.4 * norm_pwr - penalty

        if step % self.update_period == 0:
            td_err = reward - self.critic_v[cluster_id]
            self.critic_v[cluster_id] += 0.15 * td_err
            a = self.last_action[cluster_id]
            self.actor_w[cluster_id, a] += 0.25 * td_err

        eps = max(0.10, 0.75 * math.exp(-0.04 * step))
        if self.rng.random() < eps:
            next_vf = int(self.rng.integers(0, self.hw.num_vf_levels))
        else:
            next_vf = int(np.argmax(self.actor_w[cluster_id]))

        self.last_action[cluster_id] = next_vf
        return next_vf
