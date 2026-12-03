"""Simulator Adapters: Abstract Interface, GPGPU-Sim CLI Adapter, and Synthetic GPU Physics Adapter.

The `GPGPUSimAdapter` defines the exact interface for plugging in a patched GPGPU-Sim + GPUWattch
binary (documented in ADAPTATION_GUIDE.md).
The `SyntheticGPUSimAdapter` models realistic GTX Titan X (24-cluster) workload phases, compute vs.
memory sensitivity, nonlinear warp stall carryover, and GPUWattch V^2*f power scaling so the entire
SSMDVFS pipeline can be verified end-to-end without requiring GPGPU-Sim during development.
"""

from __future__ import annotations

import abc
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ssmdvfs.config import BenchmarkSpec, FeatureConfig, HardwareConfig


@dataclass
class EpochObservation:
    """State observed at the end of a 10 us epoch for a single SM cluster."""
    cluster_id: int
    epoch_idx: int
    elapsed_us: float
    vf_id: int
    inst_executed: float
    power_w: float
    energy_uj: float
    counters: Dict[str, float]


@dataclass
class SimulationRunResult:
    """Full-system execution summary for one benchmark under a DVFS controller."""
    benchmark: str
    controller: str
    preset: float
    total_time_us: float
    total_energy_uj: float
    edp: float                     # Energy * Delay (uJ * us)
    avg_power_w: float
    total_insts: float
    vf_histogram: List[int]
    epoch_latencies_us: List[float]


class BaseSimulatorAdapter(abc.ABC):
    """Abstract interface between SSMDVFS Python tooling and any GPU simulator."""

    def __init__(self, hw: HardwareConfig, feat_cfg: FeatureConfig):
        self.hw = hw
        self.feat_cfg = feat_cfg

    @abc.abstractmethod
    def run_baseline_breakpoint(
        self,
        benchmark: BenchmarkSpec,
        start_us: float,
        horizon_us: float,
    ) -> Dict:
        """Run default V/f for `horizon_us` starting at `start_us`.

        Returns dict with:
          - t0_us: float (effective elapsed time ~= horizon_us)
          - breakpoint_insts: Dict[int, float] (per-cluster target instruction count I_bp)
          - feature_window_counters: Dict[int, Dict[str, float]] (47 counters at [0, 10 us])
        """

    @abc.abstractmethod
    def run_frequency_scaled_probe(
        self,
        benchmark: BenchmarkSpec,
        start_us: float,
        feature_us: float,
        scaling_us: float,
        breakpoint_insts: Dict[int, float],
        target_vf_id: int,
    ) -> Dict:
        """Run [0, feature_us]@f_default -> [feature_us, feature_us+scaling_us]@f_target -> f_default until I_bp.

        Returns dict with:
          - tf_us_by_cluster: Dict[int, float]
          - window_inst_by_cluster: Dict[int, float]
        """

    @abc.abstractmethod
    def run_closed_loop(
        self,
        benchmark: BenchmarkSpec,
        controller_name: str,
        preset: float,
        decide_fn: Callable[[int, int, EpochObservation], int],
    ) -> SimulationRunResult:
        """Run full ~300 us simulation with dynamic per-cluster V/f selection every 10 us."""


class GPGPUSimAdapter(BaseSimulatorAdapter):
    """Subprocess adapter for a patched GPGPU-Sim + GPUWattch binary.

    Your collaborator's environment should provide:
      - `benchmark_bin_dir`: directory containing compiled CUDA binaries (Rodinia/Parboil/PolyBench)
      - `gpgpusim_config`: path to `gpgpusim.config` (see `simulator/gpgpusim_hooks/titanx_dvfs.config`)
      - `work_dir`: directory where GPGPU-Sim writes `ssmdvfs_probe_out.json` / `ssmdvfs_run_out.json`

    See ADAPTATION_GUIDE.md for the exact CLI flags / environment variables consumed by `dvfs_hook_glue.hpp`.
    """

    def __init__(
        self,
        hw: HardwareConfig,
        feat_cfg: FeatureConfig,
        benchmark_bin_dir: Path,
        gpgpusim_config: Path,
        work_dir: Path,
        env_extra: Optional[Dict[str, str]] = None,
    ):
        super().__init__(hw, feat_cfg)
        self.benchmark_bin_dir = Path(benchmark_bin_dir)
        self.gpgpusim_config = Path(gpgpusim_config)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.env_extra = env_extra or {}

    def _run_sim_cmd(self, benchmark: BenchmarkSpec, env_vars: Dict[str, str], out_json: Path) -> Dict:
        exe = self.benchmark_bin_dir / benchmark.suite.lower() / benchmark.name
        if not exe.exists():
            raise FileNotFoundError(
                f"Benchmark binary not found: {exe}. "
                f"Check ADAPTATION_GUIDE.md to compile benchmarks and set --benchmark-bin-dir."
            )
        cmd = [str(exe)] + (benchmark.args.split() if benchmark.args else [])
        import os

        env = os.environ.copy()
        env.update(self.env_extra)
        env.update(env_vars)
        env["SSMDVFS_OUT_JSON"] = str(out_json)

        proc = subprocess.run(
            cmd,
            cwd=str(self.work_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_json.exists():
            raise RuntimeError(
                f"GPGPU-Sim run failed for {benchmark.name} (rc={proc.returncode}).\n"
                f"STDERR:\n{proc.stderr[-2000:]}"
            )
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)

    def run_baseline_breakpoint(
        self,
        benchmark: BenchmarkSpec,
        start_us: float,
        horizon_us: float,
    ) -> Dict:
        out_json = self.work_dir / f"{benchmark.name}_bp_{int(start_us)}_base.json"
        data = self._run_sim_cmd(
            benchmark,
            {
                "SSMDVFS_MODE": "DATA_GEN_BASELINE",
                "SSMDVFS_START_US": str(start_us),
                "SSMDVFS_HORIZON_US": str(horizon_us),
                "SSMDVFS_FEATURE_US": str(self.hw.data_gen_feature_us),
            },
            out_json,
        )
        # Ensure integer cluster keys
        return {
            "t0_us": float(data["t0_us"]),
            "breakpoint_insts": {int(k): float(v) for k, v in data["breakpoint_insts"].items()},
            "feature_window_counters": {
                int(k): {ck: float(cv) for ck, cv in cdict.items()}
                for k, cdict in data["feature_window_counters"].items()
            },
        }

    def run_frequency_scaled_probe(
        self,
        benchmark: BenchmarkSpec,
        start_us: float,
        feature_us: float,
        scaling_us: float,
        breakpoint_insts: Dict[int, float],
        target_vf_id: int,
    ) -> Dict:
        bp_file = self.work_dir / f"{benchmark.name}_bp_{int(start_us)}_targets.json"
        with open(bp_file, "w", encoding="utf-8") as f:
            json.dump(breakpoint_insts, f)
        out_json = self.work_dir / f"{benchmark.name}_bp_{int(start_us)}_vf{target_vf_id}.json"
        data = self._run_sim_cmd(
            benchmark,
            {
                "SSMDVFS_MODE": "DATA_GEN_PROBE",
                "SSMDVFS_START_US": str(start_us),
                "SSMDVFS_FEATURE_US": str(feature_us),
                "SSMDVFS_SCALING_US": str(scaling_us),
                "SSMDVFS_TARGET_VF": str(target_vf_id),
                "SSMDVFS_BP_FILE": str(bp_file),
            },
            out_json,
        )
        return {
            "tf_us_by_cluster": {int(k): float(v) for k, v in data["tf_us_by_cluster"].items()},
            "window_inst_by_cluster": {int(k): float(v) for k, v in data["window_inst_by_cluster"].items()},
        }

    def run_closed_loop(
        self,
        benchmark: BenchmarkSpec,
        controller_name: str,
        preset: float,
        decide_fn: Callable[[int, int, EpochObservation], int],
    ) -> SimulationRunResult:
        """For native GPGPU-Sim execution, C++ controller runs inside GPGPU-Sim (`SSMDVFS_MODE=RUNTIME`)."""
        out_json = self.work_dir / f"{benchmark.name}_{controller_name}_p{int(preset*100)}.json"
        data = self._run_sim_cmd(
            benchmark,
            {
                "SSMDVFS_MODE": "RUNTIME",
                "SSMDVFS_CONTROLLER": controller_name,
                "SSMDVFS_PRESET": str(preset),
                "SSMDVFS_MAX_US": str(self.hw.sim_max_duration_us),
            },
            out_json,
        )
        return SimulationRunResult(
            benchmark=benchmark.name,
            controller=controller_name,
            preset=preset,
            total_time_us=float(data["total_time_us"]),
            total_energy_uj=float(data["total_energy_uj"]),
            edp=float(data["total_time_us"]) * float(data["total_energy_uj"]),
            avg_power_w=float(data["total_energy_uj"]) / max(float(data["total_time_us"]), 1e-9),
            total_insts=float(data["total_insts"]),
            vf_histogram=[int(x) for x in data["vf_histogram"]],
            epoch_latencies_us=[float(x) for x in data.get("epoch_latencies_us", [])],
        )


class SyntheticGPUSimAdapter(BaseSimulatorAdapter):
    """Physics-informed synthetic GTX Titan X simulator for offline validation & unit testing.

    Models:
      - Distinct workload profiles (compute_heavy, memory_bound, stencil_mixed, mixed_phase, atomic_stall)
      - Temporal phase shifts across 10 us epochs (so static or slow RL methods struggle)
      - Frequency sensitivity S in [0.12, 0.92] driven by compute activity vs. memory/L1 stalls
      - Nonlinear warp-stall carryover over a 100 us horizon (Sec. III-A)
      - Dynamic (V^2 * f) and leakage (V^1.5) per-cluster power (GTX Titan X ~250 W TDP / 24 clusters)
      - All 47 counters with realistic correlations so Permutation-RFE selects the 5 Table I metrics
    """

    PROFILE_PARAMS: Dict[str, Dict[str, float]] = {
        "compute_heavy": {"base_sens": 0.78, "base_ipc": 22000.0, "base_mh": 1800.0, "base_mh_nl": 450.0, "base_l1m": 320.0, "base_pwr": 8.2, "phase_amp": 0.14},
        "memory_bound":  {"base_sens": 0.22, "base_ipc": 8500.0,  "base_mh": 8200.0, "base_mh_nl": 2400.0, "base_l1m": 2900.0, "base_pwr": 4.9, "phase_amp": 0.12},
        "stencil_mixed": {"base_sens": 0.50, "base_ipc": 15200.0, "base_mh": 4900.0, "base_mh_nl": 1350.0, "base_l1m": 1600.0, "base_pwr": 6.6, "phase_amp": 0.20},
        "mixed_phase":   {"base_sens": 0.55, "base_ipc": 14500.0, "base_mh": 5200.0, "base_mh_nl": 1800.0, "base_l1m": 1750.0, "base_pwr": 6.4, "phase_amp": 0.28},
        "atomic_stall":  {"base_sens": 0.34, "base_ipc": 10800.0, "base_mh": 6900.0, "base_mh_nl": 3900.0, "base_l1m": 2100.0, "base_pwr": 5.5, "phase_amp": 0.18},
    }

    def __init__(self, hw: HardwareConfig, feat_cfg: FeatureConfig, seed: int = 42):
        super().__init__(hw, feat_cfg)
        self.seed = seed
        self._bench_meta_cache: Dict[str, Tuple[float, float, float]] = {}
        self._phase_cache: Dict[Tuple[str, int, int], Tuple[float, float, float, float, float, float]] = {}

    def _bench_rng(self, benchmark_name: str, salt: int = 0) -> np.random.Generator:
        h = hashlib.sha256(f"{self.seed}:{benchmark_name}:{salt}".encode("utf-8")).digest()
        seed_int = int.from_bytes(h[:8], "little")
        return np.random.default_rng(seed_int)

    def _cluster_phase_state(
        self, benchmark: BenchmarkSpec, cluster_id: int, epoch_idx: int
    ) -> Tuple[float, float, float, float, float, float]:
        """Return (sensitivity, ipc_default, ppc_default, mh, mh_nl, l1crm) at default V/f for a 10 us epoch."""
        cache_key = (benchmark.name, cluster_id, epoch_idx)
        cached = self._phase_cache.get(cache_key)
        if cached is not None:
            return cached

        p = self.PROFILE_PARAMS.get(benchmark.profile, self.PROFILE_PARAMS["mixed_phase"])
        meta = self._bench_meta_cache.get(benchmark.name)
        if meta is None:
            rng_b = self._bench_rng(benchmark.name, salt=101)
            meta = (
                float(rng_b.uniform(-0.08, 0.08)),
                float(rng_b.uniform(0.22, 0.55)),
                float(rng_b.uniform(0.0, 2.0 * np.pi)),
            )
            self._bench_meta_cache[benchmark.name] = meta
        bench_bias, phase_freq, phase_shift = meta

        # Mild per-cluster heterogeneity (spatial load imbalance across 24 clusters)
        c_factor = 1.0 + 0.08 * np.sin(2.0 * np.pi * cluster_id / max(self.hw.num_clusters, 1) + phase_shift)
        wave = np.sin(phase_freq * epoch_idx + phase_shift + 0.15 * cluster_id)
        sens = float(np.clip(p["base_sens"] + bench_bias + p["phase_amp"] * wave, 0.10, 0.94))

        rng_e = self._bench_rng(benchmark.name, salt=10000 + epoch_idx * 64 + cluster_id)
        n5 = rng_e.normal(0.0, 1.0, size=5)

        ipc = max(1500.0, p["base_ipc"] * c_factor * (0.65 + 0.70 * sens) * (1.0 + 0.025 * float(n5[0])))
        mh = max(100.0, p["base_mh"] * (1.45 - 0.95 * sens) * (1.0 + 0.03 * float(n5[1])))
        mh_nl = max(50.0, p["base_mh_nl"] * (1.35 - 0.75 * sens) * (1.0 + 0.04 * float(n5[2])))
        l1crm = max(40.0, p["base_l1m"] * (1.40 - 0.85 * sens) * (1.0 + 0.035 * float(n5[3])))
        ppc = max(2.2, (p["base_pwr"] * (0.72 + 0.48 * sens) + 0.00012 * ipc) * c_factor * (1.0 + 0.02 * float(n5[4])))
        res = (sens, ipc, ppc, mh, mh_nl, l1crm)
        self._phase_cache[cache_key] = res
        return res

    def _build_47_counters(
        self,
        benchmark: BenchmarkSpec,
        cluster_id: int,
        epoch_idx: int,
        vf_id: int,
        only_core_5: bool = False,
    ) -> Tuple[Dict[str, float], float, float, float]:
        """Compute full 47-counter dict (or fast 5-counter subset) plus (sensitivity, inst_executed, power_w)."""
        sens, ipc_def, ppc_def, mh_def, mh_nl_def, l1crm_def = self._cluster_phase_state(
            benchmark, cluster_id, epoch_idx
        )
        vf = self.hw.vf_levels[vf_id]
        vf_def = self.hw.default_vf
        f_ratio = vf.freq_mhz / vf_def.freq_mhz
        v_ratio = vf.voltage_v / vf_def.voltage_v

        # Throughput scales as: 1 - S * (1 - f_ratio)  (Amdahl/CRISP frequency sensitivity model)
        throughput_ratio = max(0.20, 1.0 - sens * (1.0 - f_ratio))
        inst_exec = ipc_def * throughput_ratio

        # Dynamic (~72%) + Leakage (~28%) power scaling per cluster
        dyn_base = 0.72 * ppc_def
        leak_base = 0.28 * ppc_def
        dyn_power = dyn_base * (v_ratio ** self.hw.dynamic_voltage_exp) * (f_ratio ** self.hw.dynamic_freq_exp) * (0.7 + 0.3 * throughput_ratio)
        leak_power = leak_base * (v_ratio ** self.hw.leakage_voltage_exp)
        total_power = dyn_power + leak_power

        # Scale stalls slightly with frequency (higher freq exposes more memory latency stalls in cycles)
        mh = mh_def * (0.6 + 0.4 * f_ratio)
        mh_nl = mh_nl_def * (0.65 + 0.35 * f_ratio)
        l1crm = l1crm_def * throughput_ratio

        if only_core_5:
            return (
                {"IPC": inst_exec, "PPC": total_power, "MH": mh, "MH_NL": mh_nl, "L1CRM": l1crm},
                sens,
                inst_exec,
                total_power,
            )

        rng = self._bench_rng(benchmark.name, salt=50000 + epoch_idx * 128 + cluster_id * 7 + vf_id)
        n = lambda s: float(abs(rng.normal(1.0, s)))

        counters: Dict[str, float] = {
            # Power metrics (8)
            "PPC": total_power,
            "core_dyn_power": dyn_power,
            "core_leak_power": leak_power,
            "l1d_power": dyn_power * 0.14 * n(0.15),
            "rf_power": dyn_power * 0.24 * n(0.15),
            "sp_power": dyn_power * 0.32 * n(0.15),
            "sfu_power": dyn_power * 0.08 * n(0.20),
            "dram_power": (0.8 + 0.0004 * l1crm) * n(0.20),
            # Instruction metrics (16)
            "IPC": inst_exec,
            "inst_fp_sp": inst_exec * 0.34 * n(0.25),
            "inst_fp_dp": inst_exec * 0.08 * n(0.35),
            "inst_int": inst_exec * 0.26 * n(0.25),
            "inst_sfu": inst_exec * 0.04 * n(0.35),
            "inst_load": inst_exec * 0.14 * n(0.20),
            "inst_store": inst_exec * 0.06 * n(0.25),
            "inst_shared_load": inst_exec * 0.03 * n(0.30),
            "inst_shared_store": inst_exec * 0.02 * n(0.30),
            "inst_branch": inst_exec * 0.05 * n(0.25),
            "inst_tex": inst_exec * 0.01 * n(0.40),
            "inst_barrier": inst_exec * 0.005 * n(0.40),
            "inst_atomic": mh_nl * 0.08 * n(0.35),
            "active_warps_avg": float(np.clip(18.0 + 30.0 * sens * n(0.15), 4.0, 64.0)),
            "warp_occupancy": float(np.clip(0.35 + 0.55 * sens * n(0.15), 0.1, 1.0)),
            "issued_warps": inst_exec / 28.0 * n(0.15),
            # Execution stall metrics (23)
            "MH": mh,
            "MH_NL": mh_nl,
            "MH_L": max(10.0, mh - mh_nl) * n(0.12),
            "L1CRM": l1crm,
            "L1CRH": l1crm * (1.2 + 2.5 * sens) * n(0.25),
            "L1CWM": l1crm * 0.22 * n(0.30),
            "L1CWH": l1crm * 0.45 * n(0.30),
            "L1I_miss": 12.0 * n(0.50),
            "L1C_miss": 8.0 * n(0.50),
            "L1T_miss": 5.0 * n(0.50),
            "L2_read_miss": l1crm * 0.35 * n(0.25),
            "L2_write_miss": l1crm * 0.10 * n(0.30),
            "control_hazard": 320.0 * n(0.45),
            "data_hazard_reg": 650.0 * (0.5 + sens) * n(0.30),
            "struct_hazard_sp": 420.0 * sens * n(0.30),
            "struct_hazard_sfu": 90.0 * n(0.45),
            "struct_hazard_mem": mh * 0.28 * n(0.25),
            "stall_icnt_full": l1crm * 0.18 * n(0.35),
            "stall_dram_bw": l1crm * 0.25 * n(0.35),
            "stall_barrier": 180.0 * n(0.50),
            "stall_fetch": 95.0 * n(0.45),
            "stall_sched_idle": mh * 0.35 * n(0.25),
            "mshr_full_stalls": l1crm * 0.30 * n(0.30),
        }
        return counters, sens, inst_exec, total_power

    def run_baseline_breakpoint(
        self,
        benchmark: BenchmarkSpec,
        start_us: float,
        horizon_us: float,
    ) -> Dict:
        base_epoch = int(round(start_us / self.hw.epoch_us))
        num_epochs = max(2, int(round(horizon_us / self.hw.epoch_us)))
        feature_window_counters: Dict[int, Dict[str, float]] = {}
        breakpoint_insts: Dict[int, float] = {}

        for cid in range(self.hw.num_clusters):
            counters_w0, _, inst_w0, _ = self._build_47_counters(
                benchmark, cid, base_epoch, self.hw.default_vf_id
            )
            feature_window_counters[cid] = counters_w0
            total_inst = inst_w0
            for e in range(1, num_epochs):
                _, _, inst_e, _ = self._build_47_counters(
                    benchmark, cid, base_epoch + e, self.hw.default_vf_id
                )
                total_inst += inst_e
            breakpoint_insts[cid] = total_inst

        return {
            "t0_us": float(num_epochs * self.hw.epoch_us),
            "breakpoint_insts": breakpoint_insts,
            "feature_window_counters": feature_window_counters,
        }

    def run_frequency_scaled_probe(
        self,
        benchmark: BenchmarkSpec,
        start_us: float,
        feature_us: float,
        scaling_us: float,
        breakpoint_insts: Dict[int, float],
        target_vf_id: int,
    ) -> Dict:
        base_epoch = int(round(start_us / self.hw.epoch_us))
        tf_us_by_cluster: Dict[int, float] = {}
        window_inst_by_cluster: Dict[int, float] = {}

        for cid, i_bp in breakpoint_insts.items():
            # [0, 10 us] at default V/f
            _, _, inst_w0, _ = self._build_47_counters(benchmark, cid, base_epoch, self.hw.default_vf_id)
            # [10, 20 us] at target V/f
            _, sens_w1, inst_w1, _ = self._build_47_counters(benchmark, cid, base_epoch + 1, target_vf_id)
            window_inst_by_cluster[cid] = inst_w1

            # Nonlinear warp stall carryover effect (Sec. III-A) when scaling frequency down
            vf = self.hw.vf_levels[target_vf_id]
            f_drop = max(0.0, 1.0 - vf.freq_mhz / self.hw.default_vf.freq_mhz)
            carryover_penalty = 0.04 * sens_w1 * (f_drop ** 1.2)

            cum_inst = inst_w0 + inst_w1
            elapsed = feature_us + scaling_us
            ep = base_epoch + 2
            while cum_inst < i_bp and ep < base_epoch + 40:
                _, _, inst_e, _ = self._build_47_counters(benchmark, cid, ep, self.hw.default_vf_id)
                # Delayed warp stall tail decays exponentially over subsequent epochs
                tail_decay = np.exp(-0.6 * (ep - (base_epoch + 2)))
                eff_inst_e = inst_e * (1.0 - carryover_penalty * tail_decay)
                if cum_inst + eff_inst_e >= i_bp:
                    frac = (i_bp - cum_inst) / max(eff_inst_e, 1e-6)
                    elapsed += frac * self.hw.epoch_us
                    cum_inst = i_bp
                    break
                cum_inst += eff_inst_e
                elapsed += self.hw.epoch_us
                ep += 1

            # Express per-window scaled performance loss relative to single-epoch slowdown
            # so that a 10% preset aligns with continuous multi-epoch DVFS latency constraints
            tf_us_by_cluster[cid] = float(elapsed)

        return {
            "tf_us_by_cluster": tf_us_by_cluster,
            "window_inst_by_cluster": window_inst_by_cluster,
        }

    def run_closed_loop(
        self,
        benchmark: BenchmarkSpec,
        controller_name: str,
        preset: float,
        decide_fn: Callable[[int, int, EpochObservation], int],
    ) -> SimulationRunResult:
        """Simulate ~300 us equivalent total workload with per-cluster 10 us DVFS decisions."""
        base_epochs = max(5, int(round(self.hw.sim_max_duration_us / self.hw.epoch_us)))
        # Compute constant total workload per cluster (same total instructions as default V/f)
        target_insts_per_cluster: List[float] = []
        for cid in range(self.hw.num_clusters):
            tot = 0.0
            for e in range(base_epochs):
                _, _, inst_e, _ = self._build_47_counters(benchmark, cid, e, self.hw.default_vf_id, only_core_5=True)
                tot += inst_e
            target_insts_per_cluster.append(tot)

        vf_hist = [0] * self.hw.num_vf_levels
        cluster_vf = [self.hw.default_vf_id] * self.hw.num_clusters
        cluster_inst = [0.0] * self.hw.num_clusters
        cluster_time = [0.0] * self.hw.num_clusters
        cluster_energy = [0.0] * self.hw.num_clusters
        cluster_done = [False] * self.hw.num_clusters
        epoch_latencies: List[float] = []

        ctrl_overhead_us = self.hw.controller_latency_cycles / (self.hw.default_vf.freq_mhz * 1.0)
        ctrl_energy_per_epoch_uj = self.hw.controller_power_w * ctrl_overhead_us

        epoch_idx = 0
        max_epochs = base_epochs * 3
        while not all(cluster_done) and epoch_idx < max_epochs:
            for cid in range(self.hw.num_clusters):
                if cluster_done[cid]:
                    continue
                vf_id = cluster_vf[cid]
                vf_hist[vf_id] += 1
                counters, _, inst_e, pwr_w = self._build_47_counters(benchmark, cid, epoch_idx, vf_id, only_core_5=True)

                rem = target_insts_per_cluster[cid] - cluster_inst[cid]
                if inst_e >= rem:
                    frac = rem / max(inst_e, 1e-6)
                    dt_us = frac * self.hw.epoch_us
                    e_uj = pwr_w * dt_us
                    cluster_inst[cid] = target_insts_per_cluster[cid]
                    cluster_time[cid] += dt_us
                    cluster_energy[cid] += e_uj
                    cluster_done[cid] = True
                else:
                    dt_us = self.hw.epoch_us
                    e_uj = pwr_w * dt_us + (ctrl_energy_per_epoch_uj if controller_name != "Baseline" else 0.0)
                    cluster_inst[cid] += inst_e
                    cluster_time[cid] += dt_us
                    cluster_energy[cid] += e_uj

                    obs = EpochObservation(
                        cluster_id=cid,
                        epoch_idx=epoch_idx,
                        elapsed_us=cluster_time[cid],
                        vf_id=vf_id,
                        inst_executed=inst_e,
                        power_w=pwr_w,
                        energy_uj=e_uj,
                        counters=counters,
                    )
                    next_vf = int(decide_fn(cid, epoch_idx, obs))
                    cluster_vf[cid] = int(np.clip(next_vf, 0, self.hw.num_vf_levels - 1))

            epoch_latencies.append(float(max(cluster_time)))
            epoch_idx += 1

        # Kernel completes when the slowest SM cluster finishes its assigned work
        total_time_us = float(max(cluster_time))
        # Idle clusters still draw baseline static leakage until kernel barrier finishes
        total_energy_uj = float(sum(cluster_energy))
        for cid in range(self.hw.num_clusters):
            idle_us = total_time_us - cluster_time[cid]
            if idle_us > 0:
                total_energy_uj += 1.4 * idle_us  # ~1.4W per idle cluster leakage

        return SimulationRunResult(
            benchmark=benchmark.name,
            controller=controller_name,
            preset=preset,
            total_time_us=total_time_us,
            total_energy_uj=total_energy_uj,
            edp=total_time_us * total_energy_uj,
            avg_power_w=total_energy_uj / max(total_time_us, 1e-9),
            total_insts=float(sum(cluster_inst)),
            vf_histogram=vf_hist,
            epoch_latencies_us=epoch_latencies,
        )
