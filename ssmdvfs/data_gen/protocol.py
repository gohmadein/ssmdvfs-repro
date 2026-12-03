"""SSMDVFS Sec. III-A Data Generation Protocol.

Implements the exact 100 us workload-breakpoint measurement cycle:
  1. Run benchmark at f_default (1.155 V, 1165 MHz) until T0 ~= 100 us; record
     workload breakpoint instruction count I_bp and baseline time T0.
  2. For each of the 6 candidate V/f operating points f_k:
       - [0, 10 us]:  Feature Collection Window at f_default -> collect 47 counters.
       - [10, 20 us]: Frequency Scaling Window at f_k -> record executed instructions I_win(f_k).
       - [20 us, Tf]: Revert to f_default until total executed instructions == I_bp -> measure T_f.
  3. Compute actual performance loss: perf_loss = (T_f - T0) / T0.
     (Also supports effective single-window normalized loss scaling for online preset matching.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from ssmdvfs.config import BenchmarkSpec, FeatureConfig, HardwareConfig


@dataclass
class DataSample:
    benchmark: str
    suite: str
    split: str
    breakpoint_idx: int
    cluster_id: int
    vf_id: int
    freq_mhz: float
    voltage_v: float
    perf_loss: float
    window_inst_num: float
    t0_us: float
    tf_us: float
    counters: Dict[str, float]


def compute_perf_loss(t0_us: float, tf_us: float) -> float:
    """Compute (T_f - T_0) / T_0 with non-negative safeguard for simulation jitter."""
    if t0_us <= 0.0:
        raise ValueError(f"t0_us must be positive, got {t0_us}")
    return max(0.0, (tf_us - t0_us) / t0_us)


def samples_to_arrays(
    samples: List[DataSample],
    feature_names: List[str],
    hw: HardwareConfig,
) -> Dict[str, np.ndarray]:
    """Convert collected DataSample objects into dense numpy arrays for ML training."""
    n = len(samples)
    f_dim = len(feature_names)
    X_counters = np.zeros((n, f_dim), dtype=np.float32)
    perf_loss = np.zeros((n,), dtype=np.float32)
    vf_labels = np.zeros((n,), dtype=np.int64)
    freq_norm = np.zeros((n,), dtype=np.float32)
    inst_targets = np.zeros((n,), dtype=np.float32)
    benchmarks = np.empty((n,), dtype=object)

    for i, s in enumerate(samples):
        for j, name in enumerate(feature_names):
            X_counters[i, j] = float(s.counters[name])
        perf_loss[i] = float(s.perf_loss)
        vf_labels[i] = int(s.vf_id)
        freq_norm[i] = float(hw.normalize_freq(s.vf_id))
        inst_targets[i] = float(s.window_inst_num)
        benchmarks[i] = s.benchmark

    return {
        "X_counters": X_counters,
        "perf_loss": perf_loss,
        "vf_labels": vf_labels,
        "freq_norm": freq_norm,
        "inst_targets": inst_targets,
        "benchmarks": benchmarks,
        "feature_names": np.array(feature_names, dtype=object),
    }


def collect_samples_for_benchmark(
    adapter,
    benchmark: BenchmarkSpec,
    split: str,
    hw: HardwareConfig,
    feat_cfg: FeatureConfig,
    num_breakpoints: int = 3,
    clusters_per_breakpoint: int = 8,
) -> List[DataSample]:
    """Run the 6-V/f data generation protocol for one benchmark using any simulator adapter."""
    samples: List[DataSample] = []
    for bp_idx in range(num_breakpoints):
        start_us = bp_idx * hw.data_gen_breakpoint_us
        bp_info = adapter.run_baseline_breakpoint(
            benchmark=benchmark,
            start_us=start_us,
            horizon_us=hw.data_gen_breakpoint_us,
        )
        t0_us = bp_info["t0_us"]
        i_bp = bp_info["breakpoint_insts"]
        base_counters_by_cluster = bp_info["feature_window_counters"]

        cluster_ids = sorted(base_counters_by_cluster.keys())[:clusters_per_breakpoint]

        for vf in hw.vf_levels:
            scaled_res = adapter.run_frequency_scaled_probe(
                benchmark=benchmark,
                start_us=start_us,
                feature_us=hw.data_gen_feature_us,
                scaling_us=hw.data_gen_scaling_us,
                breakpoint_insts=i_bp,
                target_vf_id=vf.id,
            )
            for cid in cluster_ids:
                tf_us = scaled_res["tf_us_by_cluster"][cid]
                win_inst = scaled_res["window_inst_by_cluster"][cid]
                loss_val = compute_perf_loss(t0_us, tf_us)
                samples.append(
                    DataSample(
                        benchmark=benchmark.name,
                        suite=benchmark.suite,
                        split=split,
                        breakpoint_idx=bp_idx,
                        cluster_id=cid,
                        vf_id=vf.id,
                        freq_mhz=vf.freq_mhz,
                        voltage_v=vf.voltage_v,
                        perf_loss=loss_val,
                        window_inst_num=win_inst,
                        t0_us=t0_us,
                        tf_us=tf_us,
                        counters=base_counters_by_cluster[cid],
                    )
                )
    return samples
