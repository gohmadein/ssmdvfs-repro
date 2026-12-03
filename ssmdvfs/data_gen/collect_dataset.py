"""Offline dataset collection CLI (SSMDVFS Sec. III-A).

Collects 47 performance counters, 6-level V/f labels, (T_f - T_0)/T_0 performance loss,
and frequency-scaling window instruction counts across all training & validation benchmarks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from ssmdvfs.config import (
    load_benchmarks_config,
    load_feature_config,
    load_hardware_config,
)
from ssmdvfs.data_gen.protocol import DataSample, collect_samples_for_benchmark, samples_to_arrays
from ssmdvfs.data_gen.simulator_adapter import GPGPUSimAdapter, SyntheticGPUSimAdapter


def collect_full_dataset(
    mode: str = "synthetic",
    output_dir: Path = Path("outputs/data"),
    num_breakpoints: int = 3,
    clusters_per_breakpoint: int = 8,
    benchmark_bin_dir: Path | None = None,
    gpgpusim_config: Path | None = None,
    seed: int = 42,
) -> Path:
    hw = load_hardware_config()
    feat_cfg = load_feature_config()
    benches = load_benchmarks_config()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if mode == "synthetic":
        adapter = SyntheticGPUSimAdapter(hw, feat_cfg, seed=seed)
    elif mode == "gpgpusim":
        if benchmark_bin_dir is None or gpgpusim_config is None:
            raise ValueError("--benchmark-bin-dir and --gpgpusim-config are required in gpgpusim mode.")
        adapter = GPGPUSimAdapter(
            hw=hw,
            feat_cfg=feat_cfg,
            benchmark_bin_dir=benchmark_bin_dir,
            gpgpusim_config=gpgpusim_config,
            work_dir=output_dir / "gpgpusim_scratch",
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    all_samples: List[DataSample] = []
    # Deduplicate while preserving split labels (training set excludes >50% of eval benchmarks)
    train_names = {b.name for b in benches["train"]}
    for b in benches["train"]:
        all_samples.extend(
            collect_samples_for_benchmark(
                adapter, b, "train", hw, feat_cfg, num_breakpoints, clusters_per_breakpoint
            )
        )
    for b in benches["eval"]:
        if b.name in train_names:
            continue
        all_samples.extend(
            collect_samples_for_benchmark(
                adapter, b, "test", hw, feat_cfg, num_breakpoints, clusters_per_breakpoint
            )
        )

    train_samples = [s for s in all_samples if s.split == "train"]
    test_samples = [s for s in all_samples if s.split == "test"]

    train_arr = samples_to_arrays(train_samples, feat_cfg.all_47_features, hw)
    test_arr = samples_to_arrays(test_samples, feat_cfg.all_47_features, hw)

    npz_path = output_dir / "ssmdvfs_dataset.npz"
    np.savez_compressed(
        npz_path,
        train_X=train_arr["X_counters"],
        train_perf_loss=train_arr["perf_loss"],
        train_vf_labels=train_arr["vf_labels"],
        train_freq_norm=train_arr["freq_norm"],
        train_inst_targets=train_arr["inst_targets"],
        train_benchmarks=train_arr["benchmarks"],
        test_X=test_arr["X_counters"],
        test_perf_loss=test_arr["perf_loss"],
        test_vf_labels=test_arr["vf_labels"],
        test_freq_norm=test_arr["freq_norm"],
        test_inst_targets=test_arr["inst_targets"],
        test_benchmarks=test_arr["benchmarks"],
        feature_names=train_arr["feature_names"],
    )

    # Also save a human-inspectable CSV summary
    rows = []
    for s in all_samples:
        row = {
            "benchmark": s.benchmark,
            "suite": s.suite,
            "split": s.split,
            "bp_idx": s.breakpoint_idx,
            "cluster_id": s.cluster_id,
            "vf_id": s.vf_id,
            "freq_mhz": s.freq_mhz,
            "voltage_v": s.voltage_v,
            "perf_loss": s.perf_loss,
            "window_inst_num": s.window_inst_num,
        }
        for k in feat_cfg.selected_features:
            row[k] = s.counters[k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "ssmdvfs_summary.csv", index=False)
    print(f"[DataGen] Saved {len(train_samples)} train and {len(test_samples)} test samples -> {npz_path}")
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect SSMDVFS offline dataset.")
    parser.add_argument("--mode", choices=["synthetic", "gpgpusim"], default="synthetic")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--num-breakpoints", type=int, default=3)
    parser.add_argument("--clusters-per-bp", type=int, default=8)
    parser.add_argument("--benchmark-bin-dir", type=Path, default=None)
    parser.add_argument("--gpgpusim-config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    collect_full_dataset(
        mode=args.mode,
        output_dir=args.output_dir,
        num_breakpoints=args.num_breakpoints,
        clusters_per_breakpoint=args.clusters_per_bp,
        benchmark_bin_dir=args.benchmark_bin_dir,
        gpgpusim_config=args.gpgpusim_config,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
