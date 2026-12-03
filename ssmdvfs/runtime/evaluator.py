"""Full-system closed-loop evaluator across all Fig. 4 benchmarks and 10%/20% presets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from ssmdvfs.config import (
    load_benchmarks_config,
    load_feature_config,
    load_hardware_config,
    load_model_config,
)
from ssmdvfs.data_gen.simulator_adapter import (
    GPGPUSimAdapter,
    SimulationRunResult,
    SyntheticGPUSimAdapter,
)
from ssmdvfs.ml.dataset import NormalizationStats
from ssmdvfs.ml.model import SSMDVFSNet
from ssmdvfs.runtime.baselines import (
    FLEMMABaselineController,
    PCSTALLBaselineController,
    StaticBaselineController,
)
from ssmdvfs.runtime.calibrator import CalibratorParams, SSMDVFSRuntimeController


def _load_checkpoint(ckpt_path: Path) -> tuple[SSMDVFSNet, NormalizationStats]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    s = ckpt["summary"]
    model = SSMDVFSNet(
        input_dim=int(s["input_dim"]),
        num_classes=int(s["num_classes"]),
        dm_hidden_dims=list(s["dm_hidden_dims"]),
        cal_hidden_dims=list(s["cal_hidden_dims"]),
        calibrator_mode=str(s["calibrator_mode"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    norm_stats = NormalizationStats.from_dict(ckpt["norm_stats"])
    return model, norm_stats


def run_full_evaluation(
    model_dir: Path,
    output_dir: Path,
    mode: str = "synthetic",
    benchmark_bin_dir: Path | None = None,
    gpgpusim_config: Path | None = None,
    seed: int = 42,
) -> Dict:
    hw = load_hardware_config()
    feat_cfg = load_feature_config()
    mcfg = load_model_config()
    benches = load_benchmarks_config()["fig4"]

    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    init_model, norm_stats = _load_checkpoint(model_dir / "ssmdvfs_initial.pt")
    comp_model, _ = _load_checkpoint(model_dir / "ssmdvfs_compressed.pt")

    cal_cfg = CalibratorParams(
        k_down=float(mcfg["calibrator"]["k_down"]),
        k_up=float(mcfg["calibrator"]["k_up"]),
        min_preset=float(mcfg["calibrator"]["min_preset"]),
        deadband_ratio=float(mcfg["calibrator"]["deadband_ratio"]),
    )

    if mode == "synthetic":
        adapter = SyntheticGPUSimAdapter(hw, feat_cfg, seed=seed)
    elif mode == "gpgpusim":
        if benchmark_bin_dir is None or gpgpusim_config is None:
            raise ValueError("--benchmark-bin-dir and --gpgpusim-config required for gpgpusim mode.")
        adapter = GPGPUSimAdapter(
            hw=hw,
            feat_cfg=feat_cfg,
            benchmark_bin_dir=benchmark_bin_dir,
            gpgpusim_config=gpgpusim_config,
            work_dir=output_dir / "gpgpusim_eval_scratch",
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    presets = [float(p) for p in mcfg["evaluation"]["perf_loss_presets"]]
    rows: List[Dict] = []

    for preset in presets:
        for b in benches:
            controllers = [
                ("Baseline", StaticBaselineController(hw)),
                ("PCSTALL", PCSTALLBaselineController(hw, preset)),
                ("F-LEMMA", FLEMMABaselineController(hw, preset, seed=seed)),
                (
                    "SSMDVFS(without Calibrator)",
                    SSMDVFSRuntimeController(init_model, norm_stats, hw, preset, enable_calibrator=False, cal_params=cal_cfg),
                ),
                (
                    "SSMDVFS(with Calibrator)",
                    SSMDVFSRuntimeController(init_model, norm_stats, hw, preset, enable_calibrator=True, cal_params=cal_cfg),
                ),
                (
                    "SSMDVFS(compressed)",
                    SSMDVFSRuntimeController(comp_model, norm_stats, hw, preset, enable_calibrator=True, cal_params=cal_cfg),
                ),
            ]
            bench_results: Dict[str, SimulationRunResult] = {}
            for cname, ctrl in controllers:
                res = adapter.run_closed_loop(b, cname, preset, ctrl.decide)
                bench_results[cname] = res

            base_res = bench_results["Baseline"]
            for cname, res in bench_results.items():
                rows.append(
                    {
                        "preset": preset,
                        "benchmark": b.name,
                        "suite": b.suite,
                        "seen_in_train": b.seen_in_train,
                        "controller": cname,
                        "total_time_us": round(res.total_time_us, 4),
                        "total_energy_uj": round(res.total_energy_uj, 4),
                        "edp": round(res.edp, 4),
                        "norm_latency": round(res.total_time_us / max(base_res.total_time_us, 1e-9), 4),
                        "norm_edp": round(res.edp / max(base_res.edp, 1e-9), 4),
                        "avg_power_w": round(res.avg_power_w, 3),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "eval_results.csv", index=False)

    # Aggregate summary metrics matching Sec. V-C claims
    summary: Dict[str, Dict[str, float]] = {}
    for cname, grp in df.groupby("controller"):
        summary[str(cname)] = {
            "mean_norm_edp": round(float(grp["norm_edp"].mean()), 4),
            "mean_norm_latency": round(float(grp["norm_latency"].mean()), 4),
            "edp_reduction_vs_baseline_pct": round(float((1.0 - grp["norm_edp"].mean()) * 100.0), 2),
        }

    comp_edp = summary["SSMDVFS(compressed)"]["mean_norm_edp"]
    pc_edp = summary["PCSTALL"]["mean_norm_edp"]
    fl_edp = summary["F-LEMMA"]["mean_norm_edp"]
    summary["comparisons"] = {
        "compressed_vs_baseline_edp_reduction_pct": round((1.0 - comp_edp) * 100.0, 2),
        "compressed_vs_pcstall_edp_reduction_pct": round((1.0 - comp_edp / max(pc_edp, 1e-9)) * 100.0, 2),
        "compressed_vs_flemma_edp_reduction_pct": round((1.0 - comp_edp / max(fl_edp, 1e-9)) * 100.0, 2),
    }

    with open(output_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[Eval] Summary (averaged across 10% & 20% presets):")
    for k, v in summary.items():
        if k != "comparisons":
            print(f"  {k:30s} -> Norm EDP={v['mean_norm_edp']:.4f}, Norm Lat={v['mean_norm_latency']:.4f}")
    print("[Eval] Comparisons:", summary["comparisons"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-system SSMDVFS evaluation.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/models"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--mode", choices=["synthetic", "gpgpusim"], default="synthetic")
    parser.add_argument("--benchmark-bin-dir", type=Path, default=None)
    parser.add_argument("--gpgpusim-config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_full_evaluation(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        mode=args.mode,
        benchmark_bin_dir=args.benchmark_bin_dir,
        gpgpusim_config=args.gpgpusim_config,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
