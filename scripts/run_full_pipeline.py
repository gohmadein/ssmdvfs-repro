"""One-command end-to-end runner for the full SSMDVFS reproduction pipeline.

Usage:
  1) Offline verification without GPGPU-Sim (uses physics-informed SyntheticGPUSimAdapter):
       python scripts/run_full_pipeline.py --mode synthetic --output-root outputs/demo

  2) Real GPGPU-Sim + GPUWattch execution (after patching GPGPU-Sim per ADAPTATION_GUIDE.md):
       python scripts/run_full_pipeline.py --mode gpgpusim \
           --benchmark-bin-dir /path/to/compiled_benchmarks \
           --gpgpusim-config simulator/gpgpusim_hooks/titanx_dvfs.config \
           --output-root outputs/gpgpusim_run
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ssmdvfs.data_gen.collect_dataset import collect_full_dataset
from ssmdvfs.eval.plot_figures import generate_all_artifacts
from ssmdvfs.ml.train import run_training_pipeline
from ssmdvfs.runtime.evaluator import run_full_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full SSMDVFS reproduction pipeline.")
    parser.add_argument("--mode", choices=["synthetic", "gpgpusim"], default="synthetic")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/full_run"))
    parser.add_argument("--benchmark-bin-dir", type=Path, default=None)
    parser.add_argument("--gpgpusim-config", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-rfe", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = args.output_root
    data_dir = root / "data"
    model_dir = root / "models"
    eval_dir = root / "eval"
    fig_dir = root / "figures"

    print("=== [Stage 1/4] Offline Data Generation (Sec. III-A) ===")
    npz_path = collect_full_dataset(
        mode=args.mode,
        output_dir=data_dir,
        benchmark_bin_dir=args.benchmark_bin_dir,
        gpgpusim_config=args.gpgpusim_config,
        seed=args.seed,
    )

    print("\n=== [Stage 2/4] Feature Selection, Training, Compression & Pruning (Sec. III-C & IV) ===")
    run_training_pipeline(
        dataset_npz=npz_path,
        output_dir=model_dir,
        run_rfe=not args.skip_rfe,
        run_sweeps=not args.skip_sweeps,
        epochs_override=args.epochs,
        device=args.device,
    )

    print("\n=== [Stage 3/4] Full-System Microsecond-Scale Evaluation (Sec. V) ===")
    run_full_evaluation(
        model_dir=model_dir,
        output_dir=eval_dir,
        mode=args.mode,
        benchmark_bin_dir=args.benchmark_bin_dir,
        gpgpusim_config=args.gpgpusim_config,
        seed=args.seed,
    )

    print("\n=== [Stage 4/4] Generating Fig. 3, Table II, and Fig. 4 ===")
    generate_all_artifacts(model_dir=model_dir, eval_dir=eval_dir, fig_dir=fig_dir)
    print(f"\n[DONE] All artifacts saved under: {root.resolve()}")


if __name__ == "__main__":
    main()
