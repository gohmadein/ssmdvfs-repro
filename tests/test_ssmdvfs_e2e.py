"""Automated end-to-end verification tests for SSMDVFS reproduction codebase."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ssmdvfs.config import (
    load_benchmarks_config,
    load_feature_config,
    load_hardware_config,
    load_model_config,
)
from ssmdvfs.data_gen.collect_dataset import collect_full_dataset
from ssmdvfs.eval.plot_figures import generate_all_artifacts
from ssmdvfs.ml.model import SSMDVFSNet
from ssmdvfs.ml.pruning import two_stage_prune
from ssmdvfs.ml.train import run_training_pipeline
from ssmdvfs.runtime.evaluator import run_full_evaluation


def test_config_and_exact_paper_flops():
    hw = load_hardware_config()
    feat = load_feature_config()
    mcfg = load_model_config()
    benches = load_benchmarks_config()

    # Hardware specs from Sec. III-A & V-A
    assert hw.num_clusters == 24
    assert hw.num_vf_levels == 6
    assert hw.default_vf.voltage_v == 1.155
    assert hw.default_vf.freq_mhz == 1165.0
    assert hw.vf_levels[0].voltage_v == 1.0 and hw.vf_levels[0].freq_mhz == 683.0
    assert len(feat.all_47_features) == 47
    assert len(feat.selected_features) == 5
    assert len(benches["fig4"]) == 9

    # Exact FLOPs verification against Table II & Sec. IV-B
    init_net = SSMDVFSNet(
        input_dim=6,
        num_classes=6,
        dm_hidden_dims=mcfg["model"]["initial"]["dm_hidden_dims"],
        cal_hidden_dims=mcfg["model"]["initial"]["cal_hidden_dims"],
        calibrator_mode="shared_trunk",
    )
    assert init_net.count_flops(active_only=False) == 6960

    lc_net = SSMDVFSNet(
        input_dim=6,
        num_classes=6,
        dm_hidden_dims=mcfg["model"]["layer_compressed"]["dm_hidden_dims"],
        cal_hidden_dims=mcfg["model"]["layer_compressed"]["cal_hidden_dims"],
        calibrator_mode="shared_trunk",
    )
    assert lc_net.count_flops(active_only=False) == 912

    pruned_net, pstats = two_stage_prune(lc_net, x1=0.60, x2=0.90)
    assert pruned_net.count_flops(active_only=True) < 420
    assert pstats["after_active_flops"] <= 400


def test_end_to_end_synthetic_pipeline(tmp_path: Path):
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"
    fig_dir = tmp_path / "figures"

    npz_path = collect_full_dataset(
        mode="synthetic",
        output_dir=data_dir,
        num_breakpoints=2,
        clusters_per_breakpoint=4,
        seed=42,
    )
    assert npz_path.exists()

    report = run_training_pipeline(
        dataset_npz=npz_path,
        output_dir=model_dir,
        run_rfe=True,
        run_sweeps=True,
        epochs_override=15,
        device="cpu",
    )
    assert (model_dir / "ssmdvfs_initial.pt").exists()
    assert (model_dir / "ssmdvfs_compressed.pt").exists()
    assert (model_dir / "ssmdvfs_weights.hpp").exists()
    assert (model_dir / "ssmdvfs_weights.json").exists()
    assert report["table_ii"]["before_compression"]["flops"] == 6960
    assert report["table_ii"]["layer_compressed"]["flops"] == 912
    assert report["table_ii"]["after_compression"]["active_flops"] < 450

    summary = run_full_evaluation(
        model_dir=model_dir,
        output_dir=eval_dir,
        mode="synthetic",
        seed=42,
    )
    assert (eval_dir / "eval_results.csv").exists()
    assert "SSMDVFS(compressed)" in summary
    assert summary["SSMDVFS(compressed)"]["mean_norm_edp"] < 1.0

    generate_all_artifacts(model_dir=model_dir, eval_dir=eval_dir, fig_dir=fig_dir)
    assert (fig_dir / "fig3_compression_pruning.png").exists()
    assert (fig_dir / "table_ii_model_info.md").exists()
    assert (fig_dir / "fig4_edp_latency.png").exists()
