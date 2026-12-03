"""End-to-end training, layer-wise compression sweep, and two-stage pruning script (Sec. III-C, IV)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ssmdvfs.config import load_feature_config, load_hardware_config, load_model_config
from ssmdvfs.ml.dataset import NormalizationStats, SSMDVFSDataset, load_npz_dataset
from ssmdvfs.ml.export_cpp import export_model_to_cpp_header, export_model_to_json
from ssmdvfs.ml.feature_selection import evaluate_model, run_permutation_rfe
from ssmdvfs.ml.model import SSMDVFSNet
from ssmdvfs.ml.pruning import two_stage_prune


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: SSMDVFSNet,
    train_ds: SSMDVFSDataset,
    val_ds: SSMDVFSDataset,
    norm_stats: NormalizationStats,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    cal_loss_weight: float = 1.0,
    device: str = "cpu",
    enforce_masks: bool = False,
) -> Tuple[SSMDVFSNet, Dict[str, float]]:
    """Train or fine-tune SSMDVFSNet jointly on classification + regression losses."""
    model = model.to(device)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss(beta=0.5)

    best_score = -1e9
    best_state = None
    best_metrics = {"val_acc": 0.0, "val_mape": 100.0}

    for _ in range(epochs):
        model.train()
        for xb, yb, fb, inst_norm_b, _ in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            fb = fb.to(device)
            inst_norm_b = inst_norm_b.to(device)

            optimizer.zero_grad()
            logits, pred_norm = model(xb, fb)
            loss = ce_loss(logits, yb) + cal_loss_weight * reg_loss(pred_norm, inst_norm_b)
            loss.backward()
            optimizer.step()
            if enforce_masks:
                model.enforce_masks()
        scheduler.step()

        val_acc, val_mape = evaluate_model(model, val_ds, norm_stats, device=device)
        score = val_acc - 2.0 * val_mape
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {"val_acc": val_acc, "val_mape": val_mape}

    if best_state is not None:
        model.load_state_dict(best_state)
        if enforce_masks:
            model.enforce_masks()
    return model, best_metrics


def run_training_pipeline(
    dataset_npz: Path,
    output_dir: Path,
    run_rfe: bool = True,
    run_sweeps: bool = True,
    epochs_override: int | None = None,
    device: str = "cpu",
) -> Dict:
    hw = load_hardware_config()
    feat_cfg = load_feature_config()
    mcfg = load_model_config()
    tcfg = mcfg["training"]
    pcfg = mcfg["pruning"]

    set_seed(int(tcfg["seed"]))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(epochs_override or tcfg["epochs"])
    sweep_epochs = min(epochs, max(8, epochs // 2))
    ft_epochs = min(epochs, max(8, int(epochs_override // 2) if epochs_override else int(tcfg["finetune_epochs"])))
    loss_ratio = hw.data_gen_scaling_us / hw.data_gen_breakpoint_us

    report: Dict = {}

    # 1. Optional RFE validation on all 47 features (Sec. IV-A)
    if run_rfe:
        tr47, val47, test47, stats47 = load_npz_dataset(
            dataset_npz,
            selected_features=None,
            loss_horizon_ratio=loss_ratio,
            val_split_ratio=float(tcfg["val_split_ratio"]),
            seed=int(tcfg["seed"]),
        )
        m47 = SSMDVFSNet(
            input_dim=len(stats47.feature_names) + 1,
            num_classes=hw.num_vf_levels,
            dm_hidden_dims=mcfg["model"]["initial"]["dm_hidden_dims"],
            cal_hidden_dims=mcfg["model"]["initial"]["cal_hidden_dims"],
            calibrator_mode=mcfg["model"]["calibrator_mode"],
        )
        m47, _ = train_model(
            m47, tr47, val47, stats47,
            epochs=sweep_epochs,
            batch_size=int(tcfg["batch_size"]),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
            cal_loss_weight=float(tcfg["cal_loss_weight"]),
            device=device,
        )
        acc47, mape47 = evaluate_model(m47, test47, stats47, device=device)
        rfe_res = run_permutation_rfe(m47, val47, stats47, top_k=5, device=device, seed=int(tcfg["seed"]))
        report["rfe_47_features"] = {
            "test_acc_47": round(acc47, 2),
            "test_mape_47": round(mape47, 2),
            "top_10_ranked": [
                {"feature": f, "acc_drop": round(ad, 3), "mape_inc": round(mi, 3)}
                for f, ad, mi in rfe_res.feature_importance[:10]
            ],
            "top_5_discovered": rfe_res.top_features,
        }
        print(f"[RFE] 47-feature test Acc={acc47:.2f}%, MAPE={mape47:.2f}% | Top-5={rfe_res.top_features}")

    # 2. Load 5-feature Table I dataset
    tr5, val5, test5, stats5 = load_npz_dataset(
        dataset_npz,
        selected_features=feat_cfg.selected_features,
        loss_horizon_ratio=loss_ratio,
        val_split_ratio=float(tcfg["val_split_ratio"]),
        seed=int(tcfg["seed"]),
    )

    # 3. Train initial (pre-compressed, 6960 FLOPs) model
    initial_model = SSMDVFSNet(
        input_dim=len(stats5.feature_names) + 1,
        num_classes=hw.num_vf_levels,
        dm_hidden_dims=mcfg["model"]["initial"]["dm_hidden_dims"],
        cal_hidden_dims=mcfg["model"]["initial"]["cal_hidden_dims"],
        calibrator_mode=mcfg["model"]["calibrator_mode"],
    )
    initial_model, _ = train_model(
        initial_model, tr5, val5, stats5,
        epochs=epochs,
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        cal_loss_weight=float(tcfg["cal_loss_weight"]),
        device=device,
    )
    init_acc, init_mape = evaluate_model(initial_model, test5, stats5, device=device)
    torch.save(
        {"state_dict": initial_model.state_dict(), "summary": initial_model.summary(), "norm_stats": stats5.to_dict()},
        output_dir / "ssmdvfs_initial.pt",
    )
    print(
        f"[Initial] FLOPs={initial_model.count_flops()} | Test Acc={init_acc:.2f}%, MAPE={init_mape:.2f}%"
    )

    # 4. Layer-wise compression sweep (Fig. 3) + 912-FLOPs compressed architecture
    layer_curve: List[Dict] = []
    if run_sweeps:
        for cfg in pcfg["layer_sweep_configs"]:
            m_l = SSMDVFSNet(
                input_dim=len(stats5.feature_names) + 1,
                num_classes=hw.num_vf_levels,
                dm_hidden_dims=cfg["dm"],
                cal_hidden_dims=cfg["cal"],
                calibrator_mode=mcfg["model"]["calibrator_mode"],
            )
            m_l, _ = train_model(
                m_l, tr5, val5, stats5,
                epochs=sweep_epochs,
                batch_size=int(tcfg["batch_size"]),
                lr=float(tcfg["lr"]),
                weight_decay=float(tcfg["weight_decay"]),
                cal_loss_weight=float(tcfg["cal_loss_weight"]),
                device=device,
            )
            a, mp = evaluate_model(m_l, test5, stats5, device=device)
            layer_curve.append({"flops": m_l.count_flops(), "acc": round(a, 2), "mape": round(mp, 2), "dm": cfg["dm"], "cal": cfg["cal"]})

    # Train dedicated 912-FLOPs layer-compressed model before two-stage pruning
    layer_comp_model = SSMDVFSNet(
        input_dim=len(stats5.feature_names) + 1,
        num_classes=hw.num_vf_levels,
        dm_hidden_dims=mcfg["model"]["layer_compressed"]["dm_hidden_dims"],
        cal_hidden_dims=mcfg["model"]["layer_compressed"]["cal_hidden_dims"],
        calibrator_mode=mcfg["model"]["calibrator_mode"],
    )
    layer_comp_model, _ = train_model(
        layer_comp_model, tr5, val5, stats5,
        epochs=epochs,
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        cal_loss_weight=float(tcfg["cal_loss_weight"]),
        device=device,
    )
    lc_acc, lc_mape = evaluate_model(layer_comp_model, test5, stats5, device=device)
    print(
        f"[Layer-Compressed] FLOPs={layer_comp_model.count_flops()} | Test Acc={lc_acc:.2f}%, MAPE={lc_mape:.2f}%"
    )

    # 5. Two-stage pruning sweep (Fig. 3) + final (x1=0.6, x2=0.9) compressed model (Table II)
    pruning_curve: List[Dict] = []
    if run_sweeps:
        for x1 in pcfg["pruning_sweep_x1"]:
            pm, _ = two_stage_prune(layer_comp_model, x1=float(x1), x2=float(pcfg["x2_neuron_threshold"]))
            pm, _ = train_model(
                pm, tr5, val5, stats5,
                epochs=ft_epochs,
                batch_size=int(tcfg["batch_size"]),
                lr=float(tcfg["lr"]) * 0.5,
                weight_decay=float(tcfg["weight_decay"]),
                cal_loss_weight=float(tcfg["cal_loss_weight"]),
                device=device,
                enforce_masks=True,
            )
            a, mp = evaluate_model(pm, test5, stats5, device=device)
            pruning_curve.append({"x1": float(x1), "flops": pm.count_flops(active_only=True), "acc": round(a, 2), "mape": round(mp, 2)})

    final_pruned, prune_stats = two_stage_prune(
        layer_comp_model,
        x1=float(pcfg["x1_fine_grained"]),
        x2=float(pcfg["x2_neuron_threshold"]),
    )
    final_pruned, _ = train_model(
        final_pruned, tr5, val5, stats5,
        epochs=ft_epochs,
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]) * 0.5,
        weight_decay=float(tcfg["weight_decay"]),
        cal_loss_weight=float(tcfg["cal_loss_weight"]),
        device=device,
        enforce_masks=True,
    )
    pruned_acc, pruned_mape = evaluate_model(final_pruned, test5, stats5, device=device)
    torch.save(
        {"state_dict": final_pruned.state_dict(), "summary": final_pruned.summary(), "norm_stats": stats5.to_dict()},
        output_dir / "ssmdvfs_compressed.pt",
    )
    print(
        f"[Final Pruned] Active FLOPs={final_pruned.count_flops(active_only=True)} "
        f"(Dense={final_pruned.count_flops(active_only=False)}, dims={final_pruned.summary()['dm_hidden_dims']}/{final_pruned.summary()['cal_hidden_dims']}) | "
        f"Test Acc={pruned_acc:.2f}%, MAPE={pruned_mape:.2f}%"
    )

    # 6. Export compressed model for C++ GPGPU-Sim runtime
    export_model_to_cpp_header(
        final_pruned, stats5, output_dir / "ssmdvfs_weights.hpp", namespace="ssmdvfs_weights"
    )
    export_model_to_json(final_pruned, stats5, output_dir / "ssmdvfs_weights.json")

    report.update(
        {
            "table_ii": {
                "before_compression": {
                    "dm_hidden_dims": initial_model.summary()["dm_hidden_dims"],
                    "cal_hidden_dims": initial_model.summary()["cal_hidden_dims"],
                    "flops": initial_model.count_flops(active_only=False),
                    "accuracy_pct": round(init_acc, 2),
                    "mape_pct": round(init_mape, 2),
                },
                "layer_compressed": {
                    "dm_hidden_dims": layer_comp_model.summary()["dm_hidden_dims"],
                    "cal_hidden_dims": layer_comp_model.summary()["cal_hidden_dims"],
                    "flops": layer_comp_model.count_flops(active_only=False),
                    "accuracy_pct": round(lc_acc, 2),
                    "mape_pct": round(lc_mape, 2),
                },
                "after_compression": {
                    "dm_hidden_dims": final_pruned.summary()["dm_hidden_dims"],
                    "cal_hidden_dims": final_pruned.summary()["cal_hidden_dims"],
                    "dense_flops": final_pruned.count_flops(active_only=False),
                    "active_flops": final_pruned.count_flops(active_only=True),
                    "flops_reduction_pct": round(
                        100.0 * (1.0 - final_pruned.count_flops(active_only=True) / initial_model.count_flops(active_only=False)),
                        2,
                    ),
                    "accuracy_pct": round(pruned_acc, 2),
                    "mape_pct": round(pruned_mape, 2),
                },
            },
            "prune_stats": prune_stats,
            "fig3_layer_curve": layer_curve,
            "fig3_pruning_curve": pruning_curve,
        }
    )

    with open(output_dir / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, compress, and prune SSMDVFS model.")
    parser.add_argument("--dataset", type=Path, default=Path("outputs/data/ssmdvfs_dataset.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/models"))
    parser.add_argument("--skip-rfe", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_training_pipeline(
        dataset_npz=args.dataset,
        output_dir=args.output_dir,
        run_rfe=not args.skip_rfe,
        run_sweeps=not args.skip_sweeps,
        epochs_override=args.epochs,
        device=args.device,
    )


if __name__ == "__main__":
    main()
