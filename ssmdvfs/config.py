"""Configuration dataclasses and YAML loaders for SSMDVFS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "configs"


@dataclass(frozen=True)
class VFLevel:
    id: int
    voltage_v: float
    freq_mhz: float


@dataclass(frozen=True)
class HardwareConfig:
    name: str
    codename: str
    tech_node_nm: int
    num_clusters: int
    tdp_watts: float
    dvfs_granularity: str
    epoch_us: float
    data_gen_feature_us: float
    data_gen_scaling_us: float
    data_gen_breakpoint_us: float
    sim_max_duration_us: float
    controller_latency_cycles: int
    ivr_transition_us: float
    vf_levels: List[VFLevel]
    default_vf_id: int
    dynamic_voltage_exp: float
    dynamic_freq_exp: float
    leakage_voltage_exp: float
    controller_power_w: float

    @property
    def default_vf(self) -> VFLevel:
        return self.vf_levels[self.default_vf_id]

    @property
    def num_vf_levels(self) -> int:
        return len(self.vf_levels)

    def normalize_freq(self, vf_id: int) -> float:
        """Normalize frequency to [0, 1] relative to max/default frequency."""
        return self.vf_levels[vf_id].freq_mhz / self.default_vf.freq_mhz


@dataclass(frozen=True)
class FeatureConfig:
    selected_features: List[str]
    all_47_features: List[str]
    categories: Dict[str, List[str]]
    gpgpusim_counter_mapping: Dict[str, str]


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    suite: str
    profile: str
    args: str = ""
    in_fig4: bool = False
    seen_in_train: bool = False


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_hardware_config(path: Path | None = None) -> HardwareConfig:
    raw = load_yaml(path or (CONFIG_DIR / "titanx_vf.yaml"))
    arch = raw["architecture"]
    timing = raw["timing"]
    ps = raw["power_scaling"]
    vf_levels = [
        VFLevel(id=int(item["id"]), voltage_v=float(item["voltage_v"]), freq_mhz=float(item["freq_mhz"]))
        for item in raw["vf_levels"]
    ]
    return HardwareConfig(
        name=str(arch["name"]),
        codename=str(arch["codename"]),
        tech_node_nm=int(arch["tech_node_nm"]),
        num_clusters=int(arch["num_clusters"]),
        tdp_watts=float(arch["tdp_watts"]),
        dvfs_granularity=str(arch["dvfs_granularity"]),
        epoch_us=float(timing["epoch_us"]),
        data_gen_feature_us=float(timing["data_gen_feature_us"]),
        data_gen_scaling_us=float(timing["data_gen_scaling_us"]),
        data_gen_breakpoint_us=float(timing["data_gen_breakpoint_us"]),
        sim_max_duration_us=float(timing["sim_max_duration_us"]),
        controller_latency_cycles=int(timing["controller_latency_cycles"]),
        ivr_transition_us=float(timing["ivr_transition_us"]),
        vf_levels=vf_levels,
        default_vf_id=int(raw["default_vf_id"]),
        dynamic_voltage_exp=float(ps["dynamic_voltage_exp"]),
        dynamic_freq_exp=float(ps["dynamic_freq_exp"]),
        leakage_voltage_exp=float(ps["leakage_voltage_exp"]),
        controller_power_w=float(ps["controller_power_w"]),
    )


def load_feature_config(path: Path | None = None) -> FeatureConfig:
    raw = load_yaml(path or (CONFIG_DIR / "features.yaml"))
    cats = raw["all_47_features"]
    all_feats: List[str] = []
    for key in ("power_metrics", "instruction_metrics", "execution_stall_metrics"):
        all_feats.extend(cats[key])
    assert len(all_feats) == 47, f"Expected 47 features, got {len(all_feats)}"
    return FeatureConfig(
        selected_features=list(raw["selected_features"]),
        all_47_features=all_feats,
        categories=cats,
        gpgpusim_counter_mapping=dict(raw["gpgpusim_counter_mapping"]),
    )


def load_model_config(path: Path | None = None) -> Dict[str, Any]:
    return load_yaml(path or (CONFIG_DIR / "model.yaml"))


def load_benchmarks_config(path: Path | None = None) -> Dict[str, List[BenchmarkSpec]]:
    raw = load_yaml(path or (CONFIG_DIR / "benchmarks.yaml"))["benchmarks"]
    train = [BenchmarkSpec(**item, seen_in_train=True) for item in raw["train"]]
    eval_specs = [BenchmarkSpec(**item) for item in raw["eval"]]
    # Paper Sec. V-A: some eval programs are included in training while >50% are unseen
    train_extra = [b for b in eval_specs if b.seen_in_train]
    return {
        "train": train + train_extra,
        "eval": eval_specs,
        "fig4": [b for b in eval_specs if b.in_fig4],
    }
