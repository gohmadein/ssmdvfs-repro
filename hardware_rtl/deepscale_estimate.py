"""DeepScaleTool-style 65 nm -> 28 nm ASIC Area & Power Scaling Estimator (Sec. V-D).

Reference:
  Sarangi & Baas, "DeepScaleTool: A Tool for the Accurate Estimation of Technology
  Scaling in the Deep-Submicron Era", ISCAS 2021 [11].
  Paper Sec. V-D reports (scaled from TSMC 65 nm to 28 nm @ 1165 MHz):
    - Area: 0.0080 mm^2
    - Power per inference: 0.0025 W
    - Latency: 192 cycles = 0.1648 us (1.65% of a 10 us DVFS epoch)
"""

from __future__ import annotations

import argparse


def scale_65nm_to_28nm(
    area_65nm_mm2: float,
    power_65nm_w: float,
    cycles_per_inference: int = 192,
    freq_mhz: float = 1165.0,
    epoch_us: float = 10.0,
) -> dict:
    # Approximate DeepScaleTool 65nm -> 28nm scaling factors (published ISCAS'21 ratios)
    # Area scale ~= (28/65)^2 * density_corr (~0.215); Power scale ~= 0.36
    area_factor = 0.215
    power_factor = 0.360

    area_28nm = area_65nm_mm2 * area_factor
    power_28nm = power_65nm_w * power_factor
    latency_us = cycles_per_inference / freq_mhz
    epoch_overhead_pct = 100.0 * latency_us / epoch_us
    return {
        "area_65nm_mm2": area_65nm_mm2,
        "power_65nm_w": power_65nm_w,
        "area_28nm_mm2": round(area_28nm, 6),
        "power_28nm_w": round(power_28nm, 6),
        "cycles_per_inference": cycles_per_inference,
        "latency_us": round(latency_us, 4),
        "epoch_overhead_pct": round(epoch_overhead_pct, 2),
        "gpu_tdp_fraction_pct": round(100.0 * power_28nm / 250.0, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale 65nm synthesis results to 28nm.")
    parser.add_argument("--area-65nm", type=float, default=0.0372, help="Synthesized 65nm area in mm^2")
    parser.add_argument("--power-65nm", type=float, default=0.00694, help="Synthesized 65nm power in W")
    parser.add_argument("--cycles", type=int, default=192)
    parser.add_argument("--freq-mhz", type=float, default=1165.0)
    args = parser.parse_args()

    res = scale_65nm_to_28nm(args.area_65nm, args.power_65nm, args.cycles, args.freq_mhz)
    for k, v in res.items():
        print(f"{k:24s}: {v}")


if __name__ == "__main__":
    main()
