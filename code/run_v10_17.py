"""Canonical v10.17 Base/RSOR runner.

The runner locks the thesis/paper profile: literature cable ampacities,
phasor CSOR, progressive CSOR/VSOR allocation, physical-phase RSOR and a
strict 100% loading threshold. Use the core module directly for ablations.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

import stage1_rsor_dpqoe_v10_17 as stage1


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUTS = (
    ROOT / "v10_17_inputs"
    if (ROOT / "v10_17_inputs").exists()
    else ROOT.parent / "inputs"
)
PV_FILENAME = "pv_profile_eskisehir_2022_03_21_10min.csv"


def final_config(inputs: Path, out_dir: Path, *, rsor_enable: bool, n_steps: int) -> stage1.Config:
    return stage1.Config(
        feeder_dir=inputs,
        mapping_csv=inputs / "house_mapping.csv",
        out_dir=out_dir,
        pv_profile_csv=inputs / PV_FILENAME,
        load_profile_csv=None,
        n_steps=int(n_steps),
        line_norm_amps=None,
        allow_uniform_line_ampacity=False,
        strict_ampacity_validation=True,
        csor_water_filling=True,
        vsor_progressive_filling=True,
        rsor_relief_physical_phase=True,
        rsor_enable=bool(rsor_enable),
        oe_security_loading_tol_pct=0.0,
        run_k_sensitivity=False,
        equivalence_scan=False,
        scenarios=("proposed",),
    )


def run_case(name: str, cfg: stage1.Config) -> Path:
    print(f"\n=== v10.17: {name} ===")
    start_dir = Path.cwd()
    try:
        stage1.run_all(cfg)
    finally:
        os.chdir(start_dir)
    return Path(cfg.out_dir) / "tables" / "summary_reproduction.csv"


def write_comparison(base_csv: Path, rsor_csv: Path, output: Path) -> None:
    base = pd.read_csv(base_csv).iloc[0]
    rsor = pd.read_csv(rsor_csv).iloc[0]
    e_base = float(base["total_generated_active_power_MWh"])
    e_rsor = float(rsor["total_generated_active_power_MWh"])
    q_base = float(base["total_q_absorption_kvarh"])
    q_rsor = float(rsor["total_q_absorption_kvarh"])

    def percent_change(new: float, reference: float) -> float:
        """Return a finite-reference percent change; short smoke runs may be zero."""
        if abs(reference) <= 1e-12:
            return float("nan")
        return 100.0 * (new - reference) / reference

    row = {
        "model_version": stage1.MODEL_VERSION,
        "base_energy_MWh": e_base,
        "rsor_energy_MWh": e_rsor,
        "energy_change_pct": percent_change(e_rsor, e_base),
        "base_q_absorption_kvarh": q_base,
        "rsor_q_absorption_kvarh": q_rsor,
        "q_absorption_change_pct": percent_change(q_rsor, q_base),
        "base_max_voltage_pu": float(base["max_voltage_pu"]),
        "rsor_max_voltage_pu": float(rsor["max_voltage_pu"]),
        "base_max_line_loading_pct": float(base["max_line_loading_pct"]),
        "rsor_max_line_loading_pct": float(rsor["max_line_loading_pct"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(output, index=False)
    print(f"\nComparison written to: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the locked v10.17 Base/RSOR comparison")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "outputs_pqoe_v10_17")
    parser.add_argument("--mode", choices=["base", "rsor", "both"], default="both")
    parser.add_argument("--steps", type=int, default=144, help="144 for the final 24-hour result")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = args.inputs.resolve()
    output = args.out.resolve()
    required = [
        inputs / "Master.dss",
        inputs / "house_mapping.csv",
        inputs / "house_load_profiles_10min.csv",
        inputs / PV_FILENAME,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing v10.17 inputs: " + ", ".join(missing))
    if args.steps <= 0 or args.steps > 144:
        raise ValueError("--steps must be in the range 1..144")

    summaries = {}
    if args.mode in {"base", "both"}:
        summaries["base"] = run_case(
            "base",
            final_config(inputs, output / "base", rsor_enable=False, n_steps=args.steps),
        )
    if args.mode in {"rsor", "both"}:
        summaries["rsor"] = run_case(
            "rsor",
            final_config(inputs, output / "rsor", rsor_enable=True, n_steps=args.steps),
        )
    if set(summaries) == {"base", "rsor"}:
        write_comparison(
            summaries["base"],
            summaries["rsor"],
            output / "v10_17_base_vs_rsor.csv",
        )


if __name__ == "__main__":
    main()
