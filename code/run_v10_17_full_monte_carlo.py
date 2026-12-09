"""Resumable 100-sample Monte Carlo validation for v10.17.

The submitted article's v10.13 Monte Carlo runner must not be used for revised
claims.  This replacement imports the locked v10.17 core and records the
sample design, input hashes, partial results, and confidence intervals needed
for reproducible article tables and figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import stage1_rsor_dpqoe_v10_17 as stage1
from run_v10_17 import DEFAULT_INPUTS, PV_FILENAME, final_config
from run_v10_17_article_suite import _compatible_deterministic_case


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT.parent / "outputs_pqoe_v10_17_full_monte_carlo"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_inputs(inputs: Path) -> None:
    required = [
        inputs / "Master.dss",
        inputs / "house_mapping.csv",
        inputs / "house_load_profiles_10min.csv",
        inputs / PV_FILENAME,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing v10.17 inputs: " + ", ".join(missing))


def normal_ppf(u: np.ndarray) -> np.ndarray:
    """Acklam approximation of the standard-normal inverse CDF."""

    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ]
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ]
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ]
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ]
    )
    plow = 0.02425
    phigh = 1.0 - plow
    u = np.clip(np.asarray(u, dtype=float), 1e-12, 1.0 - 1e-12)
    x = np.zeros_like(u)
    low = u < plow
    high = u > phigh
    middle = ~(low | high)
    if np.any(low):
        q = np.sqrt(-2.0 * np.log(u[low]))
        x[low] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if np.any(middle):
        q = u[middle] - 0.5
        r = q * q
        x[middle] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    if np.any(high):
        q = np.sqrt(-2.0 * np.log(1.0 - u[high]))
        x[high] = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    return x


def latin_hypercube(n: int, dimensions: int, rng: np.random.Generator) -> np.ndarray:
    cuts = np.linspace(0.0, 1.0, n + 1)
    sample = rng.uniform(cuts[:-1], cuts[1:], size=(dimensions, n)).T
    for column in range(dimensions):
        rng.shuffle(sample[:, column])
    return sample


def make_samples(args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    dimensions = 3 if args.include_penetration else 2
    if args.sampling == "lhs":
        unit = latin_hypercube(args.samples, dimensions, rng)
    else:
        unit = rng.random((args.samples, dimensions))

    pv_factor = np.clip(
        1.0 + args.pv_sigma * normal_ppf(unit[:, 0]),
        args.pv_min_factor,
        args.pv_max_factor,
    )
    load_factor = np.clip(
        1.0 + args.load_sigma * normal_ppf(unit[:, 1]),
        args.load_min_factor,
        args.load_max_factor,
    )
    if args.include_penetration:
        penetration = args.penetration_min + unit[:, 2] * (1.0 - args.penetration_min)
    else:
        penetration = np.ones(args.samples)

    return pd.DataFrame(
        {
            "sample_id": [f"mc_{index + 1:04d}" for index in range(args.samples)],
            "pv_factor": pv_factor,
            "load_factor": load_factor,
            "pv_scale": args.base_pv_scale * pv_factor,
            "load_scale": args.base_load_scale * load_factor,
            "pv_penetration_fraction": penetration,
        }
    )


def _base_config(args: argparse.Namespace) -> stage1.Config:
    cfg = final_config(
        args.inputs,
        args.out / "_configuration_template",
        rsor_enable=True,
        n_steps=args.steps,
    )
    return replace(
        cfg,
        pv_scale=float(args.base_pv_scale),
        load_scale=float(args.base_load_scale),
        pv_penetration_fraction=1.0,
        rsor_enable=True,
        rsor_ablation_mode="full",
        rsor_score_normalization="percentile",
        rsor_q_min_factor=float(args.rsor_q_min_factor),
        rsor_score_percentile=float(args.rsor_score_percentile),
        rsor_responsibility_exponent=1.0,
        rsor_effectiveness_exponent=1.0,
        rsor_burden_exponent=float(args.rsor_burden_exponent),
        rsor_responsibility_gain=float(args.rsor_responsibility_gain),
        rsor_burden_gain=float(args.rsor_burden_gain),
        scenarios=("proposed",),
        run_k_sensitivity=False,
        equivalence_scan=False,
    )


def _run_model(cfg: stage1.Config) -> None:
    start_dir = Path.cwd()
    try:
        stage1.run_all(cfg)
    finally:
        os.chdir(start_dir)


def _read_summary(out_dir: Path) -> Dict[str, object]:
    path = out_dir / "tables" / "summary_reproduction.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Monte Carlo sample summary: {path}")
    frame = pd.read_csv(path)
    selected = frame[frame["scenario"] == "proposed"]
    if selected.empty:
        raise RuntimeError(f"Proposed scenario is missing from: {path}")
    return selected.iloc[0].to_dict()


def _enrich(
    result: Dict[str, object],
    cfg: stage1.Config,
    sample: pd.Series,
    elapsed_s: float,
) -> Dict[str, object]:
    row = dict(result)
    row.update(
        {
            "sample_id": sample["sample_id"],
            "pv_factor": float(sample["pv_factor"]),
            "load_factor": float(sample["load_factor"]),
            "pv_scale": float(sample["pv_scale"]),
            "load_scale": float(sample["load_scale"]),
            "pv_penetration_fraction": float(sample["pv_penetration_fraction"]),
            "elapsed_wall_time_s": float(elapsed_s),
            "model_version": stage1.MODEL_VERSION,
            "n_steps": int(cfg.n_steps),
            "rsor_q_min_factor": float(cfg.rsor_q_min_factor),
            "rsor_score_percentile": float(cfg.rsor_score_percentile),
            "rsor_responsibility_gain": float(cfg.rsor_responsibility_gain),
            "rsor_burden_gain": float(cfg.rsor_burden_gain),
            "rsor_burden_exponent": float(cfg.rsor_burden_exponent),
        }
    )
    return row


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = z * math.sqrt(
        (proportion * (1.0 - proportion) + z * z / (4.0 * total)) / total
    ) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _numeric(results: pd.DataFrame, column: str) -> pd.Series:
    if column not in results.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(results[column], errors="coerce")


def summarize_results(results: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    tables = out_dir / "suite_tables"
    tables.mkdir(parents=True, exist_ok=True)
    results = results.sort_values("sample_id").reset_index(drop=True)
    results.to_csv(tables / "monte_carlo_full_results.csv", index=False)

    n = len(results)
    overvoltage = _numeric(results, "customers_with_OV").fillna(0.0)
    overcurrent = _numeric(results, "lines_with_OC").fillna(0.0)
    ov_count = int((overvoltage > 0.0).sum())
    oc_count = int((overcurrent > 0.0).sum())
    ov_ci = _wilson_interval(ov_count, n)
    oc_ci = _wilson_interval(oc_count, n)

    metrics = {
        "generated_active_power_MWh": "total_generated_active_power_MWh",
        "curtailed_energy_MWh": "total_curtailed_energy_MWh",
        "q_absorption_kvarh": "total_q_absorption_kvarh",
        "max_line_loading_pct": "max_line_loading_pct",
        "max_voltage_pu": "max_voltage_pu",
    }
    summary: Dict[str, object] = {
        "model_version": stage1.MODEL_VERSION,
        "n_samples": n,
        "ov_violation_count": ov_count,
        "oc_violation_count": oc_count,
        "ov_violation_probability": ov_count / n if n else np.nan,
        "oc_violation_probability": oc_count / n if n else np.nan,
        "ov_probability_ci95_low": ov_ci[0],
        "ov_probability_ci95_high": ov_ci[1],
        "oc_probability_ci95_low": oc_ci[0],
        "oc_probability_ci95_high": oc_ci[1],
    }
    for label, column in metrics.items():
        values = _numeric(results, column)
        summary[f"mean_{label}"] = float(values.mean())
        summary[f"std_{label}"] = float(values.std(ddof=1)) if n > 1 else 0.0
        summary[f"p05_{label}"] = float(values.quantile(0.05))
        summary[f"p95_{label}"] = float(values.quantile(0.95))
        summary[f"max_{label}"] = float(values.max())

    summary_frame = pd.DataFrame([summary])
    summary_frame.to_csv(tables / "monte_carlo_full_summary.csv", index=False)
    return summary_frame


def _same_sample_design(existing: pd.DataFrame, expected: pd.DataFrame) -> bool:
    if list(existing.columns) != list(expected.columns) or len(existing) != len(expected):
        return False
    for column in expected.columns:
        if column == "sample_id":
            if not existing[column].astype(str).equals(expected[column].astype(str)):
                return False
        elif not np.allclose(
            pd.to_numeric(existing[column], errors="coerce"),
            pd.to_numeric(expected[column], errors="coerce"),
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        ):
            return False
    return True


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full Monte Carlo validation for v10.17")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--samples", "--n-samples", dest="samples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=144)
    parser.add_argument("--seed", type=int, default=13013)
    parser.add_argument("--sampling", choices=["lhs", "random"], default="lhs")
    parser.add_argument("--base-pv-scale", type=float, default=0.94)
    parser.add_argument("--base-load-scale", type=float, default=1.0)
    parser.add_argument("--pv-sigma", type=float, default=0.10)
    parser.add_argument("--load-sigma", type=float, default=0.08)
    parser.add_argument("--pv-min-factor", type=float, default=0.75)
    parser.add_argument("--pv-max-factor", type=float, default=1.25)
    parser.add_argument("--load-min-factor", type=float, default=0.80)
    parser.add_argument("--load-max-factor", type=float, default=1.20)
    parser.add_argument("--include-penetration", action="store_true")
    parser.add_argument("--penetration-min", type=float, default=0.70)
    parser.add_argument("--rsor-q-min-factor", type=float, default=0.25)
    parser.add_argument("--rsor-score-percentile", type=float, default=75.0)
    parser.add_argument("--rsor-responsibility-gain", type=float, default=1.0)
    parser.add_argument("--rsor-burden-gain", type=float, default=1.0)
    parser.add_argument("--rsor-burden-exponent", type=float, default=2.0)
    parser.add_argument("--start-index", type=int, default=1, help="One-based first sample to consider")
    parser.add_argument("--stop-after", type=int, default=0, help="Run at most this many new samples; 0 means no limit")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    args.inputs = args.inputs.resolve()
    args.out = args.out.resolve()
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    if args.steps <= 0 or args.steps > 144:
        raise ValueError("--steps must be in the range 1..144")
    if args.start_index <= 0 or args.start_index > args.samples:
        raise ValueError("--start-index must be inside the sample range")
    _validate_inputs(args.inputs)
    tables = args.out / "suite_tables"
    tables.mkdir(parents=True, exist_ok=True)

    samples = make_samples(args)
    samples_path = tables / "monte_carlo_full_samples.csv"
    if samples_path.exists() and not args.force:
        existing_samples = pd.read_csv(samples_path)
        if not _same_sample_design(existing_samples, samples):
            raise RuntimeError(
                "The existing Monte Carlo sample design differs from the requested design. "
                "Use a new --out directory or --force after archiving the old results."
            )
    base = _base_config(args)
    config = asdict(base)
    for key in ("out_dir", "feeder_dir", "mapping_csv", "pv_profile_csv"):
        config.pop(key)
    design = {
        "model_version": stage1.MODEL_VERSION,
        "seed": args.seed,
        "sampling": args.sampling,
        "samples": args.samples,
        "steps": args.steps,
        "methods": ["base", "rsor"],
        "config": json.loads(json.dumps(config)),
        "pv_sigma": args.pv_sigma,
        "load_sigma": args.load_sigma,
        "pv_factor_bounds": [args.pv_min_factor, args.pv_max_factor],
        "load_factor_bounds": [args.load_min_factor, args.load_max_factor],
        "include_penetration": args.include_penetration,
        "penetration_min": args.penetration_min,
        "locked_algorithm_profile": {
            "line_ampacity": "literature cable-type table",
            "uniform_ampacity_allowed": False,
            "csor": "per-line/per-phase current phasor with water filling",
            "vsor_progressive_filling": True,
            "rsor_physical_phase": True,
            "thermal_limit_pct": 100.0,
        },
        "input_hashes": {
            "model_source": _sha256(Path(stage1.__file__)),
            "Master.dss": _sha256(args.inputs / "Master.dss"),
            "house_mapping.csv": _sha256(args.inputs / "house_mapping.csv"),
            "house_load_profiles_10min.csv": _sha256(args.inputs / "house_load_profiles_10min.csv"),
            "pv_profile": _sha256(args.inputs / PV_FILENAME),
        },
    }
    design_path = tables / "monte_carlo_reproducibility_manifest_v10_17.json"
    result_path = tables / "monte_carlo_full_results.csv"
    if not args.force and result_path.exists():
        if not design_path.exists() or json.loads(design_path.read_text(encoding="utf-8")) != design:
            raise RuntimeError("Existing Monte Carlo results have a different run configuration. Use a new --out directory.")
    samples.to_csv(samples_path, index=False)
    design_path.write_text(
        json.dumps(design, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    result_rows: List[Dict[str, object]] = []
    if result_path.exists() and not args.force:
        result_rows = pd.read_csv(result_path, dtype={"model_version": "string"}).to_dict(orient="records")
    done_ids = {str(row.get("sample_id")) for row in result_rows}

    new_runs = 0
    selected = samples.iloc[args.start_index - 1 :]
    for position, (_, sample) in enumerate(selected.iterrows(), start=args.start_index):
        sample_id = str(sample["sample_id"])
        sample_out = args.out / "samples" / sample_id
        sample_summary = sample_out / "tables" / "summary_reproduction.csv"
        base_out = args.out / "base_samples" / sample_id
        base_summary = base_out / "tables" / "summary_reproduction.csv"
        if sample_id in done_ids and sample_summary.exists() and base_summary.exists() and not args.force:
            print(f"[{position}/{len(samples)}] Skipping completed {sample_id}")
            continue
        if args.stop_after > 0 and new_runs >= args.stop_after:
            break

        cfg = replace(
            base,
            out_dir=sample_out,
            pv_scale=float(sample["pv_scale"]),
            load_scale=float(sample["load_scale"]),
            pv_penetration_fraction=float(sample["pv_penetration_fraction"]),
        )
        print(
            f"\n[{position}/{len(samples)}] Running {sample_id}: "
            f"pv={sample['pv_factor']:.3f}, load={sample['load_factor']:.3f}, "
            f"penetration={sample['pv_penetration_fraction']:.3f}"
        )
        started = time.perf_counter()
        baseline_cfg = replace(cfg, out_dir=base_out, rsor_enable=False)
        for case_cfg in (baseline_cfg, cfg):
            compatible, reason = _compatible_deterministic_case(
                case_cfg.out_dir, case_cfg, args.inputs, case_cfg.rsor_enable,
            )
            if args.force or not compatible:
                if not args.force and (case_cfg.out_dir / "tables" / "summary_reproduction.csv").exists():
                    raise RuntimeError(f"{case_cfg.out_dir}: {reason}")
                _run_model(case_cfg)
        elapsed = time.perf_counter() - started
        row = _enrich(_read_summary(sample_out), cfg, sample, elapsed)
        for key, value in _read_summary(base_out).items():
            row[f"base_{key}"] = value
        for key in ("total_generated_active_power_MWh", "total_pv_used_energy_MWh",
                    "total_curtailed_energy_MWh", "total_q_absorption_kvarh",
                    "total_source_net_export_kwh", "max_voltage_pu", "max_line_loading_pct"):
            row[f"delta_{key}"] = float(row[key]) - float(row[f"base_{key}"])
        result_rows = [item for item in result_rows if str(item.get("sample_id")) != sample_id]
        result_rows.append(row)
        summarize_results(pd.DataFrame(result_rows), args.out)
        done_ids.add(sample_id)
        new_runs += 1
        print(f"Completed {sample_id} in {elapsed / 60.0:.1f} min")

    if result_rows:
        summary = summarize_results(pd.DataFrame(result_rows), args.out)
        print(f"\nMonte Carlo results: {len(result_rows)}/{args.samples} samples under {args.out}")
        print(summary.to_string(index=False))
    else:
        print("No Monte Carlo samples have been completed yet.")


if __name__ == "__main__":
    main()
