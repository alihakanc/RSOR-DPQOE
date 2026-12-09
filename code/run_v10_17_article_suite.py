"""Run the complete v10.17 experiment suite used by the article.

This is the canonical replacement for ``run_v10_13_rss_experiment_suite.py``.
Every scientific case is built from the locked v10.17 configuration:

* literature cable-type ampacities (no uniform 220 A fallback),
* per-line/per-phase phasor CSOR,
* progressive CSOR/VSOR allocation,
* physical-phase RSOR voltage relief, and
* a strict 100 % thermal acceptance threshold.

The script is resumable.  Equivalent configurations are calculated once and
then reused in the collected tables.  A compatible completed deterministic
Base/RSOR run can also be reused after its v10.17 manifest is checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

import stage1_rsor_dpqoe_v10_17 as stage1
from run_v10_17 import DEFAULT_INPUTS, PV_FILENAME, final_config


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT.parent / "outputs_pqoe_v10_17_article_suite"
DEFAULT_DETERMINISTIC = ROOT.parent / "outputs_pqoe_v10_17"

ARTICLE_GROUPS = {
    "ablation",
    "sensitivity_qmin",
    "sensitivity_percentile",
    "sensitivity_weights",
    "sensitivity_burden_exponent",
    "sensitivity_responsibility_gain",
    "sensitivity_burden_gain",
    "scenario_robustness",
    "scenario_base",
    "pareto_sweep",
    "reference_replication",
    "monte_carlo_limited",
}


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


def _base_config(args: argparse.Namespace) -> stage1.Config:
    cfg = final_config(
        args.inputs,
        args.out / "_configuration_template",
        rsor_enable=True,
        n_steps=args.steps,
    )
    return replace(
        cfg,
        pv_scale=float(args.pv_scale),
        load_scale=float(args.load_scale),
        pv_penetration_fraction=1.0,
        rsor_enable=True,
        rsor_ablation_mode="full",
        rsor_score_normalization="percentile",
        rsor_score_percentile=75.0,
        rsor_q_min_factor=0.25,
        rsor_responsibility_exponent=1.0,
        rsor_effectiveness_exponent=1.0,
        rsor_burden_exponent=2.0,
        rsor_responsibility_gain=1.0,
        rsor_burden_gain=1.0,
        scenarios=("proposed",),
        run_k_sensitivity=False,
        equivalence_scan=False,
    )


def _variant(group: str, name: str, cfg: stage1.Config) -> Dict[str, object]:
    return {"group": group, "name": name, "cfg": cfg}


def variant_sets(base: stage1.Config, preset: str, include_limited_mc: bool) -> List[Dict[str, object]]:
    """Build the article experiment matrix.

    ``compact`` reproduces the grid used by the submitted manuscript. ``full``
    adds the broader grids that existed in the legacy experiment package.
    ``minimal`` is intended only for code-path validation with short runs.
    """

    variants: List[Dict[str, object]] = [
        _variant("ablation", "00_vsor_csor_reference", replace(base, rsor_enable=False)),
        _variant(
            "ablation",
            "01_rsor_effectiveness_E",
            replace(base, rsor_enable=True, rsor_ablation_mode="effectiveness"),
        ),
        _variant(
            "ablation",
            "02_rsor_effectiveness_responsibility_ER",
            replace(base, rsor_enable=True, rsor_ablation_mode="effectiveness_responsibility"),
        ),
        _variant(
            "ablation",
            "03_rsor_effectiveness_burden_EB",
            replace(base, rsor_enable=True, rsor_ablation_mode="effectiveness_burden"),
        ),
        _variant("ablation", "04_rsor_full_ERB", replace(base, rsor_enable=True, rsor_ablation_mode="full")),
    ]

    if preset == "minimal":
        qmins = [0.25]
        percentiles = [75.0]
        weight_cases = [("balanced", 0.55, 0.30, 0.15)]
        gammas = [2.0]
        responsibility_gains = [1.0]
        burden_gains = [1.0]
    else:
        qmins = [0.15, 0.25, 0.35]
        percentiles = [60.0, 75.0, 90.0]
        weight_cases = [
            ("balanced", 0.55, 0.30, 0.15),
            ("current_dominant", 0.75, 0.15, 0.10),
            ("inverter_dominant", 0.35, 0.50, 0.15),
        ]
        if preset == "full":
            weight_cases += [
                ("loss_dominant", 0.35, 0.20, 0.45),
                ("equal_weights", 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            ]
        gammas = [1.0, 2.0, 3.0]
        responsibility_gains = [0.0, 1.0, 2.0]
        burden_gains = [0.0, 1.0, 2.0]

    for value in qmins:
        variants.append(
            _variant(
                "sensitivity_qmin",
                f"qmin_{value:.2f}".replace(".", "p"),
                replace(base, rsor_q_min_factor=value),
            )
        )
    for value in percentiles:
        variants.append(
            _variant(
                "sensitivity_percentile",
                f"percentile_{value:.0f}",
                replace(base, rsor_score_percentile=value),
            )
        )
    for name, current_w, inverter_w, loss_w in weight_cases:
        variants.append(
            _variant(
                "sensitivity_weights",
                name,
                replace(
                    base,
                    rsor_current_weight=current_w,
                    rsor_inverter_weight=inverter_w,
                    rsor_loss_weight=loss_w,
                ),
            )
        )
    for value in gammas:
        variants.append(
            _variant(
                "sensitivity_burden_exponent",
                f"gamma_{value:.1f}".replace(".", "p"),
                replace(base, rsor_burden_exponent=value),
            )
        )
    for value in responsibility_gains:
        variants.append(
            _variant(
                "sensitivity_responsibility_gain",
                f"lambdaR_{value:.1f}".replace(".", "p"),
                replace(base, rsor_responsibility_gain=value),
            )
        )
    for value in burden_gains:
        variants.append(
            _variant(
                "sensitivity_burden_gain",
                f"lambdaB_{value:.1f}".replace(".", "p"),
                replace(base, rsor_burden_gain=value),
            )
        )

    scenario_cases = [
        ("low_pv_day", 0.70, 1.00, 1.00),
        ("base", base.pv_scale, 1.00, 1.00),
        ("high_pv_day", 1.08, 1.00, 1.00),
        ("low_load", base.pv_scale, 0.85, 1.00),
        ("high_load", base.pv_scale, 1.15, 1.00),
        ("lower_pv_penetration_70pct", base.pv_scale, 1.00, 0.70),
    ]
    if preset == "minimal":
        scenario_cases = [("base", base.pv_scale, 1.00, 1.00)]
    elif preset == "full":
        scenario_cases += [
            ("very_high_pv_day", 1.20, 1.00, 1.00),
            ("high_pv_low_load_stress", 1.08, 0.85, 1.00),
            ("lower_pv_penetration_50pct", base.pv_scale, 1.00, 0.50),
        ]
    for name, pv_scale, load_scale, penetration in scenario_cases:
        case = replace(base, pv_scale=pv_scale, load_scale=load_scale,
                       pv_penetration_fraction=penetration)
        variants.extend(
            [_variant("scenario_robustness", name, case),
             _variant("scenario_base", name, replace(case, rsor_enable=False))]
        )

    if preset == "minimal":
        pareto_qmins = [0.25]
        pareto_percentiles = [75.0]
    elif preset == "compact":
        pareto_qmins = [0.15, 0.25, 0.35]
        pareto_percentiles = [60.0, 75.0, 90.0]
    else:
        pareto_qmins = [0.10, 0.15, 0.25, 0.35, 0.45]
        pareto_percentiles = [50.0, 60.0, 75.0, 90.0, 95.0]
    for qmin in pareto_qmins:
        for percentile in pareto_percentiles:
            variants.append(
                _variant(
                    "pareto_sweep",
                    f"qmin_{qmin:.2f}_pct_{percentile:.0f}".replace(".", "p"),
                    replace(base, rsor_q_min_factor=qmin, rsor_score_percentile=percentile),
                )
            )

    variants.append(
        _variant(
            "reference_replication",
            "corrected_v10_17_unlimited_fixed_base",
            replace(
                base,
                rsor_enable=False,
                scenarios=("unlimited", "fixed", "proposed"),
            ),
        )
    )

    if include_limited_mc:
        n_samples = 2 if preset == "minimal" else (6 if preset == "compact" else 20)
        rng = np.random.default_rng(12012)
        for index in range(n_samples):
            pv_factor = float(np.clip(1.0 + rng.normal(0.0, 0.08), 0.80, 1.20))
            load_factor = float(np.clip(1.0 + rng.normal(0.0, 0.07), 0.80, 1.20))
            variants.append(
                _variant(
                    "monte_carlo_limited",
                    f"mc_{index + 1:02d}",
                    replace(
                        base,
                        pv_scale=base.pv_scale * pv_factor,
                        load_scale=base.load_scale * load_factor,
                    ),
                )
            )
    return variants


def _config_key(cfg: stage1.Config) -> str:
    payload = asdict(cfg)
    payload.pop("out_dir", None)
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _summary_path(run_dir: Path) -> Path:
    return run_dir / "tables" / "summary_reproduction.csv"


def _manifest_path(run_dir: Path) -> Path:
    return run_dir / "tables" / "reproducibility_manifest_v10_17.json"


def _compatible_deterministic_case(
    run_dir: Path,
    expected: stage1.Config,
    inputs: Path,
    rsor_enable: bool,
) -> tuple[bool, str]:
    summary = _summary_path(run_dir)
    manifest_path = _manifest_path(run_dir)
    if not summary.exists() or not manifest_path.exists():
        return False, "summary or manifest is missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"manifest cannot be read: {exc}"
    if manifest.get("model_version") != stage1.MODEL_VERSION:
        return False, "model version differs"
    cfg = manifest.get("config", {})
    if not manifest.get("ampacity_validation", {}).get("passed"):
        return False, "ampacity validation did not pass"
    expected_params = json.loads(json.dumps(asdict(expected), default=str))
    path_fields = {"feeder_dir", "out_dir", "pv_profile_csv", "mapping_csv"}
    for name, value in expected_params.items():
        if name not in path_fields and cfg.get(name) != value:
            return False, f"config mismatch for {name}"
    checks = {
        "n_steps": int(expected.n_steps),
        "rsor_enable": bool(rsor_enable),
        "pv_scale": float(expected.pv_scale),
        "load_scale": float(expected.load_scale),
        "pv_penetration_fraction": float(expected.pv_penetration_fraction),
        "line_norm_amps": None,
        "allow_uniform_line_ampacity": False,
        "strict_ampacity_validation": True,
        "csor_water_filling": True,
        "vsor_progressive_filling": True,
        "rsor_relief_physical_phase": True,
        "oe_security_loading_tol_pct": 0.0,
    }
    for key, wanted in checks.items():
        observed = cfg.get(key)
        if isinstance(wanted, float):
            try:
                if not np.isclose(float(observed), wanted, rtol=0.0, atol=1e-12):
                    return False, f"config mismatch for {key}"
            except (TypeError, ValueError):
                return False, f"config mismatch for {key}"
        elif observed != wanted:
            return False, f"config mismatch for {key}"
    hashes = manifest.get("inputs", {})
    current = {
        "model_source": Path(stage1.__file__),
        "master_dss": inputs / "Master.dss",
        "mapping_csv": inputs / "house_mapping.csv",
        "house_load_profiles_csv": inputs / "house_load_profiles_10min.csv",
        "pv_profile_csv": inputs / PV_FILENAME,
    }
    for key, path in current.items():
        recorded = (hashes.get(key) or {}).get("sha256")
        if not recorded or recorded != _sha256(path):
            return False, f"input hash mismatch for {key}"
    return True, "compatible v10.17 manifest"


def _run_model(cfg: stage1.Config) -> None:
    start_dir = Path.cwd()
    try:
        stage1.run_all(cfg)
    finally:
        os.chdir(start_dir)


def _selected_groups(raw: str) -> set[str]:
    if raw.strip().lower() == "all":
        return set(ARTICLE_GROUPS)
    selected = {item.strip() for item in raw.split(",") if item.strip()}
    unknown = selected - ARTICLE_GROUPS
    if unknown:
        raise ValueError("Unknown experiment group(s): " + ", ".join(sorted(unknown)))
    scenarios = {"scenario_robustness", "scenario_base"}
    if selected & scenarios:
        selected.update(scenarios)
    return selected


def _config_columns(cfg: stage1.Config) -> Dict[str, object]:
    names = [
        "rsor_enable",
        "rsor_ablation_mode",
        "rsor_q_min_factor",
        "rsor_score_percentile",
        "rsor_current_weight",
        "rsor_inverter_weight",
        "rsor_loss_weight",
        "rsor_responsibility_exponent",
        "rsor_effectiveness_exponent",
        "rsor_burden_exponent",
        "rsor_responsibility_gain",
        "rsor_burden_gain",
        "pv_scale",
        "pv_penetration_fraction",
        "load_scale",
        "n_steps",
    ]
    return {name: getattr(cfg, name) for name in names}


def collect_suite(out_dir: Path, variants: Iterable[Dict[str, object]]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for item in variants:
        source_dir = Path(item["source_dir"])
        path = _summary_path(source_dir)
        if not path.exists():
            continue
        summary = pd.read_csv(path)
        if item["group"] != "reference_replication":
            summary = summary[summary["scenario"] == "proposed"]
        for _, series in summary.iterrows():
            row = series.to_dict()
            row.update(
                {
                    "experiment_group": item["group"],
                    "experiment_name": item["name"],
                    "result_source_dir": str(source_dir),
                    "configuration_key": item["configuration_key"],
                    "reused_result": bool(item.get("reused_result", False)),
                }
            )
            row.update(_config_columns(item["cfg"]))
            rows.append(row)
    if not rows:
        raise RuntimeError("No completed suite results were found to collect.")

    tables = out_dir / "suite_tables"
    tables.mkdir(parents=True, exist_ok=True)
    all_results = pd.DataFrame(rows)
    all_results.to_csv(tables / "article_suite_all_results.csv", index=False)
    for group, frame in all_results.groupby("experiment_group", sort=True):
        frame.to_csv(tables / f"{group}_results.csv", index=False)
    rsor_cases = all_results[all_results["experiment_group"] == "scenario_robustness"]
    base_cases = all_results[all_results["experiment_group"] == "scenario_base"]
    if not rsor_cases.empty and not base_cases.empty:
        paired = rsor_cases.merge(base_cases, on="experiment_name", suffixes=("_rsor", "_base"), validate="one_to_one")
        if len(paired) != len(rsor_cases) or len(paired) != len(base_cases):
            raise RuntimeError("Each scenario requires matching Base and RSOR cases.")
        paired.to_csv(tables / "scenario_paired_results.csv", index=False)

    pareto = all_results[all_results["experiment_group"] == "pareto_sweep"].copy()
    if not pareto.empty:
        pareto.to_csv(tables / "pareto_candidates.csv", index=False)
    limited = all_results[all_results["experiment_group"] == "monte_carlo_limited"].copy()
    if not limited.empty:
        summary = {
            "n_samples": len(limited),
            "ov_violation_probability": float((pd.to_numeric(limited["customers_with_OV"]) > 0).mean()),
            "oc_violation_probability": float((pd.to_numeric(limited["lines_with_OC"]) > 0).mean()),
            "mean_generated_active_power_MWh": float(limited["total_generated_active_power_MWh"].mean()),
            "mean_total_q_absorption_kvarh": float(limited["total_q_absorption_kvarh"].mean()),
            "p95_max_line_loading_pct": float(limited["max_line_loading_pct"].quantile(0.95)),
            "max_observed_voltage_pu": float(limited["max_voltage_pu"].max()),
            "max_observed_line_loading_pct": float(limited["max_line_loading_pct"].max()),
        }
        pd.DataFrame([summary]).to_csv(tables / "monte_carlo_limited_summary.csv", index=False)
    return all_results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete v10.17 article experiment suite")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--deterministic-root", type=Path, default=DEFAULT_DETERMINISTIC)
    parser.add_argument("--steps", type=int, default=144, help="144 for final article results")
    parser.add_argument("--pv-scale", type=float, default=0.94)
    parser.add_argument("--load-scale", type=float, default=1.0)
    parser.add_argument("--preset", choices=["minimal", "compact", "full"], default="full")
    parser.add_argument(
        "--groups",
        default="all",
        help="Comma-separated group names or 'all'.",
    )
    parser.add_argument(
        "--include-limited-mc",
        action="store_true",
        help="Also run the legacy limited MC diagnostic. The separate 100-sample runner is authoritative.",
    )
    parser.add_argument("--no-reuse-deterministic", action="store_true")
    parser.add_argument("--no-reuse-equivalent", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run unique suite cases even if outputs exist")
    parser.add_argument("--dry-run", action="store_true", help="Write the plan without starting OpenDSS runs")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    args.inputs = args.inputs.resolve()
    args.out = args.out.resolve()
    args.deterministic_root = args.deterministic_root.resolve()
    if args.steps <= 0 or args.steps > 144:
        raise ValueError("--steps must be in the range 1..144")
    _validate_inputs(args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    selected = _selected_groups(args.groups)
    base = _base_config(args)
    variants = [
        item
        for item in variant_sets(base, args.preset, args.include_limited_mc)
        if str(item["group"]) in selected
    ]

    cache: Dict[str, Path] = {}
    manifest_rows: List[Dict[str, object]] = []

    if not args.no_reuse_deterministic:
        for name, folder, enabled in [
            ("00_vsor_csor_reference", args.deterministic_root / "base", False),
            ("04_rsor_full_ERB", args.deterministic_root / "rsor", True),
        ]:
            expected = replace(base, rsor_enable=enabled, rsor_ablation_mode="full")
            compatible, reason = _compatible_deterministic_case(folder, expected, args.inputs, enabled)
            if compatible:
                cache[_config_key(expected)] = folder
                print(f"Reusing deterministic {name}: {folder} ({reason})")
            else:
                print(f"Cannot reuse deterministic {name}: {reason}")

    unique_to_run = 0
    for item in variants:
        cfg = item["cfg"]
        assert isinstance(cfg, stage1.Config)
        key = _config_key(cfg)
        run_dir = args.out / str(item["group"]) / str(item["name"])
        source_dir: Path
        reused = False
        if not args.no_reuse_equivalent and key in cache:
            source_dir = cache[key]
            reused = True
        elif _summary_path(run_dir).exists() and not args.force:
            compatible, reason = _compatible_deterministic_case(
                run_dir, cfg, args.inputs, cfg.rsor_enable
            )
            if not compatible:
                raise RuntimeError(f"Existing case {run_dir} cannot be reused: {reason}")
            source_dir = run_dir
            cache[key] = run_dir
            reused = True
        else:
            source_dir = run_dir
            cache[key] = run_dir
            unique_to_run += 1
        item["configuration_key"] = key
        item["run_dir"] = run_dir
        item["source_dir"] = source_dir
        item["reused_result"] = reused
        manifest_rows.append(
            {
                "experiment_group": item["group"],
                "experiment_name": item["name"],
                "configuration_key": key,
                "planned_run_dir": str(run_dir),
                "result_source_dir": str(source_dir),
                "reused_result": reused,
                **_config_columns(cfg),
            }
        )

    pd.DataFrame(manifest_rows).to_csv(args.out / "suite_manifest.csv", index=False)
    suite_manifest = {
        "model_version": stage1.MODEL_VERSION,
        "created_utc_epoch_s": time.time(),
        "inputs_root": str(args.inputs),
        "input_hashes": {
            "Master.dss": _sha256(args.inputs / "Master.dss"),
            "house_mapping.csv": _sha256(args.inputs / "house_mapping.csv"),
            "house_load_profiles_10min.csv": _sha256(args.inputs / "house_load_profiles_10min.csv"),
            "pv_profile": _sha256(args.inputs / PV_FILENAME),
        },
        "preset": args.preset,
        "steps": args.steps,
        "selected_groups": sorted(selected),
        "case_references": manifest_rows,
    }
    (args.out / "suite_manifest_v10_17.json").write_text(
        json.dumps(suite_manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(
        f"Article suite plan: {len(variants)} logical cases, "
        f"{unique_to_run} unique OpenDSS runs, {len(variants) - unique_to_run} reusable cases."
    )
    if args.dry_run:
        print(f"Dry-run manifest written under: {args.out}")
        return

    completed_keys: set[str] = set()
    for index, item in enumerate(variants, start=1):
        key = str(item["configuration_key"])
        source_dir = Path(item["source_dir"])
        if item["reused_result"] or key in completed_keys:
            print(f"[{index}/{len(variants)}] Reusing {item['group']}/{item['name']} from {source_dir}")
            continue
        cfg = replace(item["cfg"], out_dir=source_dir)
        print(f"\n[{index}/{len(variants)}] Running {item['group']}/{item['name']}")
        _run_model(cfg)
        completed_keys.add(key)
        if not _summary_path(source_dir).exists():
            raise RuntimeError(f"Run completed without its summary: {source_dir}")

    all_results = collect_suite(args.out, variants)
    print(f"\nCollected {len(all_results)} article-suite result rows under: {args.out}")


if __name__ == "__main__":
    main()
