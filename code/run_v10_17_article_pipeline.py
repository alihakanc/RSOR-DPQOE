"""One-command v10.17 Scientific Reports reproduction pipeline.

Running this file without arguments performs the complete resumable workflow:

1. validate the locked v10.17 contract;
2. reuse or run the deterministic Base/RSOR comparison;
3. run all article experiments (ablation, Pareto, sensitivity, scenarios,
   and corrected reference cases);
4. run the 100-sample Monte Carlo validation; and
5. build all article figures, tables, LaTeX fragments, and claim manifests.

Use ``--smoke`` for a separate short validation run.  Smoke outputs never
overwrite or contaminate final article directories.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import run_v10_17 as deterministic_runner
import run_v10_17_article_suite as article_suite
import run_v10_17_full_monte_carlo as full_monte_carlo
import build_v10_17_article_assets as article_assets
import validate_v10_17 as contract_validator


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT.parent if ROOT.name == "code" and (ROOT.parent / "inputs").is_dir() else ROOT


def _write_status(path: Path, status: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    status["updated_epoch_s"] = time.time()
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def _ensure_deterministic(inputs: Path, out_dir: Path, steps: int, force: bool) -> None:
    summaries = []
    for name, enabled in (("base", False), ("rsor", True)):
        case = out_dir / name
        cfg = deterministic_runner.final_config(inputs, case, rsor_enable=enabled, n_steps=steps)
        summary = case / "tables" / "summary_reproduction.csv"
        compatible, reason = article_suite._compatible_deterministic_case(case, cfg, inputs, enabled)
        if force or not summary.exists():
            deterministic_runner.run_case(name, cfg)
        elif not compatible:
            raise RuntimeError(f"Existing deterministic {name} cannot be reused: {reason}")
        else:
            print(f"Reusing deterministic {name} result: {summary}")
        summaries.append(summary)
    deterministic_runner.write_comparison(
        *summaries,
        out_dir / "v10_17_base_vs_rsor.csv",
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete v10.17 article reproduction pipeline")
    parser.add_argument("--phase", choices=["all", "deterministic", "suite", "mc", "assets"], default="all")
    parser.add_argument("--inputs", type=Path, default=deterministic_runner.DEFAULT_INPUTS)
    parser.add_argument("--preset", choices=["compact", "full"], default="compact")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=144)
    parser.add_argument("--smoke", action="store_true", help="Use isolated 3-step/2-sample validation outputs")
    parser.add_argument("--force-deterministic", action="store_true")
    parser.add_argument("--include-limited-mc", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    output_root = args.output_root.resolve()
    if args.smoke:
        output_root /= "smoke_validation_v10_17"
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".article_pipeline.lock").open("ab+") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"An article pipeline is already using {output_root}") from exc
        run_pipeline(args, output_root)


def run_pipeline(args: argparse.Namespace, output_root: Path) -> None:
    inputs = args.inputs.resolve()
    if args.smoke:
        steps = 3
        samples = 2
        preset = "compact"
        root = output_root
        deterministic_out = root / "deterministic"
        suite_out = root / "article_suite"
        mc_out = root / "full_monte_carlo"
        assets_out = root / "article_assets"
    else:
        if args.steps != 144:
            raise ValueError("Final article mode requires --steps 144. Use --smoke for short validation.")
        if args.samples != 100:
            raise ValueError("Final article mode requires --samples 100. Use --smoke for short validation.")
        steps = args.steps
        samples = args.samples
        preset = args.preset
        deterministic_out = output_root / "outputs_pqoe_v10_17"
        suite_out = output_root / "outputs_pqoe_v10_17_article_suite"
        mc_out = output_root / "outputs_pqoe_v10_17_full_monte_carlo"
        assets_out = output_root / "outputs_pqoe_v10_17_article_assets"

    status_path = assets_out.parent / "v10_17_article_pipeline_status.json"
    status = {
        "model_version": "10.17",
        "mode": "smoke" if args.smoke else "final",
        "requested_phase": args.phase,
        "steps": steps,
        "samples": samples,
        "preset": preset,
        "phases": {},
    }
    _write_status(status_path, status)

    print("\n=== Contract validation ===")
    contract_validator.run_contract_checks(with_opendss=True, inputs=inputs)
    status["phases"]["contract"] = "complete"
    _write_status(status_path, status)

    if args.phase in {"all", "deterministic"}:
        print("\n=== Deterministic Base/RSOR ===")
        _ensure_deterministic(inputs, deterministic_out, steps, args.force_deterministic)
        status["phases"]["deterministic"] = "complete"
        _write_status(status_path, status)

    if args.phase in {"all", "suite"}:
        print("\n=== Article experiment suite ===")
        suite_args = [
            "--inputs",
            str(inputs),
            "--out",
            str(suite_out),
            "--deterministic-root",
            str(deterministic_out),
            "--steps",
            str(steps),
            "--preset",
            "minimal" if args.smoke else preset,
        ]
        if args.include_limited_mc:
            suite_args.append("--include-limited-mc")
        article_suite.main(suite_args)
        status["phases"]["suite"] = "complete"
        _write_status(status_path, status)

    if args.phase in {"all", "mc"}:
        print("\n=== Full Monte Carlo ===")
        full_monte_carlo.main(
            [
                "--inputs",
                str(inputs),
                "--out",
                str(mc_out),
                "--steps",
                str(steps),
                "--samples",
                str(samples),
            ]
        )
        status["phases"]["monte_carlo"] = "complete"
        _write_status(status_path, status)

    if args.phase in {"all", "assets"}:
        print("\n=== Article figures and tables ===")
        asset_args = [
            "--deterministic",
            str(deterministic_out),
            "--suite",
            str(suite_out),
            "--monte-carlo",
            str(mc_out),
            "--out",
            str(assets_out),
            "--expected-mc-samples",
            str(samples),
        ]
        if args.smoke:
            asset_args.append("--allow-incomplete")
        article_assets.main(asset_args)
        status["phases"]["assets"] = "complete"
        _write_status(status_path, status)

    status["pipeline_status"] = "complete"
    _write_status(status_path, status)
    print(f"\nPipeline status: {status_path}")


if __name__ == "__main__":
    main()
