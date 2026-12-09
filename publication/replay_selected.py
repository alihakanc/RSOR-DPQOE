"""Re-solve the archived 1,104 selected joint dispatches without the multi-GB time histories."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reviewer_v10_17"))
from run_reviewer_experiments import core, final_config
from stress_independent_dispatch import snapshot_metrics

KEYS = ["sample_id", "method", "step"]


def prepare(source, selection, destination):
    """Compact the fixed-dispatch records. The original daily runs remain the source of selection."""
    rows = []
    scales = (
        pd.read_csv(source / "suite_tables/monte_carlo_full_results.csv")
        .set_index("sample_id")
        .load_scale
    )
    for (sid, method), g in selection.groupby(KEYS[:2], sort=False):
        data = (
            source / ("base_samples" if method == "base" else "samples") / sid / "data"
        )
        pv = pd.read_csv(
            data / "prosumer_timeseries_proposed.csv",
            usecols=["timestep", "house", "p_gen_kw", "q_gen_kvar"],
        )
        load = pd.read_csv(data / "profiles_used.csv").load_multiplier
        pv = pv[pv.timestep.isin(g.step)].rename(columns={"timestep": "step"}).copy()
        pv["load_multiplier"] = pv.step.map(load)
        pv["load_scale"] = scales[sid]
        pv["sample_id"] = sid
        pv["method"] = method
        rows.append(pv)
    pd.concat(rows, ignore_index=True).to_csv(destination, index=False)


def replay(path, out):
    frame = pd.read_csv(path, float_precision="round_trip")
    keys = frame.groupby(KEYS, sort=False)
    if (
        len(keys) != 1104
        or not (keys.size() == 50).all()
        or frame.duplicated(KEYS + ["house"]).any()
    ):
        raise ValueError("Expected exactly 1,104 complete 50-site dispatch records.")
    with tempfile.TemporaryDirectory() as tmp:
        inputs = ROOT / "inputs"
        cfg = final_config(inputs, Path(tmp), rsor_enable=True, n_steps=144)
        model = core.DSSModel(inputs / "Master.dss", cfg)
        model.create_or_reset_pv_generators()
        core.dss.Text.Command("set tolerance=1e-11 maxiterations=200")
        records = []
        for (sid, method, step), g in keys:
            model.cfg = replace(cfg, load_scale=float(g.load_scale.iloc[0]))
            profile = np.zeros(144)
            profile[step] = g.load_multiplier.iloc[0]
            model.set_time_loads(step, profile)
            for r in g.itertuples():
                model.set_generator(r.house, r.p_gen_kw, r.q_gen_kvar)
            records.append(
                dict(sample_id=sid, method=method, step=step, **snapshot_metrics(model))
            )
    result = pd.DataFrame(records)
    result.to_csv(out, index=False)
    if not result.converged.all():
        raise RuntimeError("At least one replay did not converge.")
    print(
        f"{len(result)} converged. OV steps: {result.ov_exact.sum()}. Thermal overloads: {result.over_thermal.sum()}."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dispatch", type=Path, default=ROOT / "publication/critical_dispatch.csv.gz"
    )
    p.add_argument("--output", type=Path, default=Path("critical_replayed.csv"))
    p.add_argument(
        "--prepare-from",
        type=Path,
        help="Optional rebuild from the full Monte Carlo output directory",
    )
    p.add_argument(
        "--selection",
        type=Path,
        help="mc_critical_fixed_dispatch_replay.csv from the full audit",
    )
    a = p.parse_args()
    if a.prepare_from:
        if not a.selection:
            p.error("--prepare-from requires --selection")
        prepare(a.prepare_from, pd.read_csv(a.selection), a.dispatch)
    else:
        replay(a.dispatch, a.output.resolve())
