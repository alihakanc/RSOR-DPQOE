"""Audit paired Monte Carlo security across all LV nodes and replay near-limit dispatch."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_reviewer_experiments import INPUTS, OUT, ROOT, core, final_config
from reviewer_figures import save
from stress_independent_dispatch import snapshot_metrics

MC = ROOT / "outputs_pqoe_v10_17_full_monte_carlo"
V_LIMIT = 1.05
REPORT_V = 1.050001
NEAR_V = 1.049995
NEAR_I = 99.90
METRICS = {
    "pv_used_mwh": "total_pv_used_energy_MWh",
    "pv_curtailment_mwh": "total_curtailed_energy_MWh",
    "pv_bess_ac_mwh": "total_generated_active_power_MWh",
    "q_absorption_kvarh": "total_q_absorption_kvarh",
    "active_losses_kwh": "total_active_losses_kwh",
    "net_export_kwh": "total_source_net_export_kwh",
}


def read_case(data, steps):
    feeder = pd.read_csv(data / "feeder_energy_voltage_proposed.csv")
    hv = pd.read_csv(data / "voltages_proposed.csv", index_col=0)
    line = pd.read_csv(data / "line_loading_proposed.csv", index_col=0).max(axis=1).to_numpy()
    if len(feeder) != steps or len(hv) != steps or len(line) != steps:
        raise ValueError(f"Incomplete Monte Carlo time series: {data}")
    vmax = feeder.lv_max_voltage_pu.to_numpy()
    return feeder, hv, line, vmax


def stats(vmax, lv_min, hv, line):
    def exceed(x, threshold):
        return int((x > threshold).sum())
    n = exceed(vmax, V_LIMIT)
    return {
        "max_lv_voltage_pu": float(vmax.max()), "min_lv_voltage_pu": float(lv_min.min()),
        "max_household_voltage_pu": float(hv.max().max()),
        "lv_ov_steps_exact": n, "lv_ov_minutes_exact": 10 * n,
        "lv_ov_steps_reporting": exceed(vmax, REPORT_V),
        "house_ov_steps_exact": exceed(hv.max(axis=1), V_LIMIT),
        "house_ov_steps_reporting": exceed(hv.max(axis=1), REPORT_V),
        "affected_households_reporting": int((hv.max() > REPORT_V).sum()),
        "peak_voltage_excess_pu": max(0.0, float(vmax.max() - V_LIMIT)),
        "peak_loading_pct": float(line.max()), "thermal_overload_steps": exceed(line, 100),
        "near_voltage_steps": int(((vmax >= NEAR_V) & (vmax <= V_LIMIT)).sum()),
        "near_thermal_steps": int(((line >= NEAR_I) & (line <= 100)).sum()),
    }


def replay(model, data, vmax, line, load_scale):
    from dataclasses import replace
    model.cfg = replace(model.cfg, load_scale=float(load_scale))
    profile = pd.read_csv(data / "profiles_used.csv")
    pv = pd.read_csv(data / "prosumer_timeseries_proposed.csv",
                     usecols=["timestep", "house", "p_gen_kw", "q_gen_kvar"])
    if len(profile) != len(vmax) or len(pv) != len(vmax) * 50 or pv.duplicated(["timestep", "house"]).any():
        raise ValueError(f"Incomplete saved dispatch in {data}")
    critical = set(np.flatnonzero((vmax >= NEAR_V) | (line >= NEAR_I))) | {int(vmax.argmax()), int(line.argmax())}
    for step in sorted(critical):
        model.set_time_loads(step, profile.load_multiplier.to_numpy())
        for rec in pv[pv.timestep == step].itertuples(index=False):
            model.set_generator(rec.house, rec.p_gen_kw, rec.q_gen_kvar)
        solved = snapshot_metrics(model)
        yield {"step": step, "raw_max_lv_voltage_pu": vmax[step], "raw_peak_loading_pct": line[step],
               "raw_ov_exact": vmax[step] > V_LIMIT, "raw_ov_reporting": vmax[step] > REPORT_V,
               "raw_thermal_ov": line[step] > 100, **solved}


def wilson(count, total):
    if total <= 0:
        return np.nan, np.nan
    z = 1.95996398454
    p = count / total
    center = (p + z*z / (2*total)) / (1 + z*z / total)
    half = z * np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1 + z*z / total)
    return max(0, center-half), min(1, center+half)


def plot(out, security, paired, replayed):
    style = {"base": "#30628e", "rsor": "#23846b"}
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for name, rows in security.groupby("method"):
        ax.scatter((rows.max_lv_voltage_pu - V_LIMIT) * 1e6, rows.peak_loading_pct,
                   s=25, alpha=0.67, color=style[name], label=name.upper())
    for name, rows in replayed[replayed.converged].groupby("method"):
        detail.scatter((rows.raw_max_lv_voltage_pu - V_LIMIT) * 1e6,
                       (rows.max_lv_voltage_pu - V_LIMIT) * 1e6,
                       color=style[name], s=13, alpha=0.50, label=name.upper())
    for a in (ax, detail):
        a.axvline(0, c="#5b2a30", ls="--", lw=1)
        a.grid(alpha=0.18)
        a.legend()
    ax.axhline(100, c="#5b2a30", ls=":", lw=1)
    detail.axhline(0, c="#5b2a30", ls="--", lw=1)
    ax.set(xlabel="Archived LV peak minus 1.05 p.u. (µp.u.)", ylabel="Peak line loading (%)",
           title="(a) Daily security")
    detail.set(xlabel="Archived voltage minus 1.05 p.u. (µp.u.)",
               ylabel="Tight replay minus 1.05 p.u. (µp.u.)", title="(b) Selected P–Q replays")
    ax.set_xscale("symlog", linthresh=1)
    detail.set_xscale("symlog", linthresh=1)
    detail.set_yscale("symlog", linthresh=1)
    save(fig, out, "mc_all_lv_security_and_replay_v17")
    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    ax.scatter(-paired.delta_q_absorption_kvarh, 1000*paired.delta_pv_used_mwh, color="#235a85", alpha=0.72, s=28)
    ax.axhline(0, c="#555555", lw=1)
    ax.axvline(0, c="#555555", lw=1)
    ax.set(xlabel="Base minus RSOR reactive absorption (kvarh)", ylabel="RSOR minus Base used PV (kWh)")
    ax.grid(alpha=0.16)
    save(fig, out, "mc_paired_pv_q_changes_v17")


def run(mc, out, expected, steps):
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(mc / "suite_tables" / "monte_carlo_full_results.csv", dtype={"model_version": str})
    if (len(rows) != expected or rows.sample_id.nunique() != expected
            or not (rows["model_version"] == "10.17").all() or not (rows["n_steps"] == steps).all()):
        raise ValueError("Monte Carlo is incomplete or uses a different version/step count.")
    cfg = final_config(INPUTS, out, rsor_enable=True, n_steps=steps)
    model = core.DSSModel(INPUTS / "Master.dss", cfg)
    model.create_or_reset_pv_generators()
    core.dss.Text.Command("set tolerance=1e-11 maxiterations=200")
    security, tight, pairs = [], [], []
    for _, sample in rows.sort_values("sample_id").iterrows():
        sid = sample.sample_id
        pair = {"sample_id": sid, "pv_factor": sample.pv_factor, "load_factor": sample.load_factor}
        for method, folder in (("base", "base_samples"), ("rsor", "samples")):
            prefix = "base_" if method == "base" else ""
            data = mc / folder / sid / "data"
            feeder, hv, line, vmax = read_case(data, steps)
            audit = stats(vmax, feeder.lv_min_voltage_pu.to_numpy(), hv, line)
            security.append({"sample_id": sid, "method": method, **audit})
            for name, column in METRICS.items():
                pair[f"{method}_{name}"] = float(sample[prefix + column])
            for name in ("max_lv_voltage_pu", "min_lv_voltage_pu", "peak_loading_pct"):
                pair[f"{method}_{name}"] = audit[name]
            tight.extend(dict(sample_id=sid, method=method, **row) for row in replay(model, data, vmax, line, sample.load_scale))
        pairs.append(pair)
        print(f"Reviewed archived and critical replay points: {sid}", flush=True)
    security, tight, pairs = (pd.DataFrame(table) for table in (security, tight, pairs))
    fields = list(METRICS) + ["max_lv_voltage_pu", "min_lv_voltage_pu", "peak_loading_pct"]
    for name in fields:
        pairs[f"delta_{name}"] = pairs[f"rsor_{name}"] - pairs[f"base_{name}"]
    pairs["used_pv_gain_and_q_reduction"] = (pairs.delta_pv_used_mwh > 1e-9) & (pairs.delta_q_absorption_kvarh < -1e-6)
    values = []
    for method, group in security.groupby("method"):
        for key in ("lv_ov_steps_exact", "lv_ov_steps_reporting", "house_ov_steps_reporting", "thermal_overload_steps"):
            count = int((group[key] > 0).sum())
            low, high = wilson(count, len(group))
            values.append({"method": method, "metric": key, "total_samples": len(group),
                           "samples_with_violation": count, "total_violating_steps": int(group[key].sum()),
                           "wilson95_low": low, "wilson95_high": high})
    security.to_csv(out / "mc_security_all_lv_by_sample.csv", index=False)
    tight.to_csv(out / "mc_critical_fixed_dispatch_replay.csv", index=False)
    pairs.to_csv(out / "mc_paired_metrics_and_deltas.csv", index=False)
    pd.DataFrame(values).to_csv(out / "mc_violation_frequencies.csv", index=False)
    (out / "mc_reviewer_audit.json").write_text(json.dumps({
        "steps_per_sample": steps, "paired_samples": expected, "tight_replay_points": len(tight),
        "failed_replays": int((~tight.converged).sum()), "tight_solver_tolerance": 1e-11,
        "raw_voltage_limit_pu": V_LIMIT, "voltage_reporting_limit_pu": REPORT_V,
        "replay_voltage_screen_pu": NEAR_V, "replay_loading_screen_pct": NEAR_I,
        "additional_selection": "daily voltage and current peaks for both methods",
        "paired_samples_with_used_pv_gain_and_q_reduction": int(pairs.used_pv_gain_and_q_reduction.sum()),
    }, indent=2), encoding="utf-8")
    plot(out, security, pairs, tight)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mc", type=Path, default=MC)
    p.add_argument("--out", type=Path, default=OUT / "mc_audit")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--steps", type=int, default=144)
    a = p.parse_args()
    run(a.mc.resolve(), a.out.resolve(), a.samples, a.steps)
