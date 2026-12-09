"""Stress fixed published active limits with feasible simultaneous inverter choices."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from run_reviewer_experiments import INPUTS, NOMINAL, OUT, core, final_config

SEED = 17417


def snapshot_metrics(model):
    dss = core.dss
    dss.Solution.Solve()
    if not dss.Solution.Converged():
        return {"converged": False}
    volts = model.lv_node_voltages()
    nodes = np.asarray(dss.Circuit.AllNodeNames())[model._lv_node_mask]
    lines = core._line_phase_index(model)
    amps = np.abs(core._line_phase_currents(model)) / lines["norm"] * 100
    peak = int(amps.argmax())
    vmax = float(volts.max())
    loading = float(amps[peak])
    return {"converged": True, "min_lv_voltage_pu": float(volts.min()), "max_lv_voltage_pu": vmax,
            "critical_node_phase": str(nodes[volts.argmax()]), "peak_loading_pct": loading,
            "critical_line": str(lines["name"][peak]), "critical_line_phase": str(lines["phase"][peak]),
            "ov_exact": vmax > 1.05, "ov_reporting": vmax > 1.050001, "over_thermal": loading > 100,
            "voltage_excess_pu": max(vmax - 1.05, 0), "thermal_excess_points": max(loading - 100, 0)}


def nominal_data(where):
    d = where / "data"
    pv = pd.read_csv(d / "prosumer_timeseries_proposed.csv")
    feeder = pd.read_csv(d / "feeder_energy_voltage_proposed.csv")
    loading = pd.read_csv(d / "line_loading_proposed.csv", index_col=0).max(axis=1)
    oe = pd.read_csv(d / "oe_records_proposed.csv")
    profile = pd.read_csv(d / "profiles_used.csv")
    if len(pv) != len(feeder) * 50 or len(loading) != len(feeder) or len(profile) != len(feeder):
        raise ValueError(f"Invalid nominal snapshot inventory: {where}")
    return pv, feeder, loading, oe, profile


def select_steps(data):
    chosen = {}

    def choose(ranks, label):
        for step in ranks:
            if int(step) not in chosen:
                chosen[int(step)] = label
                return

    for label, (pv, feeder, loading, oe, _) in data.items():
        choose(feeder.sort_values("lv_max_voltage_pu", ascending=False).timestep, f"{label}: peak LV voltage")
        choose(np.argsort(-loading.to_numpy()), f"{label}: peak line loading")
        choose(pv.groupby("timestep").p_out_terminal_kw.sum().sort_values(ascending=False).index, f"{label}: high export")
    rsor = data["rsor"][0].groupby("timestep")
    choose(rsor.pv_available_kw.sum().sort_values(ascending=False).index, "high PV")
    choose(rsor.p_bess_charge_kw.sum().sort_values(ascending=False).index, "high BESS charging")
    choose(rsor.p_bess_discharge_kw.sum().sort_values(ascending=False).index, "high BESS discharge")
    oe = data["rsor"][3]
    binding = oe[(oe["status_code"] == 1) & oe["p_vsor"].notna() & oe["p_csor"].notna()]
    for case, mask in (("VSOR", binding.p_vsor <= binding.p_csor), ("CSOR", binding.p_csor < binding.p_vsor)):
        choose(binding[mask].groupby("timestep").size().sort_values(ascending=False).index, f"{case} candidate limit")
    eligible = rsor.pv_available_kw.sum()
    choose((eligible - eligible.max() / 3).abs().sort_values().index, "moderate PV")
    return chosen


def fraction_patterns(phases, step, draws, seed):
    zeros, ones = np.zeros(len(phases)), np.ones(len(phases))
    yield "T1_high_p_zero_q", 0, ones, zeros
    yield "T2_high_p_high_q", 0, ones, ones
    for j, phase in enumerate("ABC"):
        yield "T4_phase_high_p", j, np.where(phases == phase, 1.0, 0.25), zeros
    yield "T5_mixed", 0, np.where(phases == "A", 1.0, 0.6), np.where(phases == "B", 1.0, 0.2)
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    for i, pair in enumerate(rng.random((draws, 2, len(phases)))):
        yield "T3_random", i, *pair


def physical_controls(t, oe, p_frac, q_frac, pf_min):
    """Test a coupled subset of the archived limits with the BESS schedule fixed."""
    p_ref, q_ref = t.p_gen_kw.to_numpy(), t.q_gen_kvar.to_numpy()
    p_load = t.load_p_kw.to_numpy()
    available = t.pv_available_kw.to_numpy()
    p_charge, p_discharge = t.p_bess_charge_kw.to_numpy(), t.p_bess_discharge_kw.to_numpy()
    s = t.pv_size_kw.to_numpy() * np.where(t.rpc.to_numpy() == 1, 1.10, 1.0)
    net_limit = t.p_oe_kw.fillna(0).to_numpy()
    q_raw = oe.reindex(t.index).q_abs_raw.fillna(0).to_numpy()
    scale = t.q_scale.fillna(1).to_numpy()
    upper = np.minimum.reduce([s, available - p_charge + p_discharge, p_load + net_limit])
    lower = np.maximum(p_load, p_discharge)
    active = (net_limit > 1e-9) & (upper >= lower)
    p = np.where(active, lower + p_frac * (upper - lower), p_ref)
    desired = t.p_net_intended_kw.to_numpy()
    ratio = np.clip(np.divide(p - p_load, np.maximum(desired, 1e-12)), 0, 1)
    abs_cap = np.minimum.reduce([q_raw * scale * ratio,
                                 np.sqrt(np.maximum(0, s**2 - p**2)),
                                 p * np.tan(np.arccos(pf_min))])
    q = np.where(active, -q_frac * abs_cap, q_ref)
    pv_used = p + p_charge - p_discharge
    if (np.any(np.hypot(p, q) - s > 1e-5) or np.any(pv_used - available > 1e-5)
            or np.any(pv_used < -1e-5) or np.any(p - p_load - net_limit > 1e-5)):
        raise ValueError("Generated stress choice violates a local active, energy or inverter limit.")
    return p, q, active, pv_used


def run(out, root, draws, max_steps):
    out.mkdir(parents=True, exist_ok=True)
    data = {case: nominal_data(root / case) for case in ("base", "rsor")}
    selected = dict(list(select_steps(data).items())[:max_steps])
    pd.DataFrame(selected.items(), columns=["step", "selection_reason"]).to_csv(out / "selected_steps.csv", index=False)
    results = []
    fields = ["method", "step", "behavior", "draw", "house", "p_kw", "q_kvar", "active",
              "p_load_kw", "q_load_kvar", "published_p_oe_kw", "p_pv_used_kw", "p_bess_charge_kw",
              "p_bess_discharge_kw", "soc_start_pu"]
    for case, (pv, feeder, loading, oe, profile) in data.items():
        cfg = final_config(INPUTS, out, rsor_enable=case == "rsor", n_steps=len(feeder))
        model = core.DSSModel(INPUTS / "Master.dss", cfg)
        model.create_or_reset_pv_generators()
        with gzip.open(out / f"stress_choices_{case}.csv.gz", "wt", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for step in selected:
                model.set_time_loads(step, profile.load_multiplier.to_numpy())
                t = pv[pv.timestep == step].sort_values("house").set_index("house")
                step_oe = oe[oe.timestep == step].set_index("house")
                phases = t.phase.to_numpy()
                before = (pv[pv.timestep == step - 1].set_index("house").soc_pu.reindex(t.index).to_numpy()
                          if step else np.asarray([cfg.soc0 if h in core.BESS_TABLE else 0.0 for h in t.index]))
                refs = [( "T0_reference", 0, None, None)]
                patterns = refs + list(fraction_patterns(phases, step, draws, SEED))
                for behavior, draw, pfrac, qfrac in patterns:
                    if pfrac is None:
                        p, q = t.p_gen_kw.to_numpy(), t.q_gen_kvar.to_numpy()
                        active, used = np.zeros(len(t), bool), t.p_pv_used_kw.to_numpy()
                    else:
                        p, q, active, used = physical_controls(t, step_oe, pfrac, qfrac, cfg.pf_min)
                    for house, p_kw, q_kvar in zip(t.index, p, q):
                        model.set_generator(house, p_kw, q_kvar)
                    metrics = snapshot_metrics(model)
                    results.append({"method": case, "step": step, "behavior": behavior, "draw": draw,
                                    "total_net_p_kw": float((p - t.load_p_kw).sum()),
                                    "total_net_q_kvar": float((q - t.load_q_kvar).sum()), **metrics})
                    for h, pk, qk, flag, pv_used, soc in zip(t.index, p, q, active, used, before):
                        row = t.loc[h]
                        writer.writerow((case, step, behavior, draw, h, pk, qk, int(flag),
                                         row.load_p_kw, row.load_q_kvar, row.p_oe_kw, pv_used,
                                         row.p_bess_charge_kw, row.p_bess_discharge_kw, soc))
                print(f"Stress {case} step {step}: {len(patterns)} solves", flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(out / "stress_outcomes.csv", index=False)
    frame.groupby(["method", "behavior"]).agg(
        evaluations=("converged", "size"), converged=("converged", "sum"),
        overvoltage_exact=("ov_exact", "sum"), overvoltage_reporting=("ov_reporting", "sum"),
        thermal_overload=("over_thermal", "sum"), max_voltage_excess_pu=("voltage_excess_pu", "max"),
        max_thermal_excess_points=("thermal_excess_points", "max"),
    ).reset_index().to_csv(out / "stress_summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT / "independent_stress")
    p.add_argument("--root", type=Path, default=NOMINAL)
    p.add_argument("--draws", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=12)
    args = p.parse_args()
    run(args.out.resolve(), args.root.resolve(), args.draws, args.max_steps)
