"""Rebuild the December revision's numeric tables from model records."""

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

NOM = Path("outputs_pqoe_v10_17")
SUITE = Path("outputs_pqoe_v10_17_article_suite")
REV = Path("outputs_pqoe_v10_17_reviewer")
MC = Path("outputs_pqoe_v10_17_full_monte_carlo")
REF = SUITE / "reference_replication/corrected_v10_17_unlimited_fixed_base"
PV = "total_pv_used_energy_MWh"
Q = "total_q_absorption_kvarh"
LINE = "max_line_loading_pct"
METHODS = ("base", "rsor")
COMPONENTS = ["Base", "E", "E+R", "E+B", "E+R+B"]


def metrics(frame):
    return pd.DataFrame(
        {"PV_kWh": frame[PV] * 1000, "Q_kvarh": frame[Q], "peak_pct": frame[LINE]}
    )


def events(read, folder, case):
    feeder = read(folder / "data" / f"feeder_energy_voltage_{case}.csv")
    lines = read(folder / "data" / f"line_loading_{case}.csv", index_col=0)
    return int((feeder.lv_max_voltage_pu > 1.05).sum()), int(
        (lines.max(axis=1) > 100).sum()
    )


def calculate(read, locate, inputs):
    t = {}

    def suite(name):
        return read(SUITE / "suite_tables" / (name + "_results.csv"))

    def summary(folder):
        return read(folder / "tables/summary_reproduction.csv").set_index("scenario")

    config = json.loads(
        locate(NOM / "rsor/tables/reproducibility_manifest_v10_17.json").read_text()
    )["config"]
    names = (
        "v_max_pu pf_min oe_sensitivity_delta_kw rsor_delta_kvar oe_voltage_safety_margin_pu "
        "csor_sens_threshold_pct_per_kw oe_security_voltage_tol_pu oe_security_loading_tol_pct "
        "rsor_q_min_factor rsor_score_percentile rsor_near_critical_band_pu rsor_current_weight "
        "rsor_loss_weight rsor_inverter_weight rsor_responsibility_cap rsor_effectiveness_exponent "
        "rsor_responsibility_exponent rsor_burden_exponent rsor_responsibility_gain rsor_burden_gain "
        "k_bess soc0 soc_min soc_max eta_c eta_d"
    ).split()
    tol = re.search(
        r"(?i)\btolerance=([^\s]+)", (inputs / "Master.dss").read_text()
    ).group(1)
    params = {k: config[k] for k in names}
    params["power_flow_tolerance"] = float(tol)
    t[3] = pd.DataFrame({"value": params})
    rows, balances, series = {}, {}, {}
    for label, folder, case in [
        ("Unlimited", REF, "unlimited"),
        ("Fixed", REF, "fixed"),
        ("Base", NOM / "base", "proposed"),
        ("RSOR", NOM / "rsor", "proposed"),
    ]:
        s = summary(folder).loc[case]
        ov, oc = events(read, folder, case)
        rows[label] = [s[PV] * 1000, s.max_lv_voltage_pu, s[LINE], ov, oc]
        if case != "proposed":
            continue
        ts = read(folder / "data/prosumer_timeseries_proposed.csv")
        series[label] = ts
        capacities = (
            read(folder / "tables/table3_bess_locations.csv")
            .set_index("house")
            .capacity_kwh
        )
        soc = (
            ts[ts.timestep == ts.timestep.max()]
            .set_index("house")
            .loc[capacities.index, "soc_pu"]
        )
        ac = 1000 * s.total_generated_active_power_MWh
        # Feeder load equals inverter AC injection minus signed net export and line/transformer losses.
        demand = ac - s.total_source_net_export_kwh - s.total_active_losses_kwh
        balances[label] = [
            s.total_available_pv_energy_MWh * 1000,
            s[PV] * 1000,
            s.total_curtailed_energy_MWh * 1000,
            ac,
            demand,
            s.total_bess_charge_kwh,
            s.total_bess_discharge_kwh,
            100 * soc.dot(capacities) / capacities.sum(),
            s[Q],
            s.total_source_net_export_kwh,
            s.total_active_losses_kwh,
            s.min_lv_voltage_pu,
            s.max_lv_voltage_pu,
            s[LINE],
            ov,
            oc,
        ]
    t[4] = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["PV_kWh", "Vmax_pu", "peak_pct", "OV_steps", "OC_steps"],
    )
    t[5] = pd.DataFrame(
        balances,
        index=[
            "available_PV",
            "used_PV",
            "curtailment",
            "AC",
            "load",
            "charge",
            "discharge",
            "SOC_pct",
            "Q",
            "net_export",
            "loss",
            "Vmin",
            "Vmax",
            "peak",
            "OV",
            "OC",
        ],
    )
    d = t[5]
    d["change"] = (d.RSOR - d.Base).div(d.Base.replace(0, np.nan)) * 100
    d.loc["peak", "change"] = d.at["peak", "RSOR"] - d.at["peak", "Base"]
    d.loc[["Vmin", "Vmax", "OV", "OC"], "change"] = np.nan
    ab = suite("ablation").sort_values("experiment_name")
    t[6] = metrics(ab).set_axis(COMPONENTS)
    grid = suite("pareto_sweep").sort_values(
        ["rsor_q_min_factor", "rsor_score_percentile"]
    )
    t[7] = metrics(grid).set_axis(
        [
            f"{a:.2f}/{b:.0f}"
            for a, b in zip(grid.rsor_q_min_factor, grid.rsor_score_percentile)
        ]
    )
    # In a fresh reviewer run all 12 results must be present before replacing this archived family.
    added = read(REV / "nominal_experiments/reviewer_nominal_results.csv").set_index(
        "name"
    )
    if len(added) != 12:
        raise ValueError("Reviewer results must contain all 12 cases.")
    nom = pd.DataFrame({k: summary(NOM / k).loc["proposed"] for k in METHODS}).T
    policies = pd.concat([nom, added[added.group == "uniform_q"].sort_values("alpha")])
    t[8] = metrics(policies)
    limits = {}
    for key in [
        "qmin",
        "percentile",
        "responsibility_gain",
        "burden_gain",
        "burden_exponent",
        "weights",
    ]:
        m = metrics(suite("sensitivity_" + key))
        limits[key] = [v for col in m for v in (m[col].min(), m[col].max())]
    t[9] = pd.DataFrame.from_dict(
        limits,
        orient="index",
        columns=["PV_min", "PV_max", "Q_min", "Q_max", "peak_min", "peak_max"],
    )
    pairs = suite("scenario_paired").set_index("experiment_name")
    t[10] = pd.DataFrame(
        {
            "PV_gain_pct": 100 * (pairs[PV + "_rsor"] / pairs[PV + "_base"] - 1),
            "Q_reduction_pct": 100 * (1 - pairs[Q + "_rsor"] / pairs[Q + "_base"]),
            "peak_delta_pp": pairs[LINE + "_rsor"] - pairs[LINE + "_base"],
        }
    )
    iso = pd.concat(
        [added.loc[["V0_load_only", "V1_base_pv_only", "V2_rsor_pv_only"]], nom]
    )
    # With PV disabled there are no eligible inverters. Use the recorded terminal integral.
    iso.loc["V0_load_only", Q] = added.loc[
        "V0_load_only", "q_absorption_from_terminal_kvarh"
    ]
    t[11] = metrics(iso)
    t[11].insert(2, "Vmin_pu", iso.min_lv_voltage_pu)
    equality = {}
    for label, (_, row) in zip(COMPONENTS, ab.iterrows()):
        if label in ("Base", "E+R+B"):
            ts = series["Base" if label == "Base" else "RSOR"]
        else:
            ts = read(
                SUITE
                / "ablation"
                / row.experiment_name
                / "data/prosumer_timeseries_proposed.csv"
            )
        q = ts.groupby("house").q_absorption_kvarh_step.sum()
        rpc = q.loc[ts.loc[ts.rpc == 1, "house"].unique()]
        access = ts[(ts.rpc == 1) & (ts.p_net_intended_kw > 1e-6)][
            ["responsibility", "q_rsor_factor"]
        ].dropna()

        def jain(x):
            return x.sum() ** 2 / (len(x) * (x * x).sum())

        equality[label] = [jain(q), jain(rpc), access.rank().corr().iloc[0, 1]]
    t[12] = pd.DataFrame.from_dict(
        equality, orient="index", columns=["Jain_PV", "Jain_RPC", "Spearman"]
    )
    mc = read(REV / "mc_audit/mc_paired_metrics_and_deltas.csv")
    stats = {}
    for key in [
        "pv_used_mwh",
        "pv_bess_ac_mwh",
        "q_absorption_kvarh",
        "net_export_kwh",
        "active_losses_kwh",
        "peak_loading_pct",
    ]:
        scale = 1000 if key.endswith("_mwh") else 1
        base, rsor = (mc[p + key] * scale for p in ("base_", "rsor_"))
        delta = rsor - base
        # The two raw MWh series above have been converted to kWh for Table 13.
        row_label = key.removesuffix("_mwh") + "_kwh" if key.endswith("_mwh") else key
        stats[row_label] = [base.mean(), rsor.mean(), delta.mean(), delta.min(), delta.max()]
    t[13] = pd.DataFrame.from_dict(
        stats,
        orient="index",
        columns=["Base_mean", "RSOR_mean", "delta_mean", "delta_min", "delta_max"],
    )
    t[14] = metrics(
        pd.concat(
            [nom, added.loc[[f"margin_1p0{x}_{m}" for x in (49, 48) for m in METHODS]]]
        )
    )
    stress = read(REV / "independent_stress/stress_outcomes.csv")
    counts = {}
    for case, group in stress.groupby("behavior", sort=True):
        both = [group[group.method == m] for m in METHODS]
        counts[case] = [
            both[0].ov_exact.sum(),
            len(both[0]),
            both[1].ov_exact.sum(),
            len(both[1]),
            both[0].voltage_excess_pu.max(),
            both[1].voltage_excess_pu.max(),
        ]
    t[15] = pd.DataFrame.from_dict(
        counts,
        orient="index",
        columns=[
            "Base_OV",
            "Base_N",
            "RSOR_OV",
            "RSOR_N",
            "Base_max_pu",
            "RSOR_max_pu",
        ],
    )
    return t, series
