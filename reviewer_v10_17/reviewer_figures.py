"""Generate reviewer figures from network coordinates and saved time series."""

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from run_reviewer_experiments import ROOT, INPUTS, NOMINAL, OUT, core, final_config, summarize

COLORS = {"A": "#187b87", "B": "#cd6c22", "C": "#7753a6"}
SUITE = ROOT / "outputs_pqoe_v10_17_article_suite"


def save(fig, out, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=320, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def topology(out, coords):
    cfg = final_config(INPUTS, out, rsor_enable=False, n_steps=144)
    model = core.DSSModel(INPUTS / "Master.dss", cfg)
    coords = pd.read_csv(coords, skiprows=1, skipinitialspace=True, dtype={"Busname": str})
    xy = coords.set_index("Busname")[["x", "y"]].apply(pd.to_numeric)
    if xy.index.has_duplicates or not np.isfinite(xy.to_numpy()).all():
        raise ValueError("Missing, duplicate or invalid IEEE feeder coordinates.")
    xy -= xy.loc["1"]
    dss = core.dss
    segments = []
    for name in model.line_names:
        dss.Lines.Name(name)
        left, right = (dss.Lines.Bus1().split(".")[0], dss.Lines.Bus2().split(".")[0])
        segments.append(xy.loc[[left, right]].to_numpy())
    rows = []
    for h, bus in model.house_to_bus.items():
        b = bus.split(".")[0]
        kw, rpc = core.PV_TABLE.get(h, (0.0, False))
        batt, pc, _ = core.BESS_TABLE.get(h, (0.0, 0.0, 0.0))
        rows.append({"house": h, "bus": b, "physical_phase": model.physical_phase_of_house(h),
                     "pv_kw": kw, "rpc": int(rpc), "bess_kwh": batt, "bess_kw": pc, **xy.loc[b].to_dict()})
    sites = pd.DataFrame(rows)
    counts = [len(segments), len(sites), int((sites.pv_kw > 0).sum()), int(sites.rpc.sum()), int((sites.bess_kwh > 0).sum())]
    if counts != [905, 55, 50, 30, 15]:
        raise ValueError(f"Unexpected topology or placement inventory: {counts}")
    sites.to_csv(out / "feeder_prosumer_locations.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.3, 7.0), layout="constrained")
    ax.add_collection(LineCollection(segments, colors="#53636c", linewidths=0.8, zorder=1))
    for phase, group in sites.groupby("physical_phase"):
        ax.scatter(group.x, group.y, c=COLORS[phase], s=31, edgecolors="white", linewidths=0.5, zorder=4)
    no_pv = sites[sites.pv_kw == 0]
    ax.scatter(no_pv.x, no_pv.y, s=22, marker="x", c="white", linewidths=1.0, zorder=5)
    rpc = sites[sites.rpc == 1]
    ax.scatter(rpc.x, rpc.y, s=9, marker="+", color="white", linewidths=0.7, zorder=6)
    bess = sites[sites.bess_kwh > 0]
    ax.scatter(bess.x, bess.y, marker="s", s=93, facecolors="none", edgecolors="#101b20", linewidths=0.9, zorder=5)
    ax.scatter(0, 0, marker="D", s=70, c="#19262d", edgecolor="white", linewidth=0.7, zorder=7)
    ax.annotate("MV/LV transformer", (0, 0), xytext=(12, 10), textcoords="offset points", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#344752"})
    handles = [Line2D([], [], marker="o", ms=6, ls="", color=color, label=f"Phase {p}")
               for p, color in COLORS.items()]
    handles += [Line2D([], [], marker="x", ms=6, ls="", color="#56616c", label="Load without PV"),
                Line2D([], [], marker="+", ms=7, ls="", color="#56616c", label="Reactive-power capable"),
                Line2D([], [], marker="s", ms=7, ls="", markerfacecolor="none", color="#16232b", label="BESS")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
              frameon=False, fontsize=9, ncols=3)
    ax.set(xlabel="Easting relative to transformer (m)", ylabel="Northing relative to transformer (m)",
           title="Modified IEEE European LV feeder and PV/BESS locations")
    ax.autoscale(); ax.set_aspect("equal")
    ax.grid(lw=0.4, alpha=0.22)
    save(fig, out, "feeder_topology_pv_bess_v17")


def reference_folder():
    return SUITE / "reference_replication" / "corrected_v10_17_unlimited_fixed_base"


def read_voltage_case(folder, scenario):
    d = folder / "data"
    volts = pd.read_csv(d / f"voltages_{scenario}.csv", index_col=0)
    feeder = pd.read_csv(d / f"feeder_energy_voltage_{scenario}.csv")
    if len(volts) != 144 or len(feeder) != 144:
        raise ValueError(f"Expected 144 voltage records in {folder}")
    return volts, feeder


def voltage_profiles(out):
    paths = [(reference_folder(), "unlimited", "Unlimited export"),
             (reference_folder(), "fixed", "Fixed export"),
             (NOMINAL / "base", "proposed", "Base-DPQOE"),
             (NOMINAL / "rsor", "proposed", "RSOR-DPQOE")]
    phase = pd.read_csv(out / "feeder_prosumer_locations.csv").set_index("house")["physical_phase"]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8), sharex=True, sharey=True, layout="constrained")
    rows = []
    for ax, (folder, scenario, name) in zip(axes.flat, paths):
        volts, feeder = read_voltage_case(folder, scenario)
        for p, color in COLORS.items():
            houses = [h for h in volts if phase[h] == p]
            ax.plot(feeder.hour, volts[houses], color=color, alpha=0.24, lw=0.75)
        ax.axhline(1.05, color="#942939", lw=1.1, ls="--")
        ax.set(title=name, xlim=(0, 24), xticks=np.arange(0, 25, 4))
        ax.grid(alpha=0.16)
        for scope, band in [("all_lv_nodes", feeder.lv_max_voltage_pu),
                            ("household_connections", volts.max(axis=1))]:
            peak = int(np.argmax(band.to_numpy()))
            maximum = float(band.max())
            count = int((band > 1.05).sum())
            rows.append({"method": name, "scope": scope, "peak_step": peak, "peak_hour": peak / 6,
                         "max_voltage_pu": maximum, "max_excess_pu": max(maximum - 1.05, 0.0),
                         "min_voltage_pu": float(feeder.lv_min_voltage_pu.min() if scope == "all_lv_nodes" else volts.min().min()),
                         "steps_above_1p05": count, "minutes_above_1p05": count * 10,
                         "steps_above_1p050001": int((band > 1.050001).sum()),
                         "steps_near_limit_1p049_to_1p05": int(band.between(1.049, 1.05).sum()),
                         "peak_house": volts.iloc[peak].idxmax() if scope == "household_connections" else ""})
    axes[1, 0].set_xlabel("Simulation time (h)")
    axes[1, 1].set_xlabel("Simulation time (h)")
    axes[0, 0].set_ylabel("Household voltage (p.u.)")
    axes[1, 0].set_ylabel("Household voltage (p.u.)")
    axes[0, 0].legend(handles=[Line2D([], [], c=color, label=f"Phase {p}") for p, color in COLORS.items()],
                      loc="upper left", ncols=3, fontsize=7)
    pd.DataFrame(rows).to_csv(out / "voltage_statistics_four_methods.csv", index=False)
    save(fig, out, "voltage_profiles_four_methods_v17")


def nominal_figures(out):
    folder = OUT / "nominal_experiments"
    added = pd.read_csv(folder / "reviewer_nominal_results.csv")
    if len(added) != 12 or added.name.nunique() != 12:
        raise ValueError("Expect all 12 full reviewer runs.")
    nominal = pd.DataFrame([{"name": method, "folder": str(NOMINAL / method), "target": 1.05,
                             **summarize(NOMINAL / method)} for method in ("base", "rsor")])
    keys = {"V0_load_only": "Load only", "V1_base_pv_only": "Base, PV",
            "V2_rsor_pv_only": "RSOR, PV", "base": "Base, PV+BESS", "rsor": "RSOR, PV+BESS"}
    combined = pd.concat([added, nominal], ignore_index=True)
    fig, (left, right) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True, layout="constrained")
    for name, label in keys.items():
        loc = Path(combined.set_index("name").loc[name, "folder"])
        _, feeder = read_voltage_case(loc, "proposed")
        left.plot(feeder.hour, feeder.lv_max_voltage_pu, label=label)
        right.plot(feeder.hour, feeder.lv_min_voltage_pu, label=label)
    left.axhline(1.05, c="#942939", ls="--", lw=1)
    left.set(ylabel="Maximum LV voltage (p.u.)")
    left.legend(fontsize=8, ncols=2)
    right.set(ylabel="Minimum LV voltage (p.u.)", xlabel="Simulation time (h)", xlim=(0, 24))
    save(fig, out, "pv_bess_voltage_isolation_v17")
    comparison = pd.concat([added[added.group == "uniform_q"], nominal], ignore_index=True)
    q = "q_absorption_from_terminal_kvarh"
    e = "total_generated_active_power_MWh"
    target_q = float(nominal.set_index("name").loc["rsor", q])
    comparison["absolute_gap_vs_rsor_kvarh"] = (comparison[q] - target_q).abs()
    comparison.to_csv(out / "uniform_q_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
    ax.scatter(comparison[q], comparison[e] * 1000, color="#245c85")
    for _, row in comparison.iterrows():
        label = row["name"] if pd.isna(row["alpha"]) else f'{row["alpha"]:.2f}'
        ax.annotate(label, (row[q], row[e] * 1000), xytext=(5, 5), textcoords="offset points")
    ax.set(xlabel="Inverter reactive absorption (kvarh)", ylabel="PV–BESS AC energy (kWh)")
    ax.grid(alpha=0.2)
    save(fig, out, "uniform_q_vs_rsor_v17")
    pd.concat([added[added.group == "margin"], nominal], ignore_index=True).to_csv(out / "operating_voltage_margin.csv", index=False)


def ablation_diagnostics(out):
    manifest = pd.read_csv(SUITE / "suite_tables/ablation_results.csv")
    if len(manifest) != 5 or not (manifest.n_steps == 144).all():
        raise ValueError("Expected five full ablation method records.")
    summaries, houses = [], []
    for case in manifest.itertuples(index=False):
        folder = Path(case.result_source_dir)
        data = pd.read_csv(folder / "data/prosumer_timeseries_proposed.csv")
        q = data.groupby("house").q_absorption_kvarh_step.sum()
        eligible = data[(data.rpc == 1) & (data.p_net_intended_kw > 1e-6)]
        q_rpc = q.reindex(data.loc[data.rpc == 1, "house"].unique())
        allocation = eligible[["responsibility", "q_rsor_factor"]].dropna()
        correlation = allocation.rank().corr().loc["responsibility", "q_rsor_factor"] if not allocation.empty else np.nan
        summaries.append({
            "case": case.experiment_name, "jain_q_all_pv": core.jain_fairness_index(q),
            "jain_q_rpc_only": core.jain_fairness_index(q_rpc),
            "spearman_responsibility_q_factor": correlation, "rpc_exporting_rows": len(eligible),
            **summarize(folder),
        })
        by_house = data.groupby(["house", "phase", "rpc"], as_index=False).agg(
            daily_q_absorption_kvarh=("q_absorption_kvarh_step", "sum"),
            daily_curtailment_kwh=("curtailed_kwh_step", "sum"),
            average_inverter_occupation=("inverter_occupation", "mean"),
        )
        access = eligible.groupby("house", as_index=False)[["responsibility", "q_rsor_factor",
                                                            "effectiveness", "operating_burden"]].mean()
        by_house = by_house.merge(access, on="house", how="left", validate="one_to_one")
        by_house.insert(0, "case", case.experiment_name)
        houses.append(by_house)
    pd.DataFrame(summaries).to_csv(out / "ablation_rpc_jain_and_q_access.csv", index=False)
    pd.concat(houses, ignore_index=True).to_csv(out / "ablation_q_access_by_prosumer.csv", index=False)


def environment(out):
    packages = {}
    for name in ("numpy", "pandas", "matplotlib", "OpenDSSDirect.py", "dss-python", "scipy", "pvlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    data = {"platform": platform.platform(), "python": sys.version, "packages": packages,
            "opendss": core.dss.Basic.Version(), "simulation_interval_minutes": 10,
            "power_flow_tolerance": 1e-9, "max_iterations": 100, "frequency_hz": 50,
            "nominal_analysis_loop": "sequential"}
    (out / "software_environment.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("topology", "voltage", "nominal", "ablation"))
    p.add_argument("--out", type=Path, default=OUT / "figures_and_tables")
    p.add_argument("--coords", type=Path, default=INPUTS / "Buscoords.csv")
    args = p.parse_args()
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if args.phase == "topology":
        topology(destination, args.coords.resolve())
        environment(destination)
    elif args.phase == "voltage":
        voltage_profiles(destination)
    elif args.phase == "nominal":
        nominal_figures(destination)
    else:
        ablation_diagnostics(destination)
