"""December revision redraws. Numeric plots use unrounded records."""

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from tables import NOM, REF, REV, METHODS
import reviewer_figures as reviewer


def save(fig, out, number):
    fig.savefig(out / f"figure_{number:02}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / f"figure_{number:02}.pdf", bbox_inches="tight")
    plt.close(fig)


def concepts(out):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    points = [
        (0.14, 0.82),
        (0.49, 0.82),
        (0.84, 0.82),
        (0.84, 0.50),
        (0.49, 0.50),
        (0.14, 0.50),
        (0.14, 0.16),
        (0.49, 0.16),
        (0.84, 0.16),
    ]
    texts = [
        "Feeder, PV, load, phase, SOC",
        "Full or selective Q access\nE, R, B → access factor",
        "Two-pass VSOR / CSOR\nprogressive allocation",
        "Common PV–BESS dispatch",
        "Trial net P and Q",
        "Three-phase OpenDSS\nvoltage, loading, convergence",
        "Accept and record limits\nAdvance SOC once",
        "Jointly tighten P and Q\nretain pre-step SOC",
        "Report failure if no feasible trial",
    ]
    boxes = []
    for i, ((x, y), label) in enumerate(zip(points, texts)):
        node = ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.5", fc="#e6eff3", ec="#537282"),
            fontsize=9,
            zorder=3,
        )
        boxes.append(node.get_bbox_patch())

    def arrow(i, j, label="", curve=0):
        ax.annotate(
            "",
            points[j],
            points[i],
            arrowprops=dict(
                arrowstyle="->",
                patchA=boxes[i],
                patchB=boxes[j],
                shrinkA=2,
                shrinkB=2,
                connectionstyle=f"arc3,rad={curve}",
            ),
        )
        if label:
            ax.text(
                (points[i][0] + points[j][0]) / 2,
                (points[i][1] + points[j][1]) / 2,
                label,
                fontsize=8,
            )

    for i in range(5):
        arrow(i, i + 1)
    arrow(5, 6, "Pass")
    arrow(5, 7, "Fail")
    arrow(7, 4, "Retry")
    arrow(7, 8, "Exhausted")
    save(fig, out, 1)
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    q = np.linspace(0, 1, 180)
    v = 0.55 + 0.52 * q
    current = 1.11 - 0.39 * q**2
    ceiling = np.minimum(v, current)
    cap = 0.58
    ax.fill_between(q, 0, ceiling, color="#e0e5e9", label="Base candidate region")
    ax.fill_between(
        q, 0, ceiling, where=q <= cap, color="#84bbaf", label="Selective Q access"
    )
    ax.plot(q, v, label="VSOR boundary")
    ax.plot(q, current, label="CSOR boundary")
    ax.axvline(cap, ls="--", color="#374652", label="Selective Q cap")
    ax.scatter(
        [0.39],
        [0.52],
        marker="D",
        color="#263e4d",
        label="Illustrative reference dispatch",
    )
    ax.set(
        xlabel="Reactive absorption (normalized magnitude)",
        ylabel="Net active export (normalized)",
        xlim=(0, 1),
        ylim=(0, 1.2),
    )
    ax.legend(fontsize=8, ncols=2)
    ax.set_title("Illustrative access restriction; active limits are recalculated")
    save(fig, out, 2)


def draw(t, series, read, locate, inputs, out):
    concepts(out)
    reviewer.topology(out, inputs / "Buscoords.csv")
    for ext in ("png", "pdf"):
        (out / f"feeder_topology_pv_bess_v17.{ext}").rename(out / f"figure_03.{ext}")
    sites = pd.read_csv(out / "feeder_prosumer_locations.csv").set_index("house")
    fig, axs = plt.subplots(
        2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (label, folder, case) in zip(
        axs.flat,
        [
            ("Unlimited", REF, "unlimited"),
            ("Fixed", REF, "fixed"),
            ("Base", NOM / "base", "proposed"),
            ("RSOR", NOM / "rsor", "proposed"),
        ],
    ):
        volts = read(folder / "data" / f"voltages_{case}.csv", index_col=0)
        hour = read(folder / "data" / f"feeder_energy_voltage_{case}.csv").hour
        for phase, color in reviewer.COLORS.items():
            houses = sites.index[sites.physical_phase == phase].intersection(
                volts.columns
            )
            lines = ax.plot(hour, volts[houses], c=color, alpha=0.38, lw=0.7)
            lines[0].set_label("Phase " + phase)
        ax.axhline(1.05, ls="--", color="firebrick")
        ax.set_title(label)
    axs[0, 0].legend(fontsize=7)
    fig.supxlabel("Simulation time (h)")
    fig.supylabel("Household voltage (pu)")
    save(fig, out, 4)
    d = t[5]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    changes = d.loc[["used_PV", "AC", "curtailment", "Q", "loss"], "change"]
    bars = a.barh(
        ["Utilized PV", "PV–BESS AC", "Curtailment", "Q absorption", "Network losses"],
        changes,
    )
    a.bar_label(bars, fmt="%+.2f", padding=2, fontsize=8)
    a.margins(x=0.14)
    a.invert_yaxis()
    a.set_xlabel("RSOR relative to Base (%)")
    margin = 100 - d.loc["peak", ["Base", "RSOR"]]
    bars = b.barh(["Base", "RSOR"], margin)
    b.bar_label(bars, fmt="%.2f", padding=2)
    b.margins(x=0.13)
    b.invert_yaxis()
    b.set_xlabel("Remaining thermal margin (pp)")
    save(fig, out, 5)
    base = t[6].loc["Base"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    norm = Normalize(95, 100)
    for ax, frame, nominal in zip(axs, [t[6].drop("Base"), t[7]], ["E+R+B", "0.25/75"]):
        for label, r in frame.iterrows():
            x = 100 * (r.PV_kWh / base.PV_kWh - 1)
            y = 100 * (1 - r.Q_kvarh / base.Q_kvarh)
            point = ax.scatter(
                x,
                y,
                c=[r.peak_pct],
                norm=norm,
                cmap="viridis",
                marker="D" if label == nominal else "o",
            )
            ax.annotate(
                label, (x, y), xytext=(2, 4), textcoords="offset points", fontsize=8
            )
        ax.margins(0.18)
        ax.set_xlabel("Utilized PV gain (%)")
    axs[1].scatter(0, 0, color="grey", marker="+")
    axs[0].set_ylabel("Q absorption reduction (%)")
    fig.colorbar(point, ax=axs, label="Peak loading (%)")
    save(fig, out, 6)
    u = t[8]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    uni = u.drop("rsor").sort_values("Q_kvarh")
    a.plot(uni.Q_kvarh, uni.PV_kWh, ls="--", alpha=0.6)
    for k, r in u.iterrows():
        a.scatter(r.Q_kvarh, r.PV_kWh, marker="D" if k == "rsor" else "o")
        a.annotate(
            k.replace("uniform_q_", "").replace("0p", "0."),
            (r.Q_kvarh, r.PV_kWh),
            fontsize=8,
        )
    a.set(xlabel="Q absorption (kvarh)", ylabel="Utilized PV (kWh)")
    order = list(u.index[:2]) + list(u.index[2:][::-1])
    m = 100 - u.loc[order, "peak_pct"]
    bars = b.barh(
        [k.replace("uniform_q_", "a = ").replace("0p", "0.") for k in order], m
    )
    b.bar_label(
        bars,
        labels=["<0.001" if 0 <= v < 0.001 else f"{v:.3f}" for v in m],
        padding=2,
        fontsize=8,
    )
    b.margins(x=0.15)
    b.invert_yaxis()
    b.set_xlabel("Remaining thermal margin (pp)")
    save(fig, out, 7)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True, layout="constrained")
    s = t[10]
    labels = ["Low PV", "Nominal", "High PV", "Low load", "High load", "70% PV"]
    for ax, col, title in zip(
        axs, s, ["PV gain (%)", "Q reduction (%)", "Peak loading change (pp)"]
    ):
        bars = ax.barh(
            labels,
            s[col],
            color=["#287e80" if k == "base" else "#7da5bc" for k in s.index],
        )
        ax.bar_label(
            bars,
            fmt="%+.2f" if col == "peak_delta_pp" else "%.2f",
            padding=2,
            fontsize=8,
        )
        ax.margins(x=0.2)
        ax.axvline(0, lw=0.65, c="black")
        ax.set_xlabel(title)
    axs[0].invert_yaxis()
    save(fig, out, 8)
    fig, axs = plt.subplots(
        2, 2, figsize=(10, 6), sharex=True, sharey="row", layout="constrained"
    )
    for j, method in enumerate(METHODS):
        for label, folder in [
            ("Load only", REV / "nominal_experiments/V0_load_only"),
            (
                "PV only",
                REV
                / "nominal_experiments"
                / ("V1_base_pv_only" if j == 0 else "V2_rsor_pv_only"),
            ),
            ("PV + BESS", NOM / method),
        ]:
            f = read(folder / "data/feeder_energy_voltage_proposed.csv")
            for ax, col in zip(axs[:, j], ["lv_max_voltage_pu", "lv_min_voltage_pu"]):
                ax.plot(f.hour, f[col], label=label)
        axs[0, j].set_title(method.upper())
        axs[0, j].axhline(1.05, ls="--", lw=0.7)
    axs[0, 0].legend(fontsize=8)
    axs[0, 0].set_ylabel("Maximum LV voltage (pu)")
    axs[1, 0].set_ylabel("Minimum LV voltage (pu)")
    fig.supxlabel("Time (h)")
    save(fig, out, 9)

    def household(frame):
        return frame.groupby("house").agg(
            pv=("p_pv_used_kw", lambda x: x.sum() / 6),
            q=("q_absorption_kvarh_step", "sum"),
        )

    dif = household(series["RSOR"]) - household(series["Base"])
    dif.q = -dif.q
    selected = list(
        dict.fromkeys(
            [dif.pv.idxmax(), dif.pv.idxmin(), dif.q.idxmax(), dif.q.idxmin()]
            + list(dif.q.sort_values(ascending=False).index)
        )
    )[:6]
    selected = dif.loc[selected]
    paper_order = ["6A", "12B", "22C", "55B", "1A", "4B"]
    if set(selected.index) == set(paper_order):
        selected = selected.loc[paper_order]
    dif.join(sites[["rpc", "bess_kwh"]]).to_csv(out / "figure_10_sites.csv")
    selected.to_csv(out / "figure_10_selected.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for rpc in (True, False):
        for battery in (True, False):
            ix = dif.index[
                (sites.loc[dif.index, "rpc"].astype(bool) == rpc)
                & ((sites.loc[dif.index, "bess_kwh"] > 0) == battery)
            ]
            a.scatter(
                dif.loc[ix, "pv"],
                dif.loc[ix, "q"],
                facecolors="none" if battery else "#337f83",
                edgecolors="#245b68",
                marker="o" if rpc else "s",
                label=("RPC" if rpc else "Non-RPC") + (" / BESS" if battery else ""),
            )
    for h in ["6A", "12B", "22C", "55B"]:
        row = dif.loc[h]
        a.annotate(
            h, (row.pv, row.q), xytext=(2, 3), textcoords="offset points", fontsize=7
        )
    a.margins(0.12)
    a.legend(fontsize=7)
    a.set(xlabel="Utilized PV change (kWh)", ylabel="Q reduction (kvarh)")
    b.barh(selected.index, selected.pv)
    b.invert_yaxis()
    b.set_xlabel("Utilized PV change (kWh)")
    top = b.twiny()
    top.scatter(selected.q, selected.index, marker="D", c="darkorange")
    top.set_xlabel("Q reduction (kvarh)")
    save(fig, out, 10)
    mc = read(REV / "mc_audit/mc_paired_metrics_and_deltas.csv")
    x = -mc.delta_q_absorption_kvarh
    y = 1000 * mc.delta_pv_used_mwh
    fig, a = plt.subplots(figsize=(7, 4.5), layout="constrained")
    s = a.scatter(x, y, c=mc.pv_factor, cmap="viridis")
    a.scatter(
        x.mean(),
        y.mean(),
        marker="D",
        color="red",
        label=f"Mean {x.mean():.2f} kvarh, {y.mean():.2f} kWh",
    )
    a.legend()
    a.set(
        xlabel="Q absorption reduction (kvarh)",
        ylabel="Utilized PV gain (kWh)",
        title=f"{((x>0)&(y>0)).sum()}/{len(x)} paired gains",
    )
    fig.colorbar(s, ax=a, label="PV scaling factor")
    save(fig, out, 11)
    sec = read(
        REV / "mc_audit/mc_security_all_lv_by_sample.csv", float_precision="round_trip"
    )
    rep = read(
        REV / "mc_audit/mc_critical_fixed_dispatch_replay.csv",
        float_precision="round_trip",
    )
    fig = plt.figure(figsize=(9, 6), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    for method, g in sec.groupby("method"):
        margin = 1e6 * (1.05 - g.max_lv_voltage_pu)
        if not (margin > 0).all():
            raise ValueError("Upper-voltage margin must be strictly positive.")
        a.scatter(g.peak_loading_pct, margin, label=method, alpha=0.65)
        b.step(
            np.sort(g.peak_loading_pct),
            100 * np.arange(1, len(g) + 1) / len(g),
            where="post",
            label=method,
        )
    a.set(
        yscale="log",
        xlabel="Daily peak line loading (%)",
        ylabel="Upper-voltage margin (micro-pu)",
    )
    a.legend()
    b.set(xlabel="Peak line loading (%)", ylabel="Cumulative realizations (%)")
    b.legend(loc="lower right")
    near = sec.assign(near=sec.peak_loading_pct >= 99.9).groupby("method").near.sum()
    b.text(
        0.03,
        0.96,
        f"≥99.9%: Base {near.base}/100, RSOR {near.rsor}/100",
        transform=b.transAxes,
        va="top",
        fontsize=8,
    )
    c.text(
        0.03,
        0.96,
        f"{len(rep):,} replays; {int(rep.ov_exact.sum())} voltage violations",
        transform=c.transAxes,
        va="top",
        fontsize=8,
    )
    c.hist((rep.max_lv_voltage_pu - rep.raw_max_lv_voltage_pu) * 1e10, bins=25)
    c.set(xlabel="Replay − archived voltage (1e−10 pu)", ylabel="Number of replays")
    save(fig, out, 12)
