"""Build remaining reviewer outputs when the already-started source jobs finish."""

import argparse
import ctypes
from ctypes import wintypes
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_paired_monte_carlo import MC, run as audit_mc
from reviewer_figures import nominal_figures, save
from run_reviewer_experiments import OUT, ROOT, atomic_json


def is_running(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            return False
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        status = kernel.WaitForSingleObject(handle, 0)
        if status not in (0, 258):
            raise ctypes.WinError(ctypes.get_last_error())
        return status == 258
    finally:
        kernel.CloseHandle(handle)


def plot_stress(source, out):
    frame = pd.read_csv(source / "stress_summary.csv")
    labels = {
        "T0_reference": "Reference", "T1_high_p_zero_q": "High P, no Q",
        "T2_high_p_high_q": "High P, high Q", "T3_random": "Random",
        "T4_phase_high_p": "Phase high P", "T5_mixed": "Mixed",
    }
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained", sharey=True)
    for ax, col, title in zip(axes, ("overvoltage_reporting", "thermal_overload"),
                             ("Upper voltage", "Line loading")):
        for method, offset, color in (("base", -0.18, "#336c96"), ("rsor", 0.18, "#1f836a")):
            rows = frame[frame.method == method].set_index("behavior").reindex(labels)
            ratio = (rows[col] / rows["converged"].replace(0, np.nan) * 100).to_numpy()
            ax.bar(x + offset, ratio, width=0.35, color=color, label=method.upper())
        ax.set(title=title, xticks=x, ylim=(0, 104))
        ax.set_xticklabels(labels.values(), rotation=34, ha="right")
        ax.grid(axis="y", alpha=0.17)
        ax.legend()
    axes[0].set_ylabel("Exceedances among converged trials (%)")
    save(fig, out, "independent_dispatch_stress_v17")


def status_at(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main(args):
    out = OUT / "figures_and_tables"
    out.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "postprocessing_status.json"
    statuses = status_at(status_path)
    tasks = {
        "nominal_figures": (args.nominal_pid,
                           lambda: status_at(OUT / "nominal_experiments/status.json").get("state") == "complete",
                           lambda: nominal_figures(out)),
        "stress_figure": (args.stress_pid,
                          lambda: not is_running(args.stress_pid) and (OUT / "independent_stress/stress_summary.csv").is_file(),
                          lambda: plot_stress(OUT / "independent_stress", out)),
        "monte_carlo_audit": (args.main_pid,
                             lambda: status_at(ROOT / "v10_17_article_pipeline_status.json").get("phases", {}).get("monte_carlo") == "complete",
                             lambda: audit_mc(MC, OUT / "mc_audit", 100, 144)),
    }
    for name in tasks:
        if statuses.get(name) not in ("complete",):
            statuses[name] = "waiting"
    atomic_json(status_path, statuses)
    while any(value == "waiting" for value in statuses.values()):
        for name, (pid, ready, action) in tasks.items():
            if statuses[name] != "waiting":
                continue
            if ready():
                try:
                    print(f"Generating {name}", flush=True)
                    action()
                    statuses[name] = "complete"
                except Exception as exc:
                    statuses[name] = f"failed: {exc!r}"
            elif not is_running(pid):
                statuses[name] = f"source process {pid} ended without its completion indicator"
            atomic_json(status_path, statuses)
        if "waiting" in statuses.values():
            time.sleep(30)
    print(json.dumps(statuses, indent=2), flush=True)
    if any(state != "complete" for state in statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main-pid", type=int, required=True)
    p.add_argument("--nominal-pid", type=int, required=True)
    p.add_argument("--stress-pid", type=int, required=True)
    main(p.parse_args())
