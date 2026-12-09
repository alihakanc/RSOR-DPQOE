"""Additional nominal experiments using the archived v10.17 core and inputs."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
NOMINAL = ROOT / "outputs_pqoe_v10_17"
OUT = ROOT / "outputs_pqoe_v10_17_reviewer"
sys.path.insert(0, str(ROOT / "code"))
import stage1_rsor_dpqoe_v10_17 as core
from run_v10_17 import final_config, run_case


def uniform_q(model, cfg, candidates, intended, fairness_memory=None, *, alpha):
    """Replace the Q access policy before VSOR/CSOR, retaining the same Q capability."""
    return {
        h: {"q_rsor_factor": alpha, "q_rsor_abs_kvar": alpha * intended[h]["q_cap"]}
        for h in candidates if intended[h]["rpc"]
    }, []


def planned_cases():
    for name, rsor, pv, bess in (("V0_load_only", False, False, False),
                                 ("V1_base_pv_only", False, True, False),
                                 ("V2_rsor_pv_only", True, True, False)):
        yield {"name": name, "group": "pv_bess", "rsor": rsor, "pv": pv, "bess": bess, "target": 1.05}
    for alpha in (0.50, 0.60, 0.70, 0.80, 0.90):
        yield {"name": f"uniform_q_{alpha:.2f}".replace(".", "p"), "group": "uniform_q",
               "rsor": True, "pv": True, "bess": True, "alpha": alpha, "target": 1.05}
    for target in (1.049, 1.048):
        for name, rsor in (("base", False), ("rsor", True)):
            yield {"name": f"margin_{target:.3f}_{name}".replace(".", "p"), "group": "margin",
                   "rsor": rsor, "pv": True, "bess": True, "target": target}


def source_hashes():
    files = sorted((ROOT / "code").glob("stage1_rsor_dpqoe_v10_17.py"))
    files.extend(sorted(INPUTS.glob("*.*")))
    files.append(Path(__file__).resolve())
    return {x.relative_to(ROOT).as_posix(): sha256(x.read_bytes()).hexdigest() for x in files}


def atomic_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2), encoding="utf-8")
    pending.replace(path)


def summarize(folder, scenario="proposed", has_bess=True):
    data = folder / "data"
    summary = pd.read_csv(folder / "tables/summary_reproduction.csv").set_index("scenario").loc[scenario].to_dict()
    pv = pd.read_csv(data / f"prosumer_timeseries_{scenario}.csv")
    feeder = pd.read_csv(data / f"feeder_energy_voltage_{scenario}.csv")
    load = pd.read_csv(data / f"line_loading_{scenario}.csv", index_col=0).max(axis=1)
    if len(feeder) * 50 != len(pv) or len(feeder) != len(load):
        raise ValueError(f"Incomplete outputs: {folder} {scenario}")
    end = pv.sort_values("timestep").groupby("house").tail(1)
    battery = end[end["house"].isin(core.BESS_TABLE) & (end["pv_size_kw"] > 0) & has_bess]
    capacity = battery["house"].map({h: t[0] for h, t in core.BESS_TABLE.items()})
    rpc = pv[pv["rpc"] == 1].groupby("house")["q_absorption_kvarh_step"].sum()
    energy_before = float((capacity * 0.20).sum())
    energy_after = float((capacity * battery["soc_pu"]).sum())
    return {
        **summary,
        "q_absorption_from_terminal_kvarh": float(pv["q_gen_terminal_kvar"].clip(upper=0).sum() / -6.0),
        "physical_voltage_violation_steps": int((feeder["lv_max_voltage_pu"] > 1.05).sum()),
        "physical_voltage_violation_steps_1e6": int((feeder["lv_max_voltage_pu"] > 1.050001).sum()),
        "physical_thermal_violation_steps": int((load > 100).sum()),
        "jain_q_rpc_only": core.jain_fairness_index(rpc),
        "stored_energy_change_kwh": energy_after - energy_before,
    }


def aggregate(out, cases):
    rows = []
    for case in cases:
        folder = out / case["name"]
        case_file = folder / "reviewer_case.json"
        if case_file.exists():
            rows.append({**case, **summarize(folder, has_bess=case["bess"]), "folder": str(folder),
                         "wall_seconds": json.loads(case_file.read_text())["wall_seconds"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "reviewer_nominal_results.csv", index=False)
    return frame


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    cases = [c for c in planned_cases() if args.only == "all" or c["group"] == args.only]
    if args.smoke:
        cases = [c for c in cases if c["name"] in {
            "V0_load_only", "V2_rsor_pv_only", "uniform_q_0p80", "margin_1p049_rsor"}]
    hashes = source_hashes()
    status = {"mode": "smoke" if args.smoke else "full", "state": "running",
              "cases": [c["name"] for c in cases], "completed": []}
    atomic_json(status_path, status)
    try:
        for case in cases:
            folder = out / case["name"]
            status["running"] = case["name"]
            atomic_json(status_path, status)
            cfg = final_config(INPUTS, folder, rsor_enable=case["rsor"], n_steps=3 if args.smoke else 144)
            cfg = replace(cfg, pv_penetration_fraction=float(case["pv"]), v_max_pu=case["target"],
                          oe_boundary_hours=())
            contract = {"case": case, "n_steps": cfg.n_steps, "hashes": hashes}
            metadata = folder / "reviewer_case.json"
            if metadata.exists():
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                if saved["contract"] != contract:
                    raise RuntimeError(f"Configuration conflict for {folder}")
                summarize(folder, has_bess=case["bess"])
                print(f"Reused completed {case['name']}", flush=True)
            else:
                start = time.perf_counter()
                with ExitStack() as stack:
                    if not case["bess"]:
                        stack.enter_context(patch.object(core, "BESS_TABLE", {}))
                    if "alpha" in case:
                        stack.enter_context(patch.object(core, "_compute_rsor_limits", partial(uniform_q, alpha=case["alpha"])))
                    print(f"Running {case['name']}", flush=True)
                    run_case(case["name"], cfg)
                atomic_json(metadata, {"contract": contract, "wall_seconds": time.perf_counter() - start})
            status["completed"].append(case["name"])
            aggregate(out, cases)
            atomic_json(status_path, status)
        status.update(state="complete", running=None)
    except BaseException as exc:
        status.update(state="failed", error=repr(exc))
        raise
    finally:
        atomic_json(status_path, status)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "nominal_experiments")
    parser.add_argument("--only", choices=["all", "pv_bess", "uniform_q", "margin"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.out = args.out / "smoke"
    run(args)
