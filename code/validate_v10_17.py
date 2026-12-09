"""Fail-closed contract checks for the v10.17 package."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import stage1_rsor_dpqoe_v10_17 as core

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "stage1_rsor_dpqoe_v10_17.py"
INPUT_DIR = ROOT.parent / "inputs"


EXPECTED_COUNTS = {
    ("2c__007", 56.0): 36,
    ("2c__0225", 98.0): 18,
    ("2c_16", 98.0): 482,
    ("35_sac_xsc", 128.0): 249,
    ("4c_70", 210.0): 46,
    ("4c_95_sac_xc", 233.0): 1,
    ("4c_185", 348.0): 26,
    ("4c__35", 497.0): 47,
}


def _objects(master, kind):
    prefix = f"new {kind}."
    objects = {}
    for line in master.splitlines():
        if line.lower().startswith(prefix):
            name, *tokens = line[len(prefix):].split()
            assert name.lower() not in objects, name
            objects[name.lower()] = {key.lower(): value.lower() for key, value in
                                     (token.split("=", 1) for token in tokens if "=" in token)}
    return objects


def _reference_rows(name, skip=1):
    with (INPUT_DIR / "ieee_reference" / name).open(newline="", encoding="utf-8-sig") as handle:
        for _ in range(skip):
            next(handle)
        return list(csv.DictReader(handle))


def check_feeder(master):
    lines = _objects(master, "line")
    codes = _objects(master, "linecode")
    loads = _objects(master, "load")
    assert len(lines) == 905 and len(codes) == 10 and len(loads) == 55
    assert Counter((v["linecode"], float(v["normamps"])) for v in lines.values()) == Counter(EXPECTED_COUNTS)
    for row in _reference_rows("Lines.csv"):
        actual = lines[row["Name"].lower()]
        ieee_code = row["LineCode"]
        selected = "35_SAC_XSC" if ieee_code in {"4c_.06", "4c_.1"} else ieee_code
        assert actual["linecode"] == core._safe_dss_name(selected).lower(), row["Name"]
        for key in ("Bus1", "Bus2"):
            assert actual[key.lower()] == row[key] + core._phase_nodes(row["Phases"]), row["Name"]
        assert float(actual["length"]) == float(row["Length"]) and actual["units"] == row["Units"], row["Name"]
        assert float(actual["normamps"]) == core.literature_ampacity_for_linecode(selected), row["Name"]
    for row in _reference_rows("LineCodes.csv"):
        code = codes[core._safe_dss_name(row["Name"]).lower()]
        for key in ("R1", "R0", "X1", "X0", "C1", "C0"):
            assert float(code[key.lower()]) == float(row[key]), (row["Name"], key)
        assert code["units"] == row["Units"]
    for row in _reference_rows("Loads.csv", skip=2):
        load = loads[row["Name"].lower()]
        assert load["bus1"] == row["Bus"] + core._phase_nodes(row["phases"])
        assert load["model"] == "1" and load["vminpu"] == "0.80" and load["vmaxpu"] == "1.25"
    assert "set defaultbasefrequency=50" in master.lower()


def check_battery_dispatch(cfg):
    battery = (6.5, 3.0, 3.0)
    pv, pc, pd, soc = core._active_dispatch(cfg, p_pv=0.0, p_load=0.3, p_oe=0.0,
                                           s_rated=4.4, battery=battery, soc=0.5, unlimited=False)
    assert pv == pc == 0 and math.isclose(pd, 0.3) and soc < 0.5
    pv, pc, pd, soc = core._active_dispatch(cfg, p_pv=0.0, p_load=1.0, p_oe=0.0,
                                           s_rated=4.4, battery=battery, soc=0.201, unlimited=False)
    assert math.isclose(soc, cfg.soc_min) and math.isclose(pd / cfg.eta_d * cfg.dt_hours, 0.0065)
    pv, pc, pd, soc = core._active_dispatch(cfg, p_pv=5.0, p_load=0.2, p_oe=5.0,
                                           s_rated=4.4, battery=battery, soc=0.899, unlimited=False)
    assert math.isclose(soc, cfg.soc_max) and math.isclose(pv - pc + pd, 4.4)


def run_contract_checks(with_opendss: bool, inputs: Path = INPUT_DIR) -> None:
    cfg = core.Config()
    assert core.MODEL_VERSION == "10.17"
    assert cfg.line_norm_amps is None
    assert cfg.allow_uniform_line_ampacity is False
    assert cfg.strict_ampacity_validation is True
    assert cfg.csor_water_filling is True
    assert cfg.vsor_progressive_filling is True
    assert cfg.rsor_relief_physical_phase is True
    assert cfg.oe_security_loading_tol_pct == 0.0
    assert "sum() / 2.0" not in CORE.read_text(encoding="utf-8")
    inputs = inputs.resolve()
    master = inputs / "Master.dss"
    check_feeder(master.read_text(encoding="utf-8"))
    check_battery_dispatch(cfg)

    if with_opendss:
        dss_cfg = core.Config(mapping_csv=inputs / "house_mapping.csv")
        model = core.DSSModel(master, dss_cfg)
        assert model.ampacity_validation["passed"] is True
        assert core.dss.Solution.Frequency() == 50.0
        house = sorted(model.house_to_load)[0]
        load_name = model.house_to_load[house]
        core.dss.Loads.Name(load_name)
        core.dss.Loads.kW(1.0)
        core.dss.Loads.kvar(0.3287)
        model.solve()
        p_kw, q_kvar = model.get_house_load_power(house)
        assert abs(p_kw - 1.0) < 1e-6, (house, p_kw)
        assert abs(q_kvar - 0.3287) < 1e-6, (house, q_kvar)
        model.create_or_reset_pv_generators()
        intended = core._intended_pq_for_all_prosumers(model, dss_cfg, 1.0)[house]
        assert math.isclose(intended["q_net"] + intended["q_ld"], -intended["q_abs"])
        core._restore_generators_for_fixed_set(model, {house: (intended["p_net"], intended["q_net"])})
        core.dss.Circuit.SetActiveElement(f"Generator.PV_{house}")
        assert math.isclose(core.dss.CktElement.Powers()[1], intended["q_abs"], abs_tol=1e-6)

    print("v10.17 contract: PASS")


def check_nominal_outputs(root: Path) -> None:
    import pandas as pd
    from run_v10_17 import final_config
    from run_v10_17_article_suite import _compatible_deterministic_case

    report = {}
    cfg = core.Config()
    for name, rsor in (("base", False), ("rsor", True)):
        folder = root / name
        expected = final_config(INPUT_DIR, folder, rsor_enable=rsor, n_steps=144)
        compatible, reason = _compatible_deterministic_case(folder, expected, INPUT_DIR, rsor)
        if not compatible:
            raise ValueError(f"{name}: {reason}")
        t = pd.read_csv(folder / "data" / "prosumer_timeseries_proposed.csv").sort_values(["house", "timestep"])
        feeder = pd.read_csv(folder / "data" / "feeder_energy_voltage_proposed.csv")
        assert len(feeder) == 144 and not t.duplicated(["house", "timestep"]).any()
        assert len(t) == 144 * len(core.PV_TABLE) and t.groupby("house").size().eq(144).all()
        active_excess = t["p_out_terminal_kw"] - t["p_oe_kw"].fillna(0)
        inverter_excess = t["p_gen_terminal_kw"].abs()
        inverter_excess = (inverter_excess**2 + t["q_gen_terminal_kvar"]**2)**0.5 - (
            t["pv_size_kw"] * t["rpc"].map({1: 1.1, 0: 1.0})
        )
        battery = t[t["house"].isin(core.BESS_TABLE) & (t["pv_size_kw"] > 0)].copy()
        capacity = battery["house"].map({house: limits[0] for house, limits in core.BESS_TABLE.items()})
        soc_before = battery.groupby("house")["soc_pu"].shift().fillna(cfg.soc0)
        battery_energy_error = ((battery["soc_pu"] - soc_before) * capacity - (
            battery["p_bess_charge_kw"] * cfg.eta_c - battery["p_bess_discharge_kw"] / cfg.eta_d
        ) * cfg.dt_hours).abs()
        pv_balance = (t["pv_available_kw"] - t["p_pv_used_kw"] - t["curtailed_kw"]).abs()
        terminal_balance = (
            t["p_pv_used_kw"] - t["p_bess_charge_kw"] + t["p_bess_discharge_kw"] - t["p_gen_terminal_kw"]
        ).abs()
        summary = pd.read_csv(folder / "tables" / "summary_reproduction.csv").iloc[0]
        metrics = {
            "house_steps": len(t),
            "max_active_oe_excess_kw": max(0.0, float(active_excess.max())),
            "max_inverter_excess_kva": max(0.0, float(inverter_excess.max())),
            "max_battery_energy_error_kwh": float(battery_energy_error.max()),
            "max_pv_balance_error_kw": float(pv_balance.max()),
            "max_terminal_balance_error_kw": float(terminal_balance.max()),
            "max_lv_voltage_pu": float(feeder["lv_max_voltage_pu"].max()),
            "max_line_loading_pct": float(summary["max_line_loading_pct"]),
        }
        errors = [v for k, v in metrics.items() if k.startswith("max_") and k.rsplit("_", 1)[-1] in {"kw", "kva", "kwh"}]
        assert all(math.isfinite(v) and v <= 1e-5 for v in errors), metrics
        assert battery["soc_pu"].between(cfg.soc_min - 1e-10, cfg.soc_max + 1e-10).all()
        assert metrics["max_lv_voltage_pu"] <= cfg.v_max_pu and metrics["max_line_loading_pct"] <= 100, metrics
        report[name] = metrics
    path = root / "nominal_verification_v10_17.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"v10.17 144-step nominal output verification: PASS ({path})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-opendss", action="store_true")
    parser.add_argument("--nominal-results", type=Path, help="Verify 144-step Base and RSOR result files")
    args = parser.parse_args()
    nominal_root = args.nominal_results.resolve() if args.nominal_results is not None else None
    run_contract_checks(args.with_opendss)
    if nominal_root is not None:
        check_nominal_outputs(nominal_root)


if __name__ == "__main__":
    main()
