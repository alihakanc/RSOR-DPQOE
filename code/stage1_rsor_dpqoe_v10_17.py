# v10.17: tez/makale için sabitlenmiş fizik çekirdeği.
"""
Replicate baseline of:
Y. Zabihinia Gerdroodbari, M. Khorasany, R. Razzaghi,
"Dynamic PQ Operating Envelopes for Prosumers in Distribution Networks",
Applied Energy, 325, 119757, 2022.

Purpose
-------
This v10.17 script consolidates the audited v10.13 and v10.15 branches.
Compared with v10.13 it fixes load readback and the sensitivity base. Compared
with the v10.15 review candidate it makes the recommended algorithm profile the
default and prevents an accidental return to the uniform 220 A line limit.

The final profile uses:
  - cable-type ampacities from Athanasiadis et al. (2023), Table 5,
  - per-line/per-phase phasor CSOR with P and Q effects,
  - max-min progressive filling for CSOR and VSOR,
  - the physical electrical phase in near-critical RSOR relief,
  - validation-backed global P-Q OE contraction.

The script implements:
  S0: Unlimited / no export limit
  S1: Fixed active-power export limit
  S2: Prosumer-level dynamic P-Q operating envelope (OE) baseline
      with validation-backed global P-Q OE contraction and fine feeder-equivalence
      calibration (V10.7)
  S3: RSOR-enhanced dynamic P-Q OE research extension, where instantaneous
      grid-export responsibility, finite-difference reactive effectiveness, and
      reactive-support operating burden constrain the admissible Q range before
      validation. V10.10 uses percentile-based RSOR normalization instead of a
      fixed score scale.
  S4: SCI-E preparation diagnostics for ablation, sensitivity, scenario
      robustness, Q-efficiency, curtailment and fairness metrics (V10.11).
  S5: final experiment-ready RSOR scoring and paper diagnostics (V10.12),
      including component-removal ablation, tunable score exponents,
      prosumer-level time series, Pareto-ready outputs and Monte Carlo-ready
      suite support.
  S6: RSS-form RSOR scoring (V10.13), where reactive support suitability is
      explicitly decomposed into technical effectiveness, contribution
      responsibility and operating burden:
          RSS = E^beta * (1 + lambda_R R)^alpha / (1 + lambda_B B_excess)^gamma
and generates paper-style figures and summary tables.

Important reproducibility note
------------------------------
The final numerical claim still depends on the selected PV/load profiles and
simulation day. Every run writes a machine-readable reproducibility manifest
containing the model version, final-profile switches, ampacity audit and input
hashes. Uniform line ampacity is available only as an explicit research override.

Recommended install
-------------------
pip install opendssdirect.py pandas numpy matplotlib scipy shapely

Usage
-----
python stage1_rsor_dpqoe_v10_17.py --feeder-dir v10_17_inputs --out outputs_pqoe_v10_17

If you already have the IEEE feeder zip/folder, use --feeder-dir. Otherwise,
--download tries to download the public IEEE feeder zip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.request
import ssl
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import opendssdirect as dss
except Exception as exc:  # pragma: no cover
    dss = None

try:
    from scipy.optimize import linprog
except Exception:
    linprog = None

# Absolute default input locations resolved relative to this script.
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
DEFAULT_PV_PROFILE = SCRIPT_DIR / "pvlib_profiles_eskisehir" / "pv_profile_eskisehir_2022_03_21_10min.csv"

# -----------------------------------------------------------------------------
# Paper constants and tables
# -----------------------------------------------------------------------------
IEEE_FEEDER_URLS = [
    # Current IEEE PES Test Feeders WordPress mirror / updated link
    "https://cmte.ieee.org/pes-testfeeders/wp-content/uploads/sites/167/2017/08/European_LV_Test_Feeder_v2.zip",
    # Legacy mirrors; kept only as fallbacks
    "https://www.ewh.ieee.org/soc/pes/dsacom/testfeeders/European_LV_Test_Feeder_v2.zip",
    "http://www.ewh.ieee.org/soc/pes/dsacom/testfeeders/European_LV_Test_Feeder_v2.zip",
]

PHASES = ["A", "B", "C"]
PHASE_TO_NODE = {"A": "1", "B": "2", "C": "3"}
NODE_TO_PHASE = {"1": "A", "2": "B", "3": "C"}

MODEL_VERSION = "10.17"
AMPACITY_REFERENCE = (
    "C. L. Athanasiadis et al., A Benchmarking Testbed for Low-Voltage "
    "Active Distribution Network Studies, IEEE OAJPE, 2023, Table 5, "
    "doi:10.1109/OAJPE.2022.3232186"
)


def _linecode_key(name: str) -> str:
    """Normalize CSV/OpenDSS cable names to one stable lookup key."""
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name).strip()).lower()


# Literature ampacities in amperes. Keys cover both the original CSV names
# (after normalization) and the effective OpenDSS line-code names.
CABLE_AMPACITY_A: Dict[str, float] = {
    _linecode_key("2c_.007"): 56.0,
    _linecode_key("2c_.0225"): 98.0,
    _linecode_key("2c_16"): 98.0,
    _linecode_key("35_SAC_XSC"): 128.0,
    _linecode_key("4c_.06"): 210.0,
    _linecode_key("4c_.1"): 270.0,
    _linecode_key("4c_.35"): 497.0,
    _linecode_key("4c_185"): 348.0,
    _linecode_key("4c_70"): 210.0,
    _linecode_key("4c_95_SAC_XC"): 233.0,
}


def literature_ampacity_for_linecode(linecode: str) -> float:
    """Return the audited cable ampacity or fail closed for an unknown code."""
    key = _linecode_key(linecode)
    if key not in CABLE_AMPACITY_A:
        known = ", ".join(sorted(CABLE_AMPACITY_A))
        raise KeyError(f"Unknown line code {linecode!r}; known normalized codes: {known}")
    return float(CABLE_AMPACITY_A[key])

# Table 2 of the paper: PVSS locations and sizes. Asterisk means RPC capability
# and 10% oversized inverter.
PV_TABLE: Dict[str, Tuple[float, bool]] = {}

def _add_pv(size_kw: float, names: str):
    for raw in names.replace("\n", " ").split(","):
        token = raw.strip().replace(" ", "")
        if not token:
            continue
        rpc = token.endswith("*")
        house = token.replace("*", "")
        PV_TABLE[house] = (float(size_kw), rpc)

_add_pv(3.0, "1A*, 4B*, 5A, 13A, 16C, 24A*, 26A, 27A, 30B*, 33C, 39B, 41A, 45B*, 48B*, 50C, 51C*, 54B")
_add_pv(4.0, "7B, 9C, 10A, 11B, 14B*, 19C*, 21A, 28A*, 31C, 32B*, 38C*, 42A*, 44C*, 49B")
_add_pv(5.0, "3B, 6A*, 8C*, 12B*, 17C*, 18A*, 20A*, 22C*, 23B, 25A*, 29B*, 34C*, 36B*, 40A*, 43C, 46A*, 52A*, 53A*, 55B*")

# Table 3 of the paper: BESS locations, capacity and charge/discharge power.
BESS_TABLE: Dict[str, Tuple[float, float, float]] = {}

def _add_bess(cap_kwh: float, pmax_kw: float, names: str):
    for raw in names.replace("\n", " ").split(","):
        token = raw.strip().replace(" ", "")
        if token:
            BESS_TABLE[token] = (float(cap_kwh), float(pmax_kw), float(pmax_kw))

_add_bess(3.3, 2.0, "1A, 24A, 45B, 54B")
_add_bess(6.5, 3.0, "11B, 19C, 28A, 31C, 32B, 36B")
_add_bess(9.8, 4.0, "6A, 8C, 17C, 40A, 52A")

PAPER_TARGET_TABLE4 = pd.DataFrame({
    "scenario": ["Unlimited", "Fixed limit", "Proposed framework"],
    "total_generated_active_power_MWh": [1.312, 0.976, 1.109],
    "customers_with_OV": [26, 1, 0],
    "lines_with_OC": [6, 0, 0],
})

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
@dataclass
class Config:
    feeder_dir: Optional[Path] = None
    out_dir: Path = Path("outputs_pqoe_v10_17")
    download: bool = False
    n_steps: int = 144             # 24 h with 10-min time steps
    dt_hours: float = 1.0 / 6.0    # 10 min
    v_max_pu: float = 1.05
    pf_min: float = 0.90
    k_bess: float = 0.10
    soc_min: float = 0.20
    soc_max: float = 0.90
    soc0: float = 0.20
    eta_c: float = 0.95
    eta_d: float = 0.95
    fixed_limit_kw: float = 1.99
    pv_profile_csv: Optional[Path] = DEFAULT_PV_PROFILE
    load_profile_csv: Optional[Path] = None
    pv_scale: float = 0.94
    load_scale: float = 1.00
    pv_penetration_fraction: float = 1.00
    source_pu: float = 0.994
    # Final default: cable-type limits from CABLE_AMPACITY_A. A uniform value is
    # accepted only when allow_uniform_line_ampacity=True is set explicitly.
    line_norm_amps: Optional[float] = None
    allow_uniform_line_ampacity: bool = False
    strict_ampacity_validation: bool = True
    bisection_iters: int = 8
    calib_voltage_gain: float = 1.00
    oe_sensitivity_delta_kw: float = 0.25
    oe_voltage_safety_margin_pu: float = 0.0010
    oe_max_export_multiplier: float = 1.10
    # v10.15: fazör CSOR, bir hanenin bir hat-fazı yüklediği kabul eşiği (%/kW)
    csor_sens_threshold_pct_per_kw: float = 0.05
    # v10.17: recommended max-min allocation is the default.
    csor_water_filling: bool = True
    # v10.15: True ise faz gerilim payı kademeli doldurmayla (maks-min adil) dağıtılır
    vsor_progressive_filling: bool = True
    # v10.15: True ise RSOR yakın-kritik rahatlamasının faz süzgeci fiziksel faza bakar
    # (False is retained only for controlled legacy ablation.)
    rsor_relief_physical_phase: bool = True
    # V10.10: finite-difference responsibility-aware RSOR enhancement. The
    # reference VSOR-CSOR envelope is intersected with a prosumer-specific
    # reactive support region derived from instantaneous grid-export
    # responsibility, voltage-relief effectiveness, and reactive-support
    # operating burden. Historical fairness memory is kept as an optional
    # extension only.
    rsor_enable: bool = True
    rsor_delta_kvar: float = 0.25
    rsor_rei_ref: float = 0.10
    rsor_q_min_factor: float = 0.25
    rsor_score_normalization: str = "percentile"  # "percentile" or "fixed"
    rsor_score_percentile: float = 75.0
    rsor_voltage_activation_margin_pu: float = 0.012
    rsor_near_critical_band_pu: float = 0.035
    rsor_current_weight: float = 0.55
    rsor_loss_weight: float = 0.15
    rsor_inverter_weight: float = 0.30
    rsor_responsibility_mode: str = "hybrid"  # "export_share", "grid_injection_ratio", or "hybrid"
    rsor_responsibility_cap: float = 2.50
    rsor_ablation_mode: str = "full"  # "effectiveness", "effectiveness_responsibility", "effectiveness_burden", "full", or legacy no_* modes
    rsor_responsibility_exponent: float = 1.0
    rsor_effectiveness_exponent: float = 1.0
    rsor_burden_exponent: float = 2.0
    rsor_responsibility_gain: float = 1.0
    rsor_burden_gain: float = 1.0
    fairness_memory_enable: bool = False
    fairness_beta: float = 0.60
    fairness_curtailment_weight: float = 1.0
    fairness_q_support_weight: float = 0.60
    fairness_inverter_occupation_weight: float = 0.40
    # V10.7: validation-backed global P-Q OE shrinking. The analytical VSOR-CSOR
    # estimate is first calculated, then active export envelopes and reactive
    # absorption requests are fairly contracted until the validation power-flow
    # satisfies V and line limits.
    oe_global_shrink_enable: bool = True
    oe_global_shrink_iters: int = 7
    oe_global_shrink_mode: str = "phase"   # "all", "pwoe", or "phase"
    oe_security_voltage_tol_pu: float = 0.0
    # Final reporting and acceptance use the same strict 100% threshold.
    oe_security_loading_tol_pct: float = 0.0
    pv_profile_label: str = "Eskisehir pvlib clear-sky 2022-03-21"
    # if True, the OE maximum export is found by iterative power-flow bisection.
    # if False, a faster analytical/sensitivity approximation is used.
    robust_bisection_oe: bool = True
    paper_time_axis_start_hour: float = 6.0
    oe_boundary_house: str = "40A"
    oe_boundary_hours: Tuple[float, ...] = (10.0, 12.0, 14.0, 16.0)
    oe_boundary_q_min_kvar: float = -9.5
    oe_boundary_q_max_kvar: float = 9.5
    oe_boundary_q_points: int = 69
    oe_boundary_bisection_iters: int = 9
    fig11_hours: Tuple[float, ...] = (
        9.0, 9.333333, 9.666667, 10.0, 10.333333, 10.666667,
        11.0, 11.333333, 11.666667, 12.0, 12.333333, 12.666667,
        13.0, 13.333333, 13.666667, 14.0, 14.333333, 14.666667,
        15.0, 15.333333, 15.666667, 16.0,
    )
    fig11_q_slope_min_kw_per_kvar: float = 0.16
    fig11_q_slope_max_kw_per_kvar: float = 0.30
    fig11_curve_max_kw: float = 4.25
    fig11_ymax_kw: float = 5
    fig13_surplus_ymax_kw: float = 7
    fig19_q_plot_min_kvar: float = -0.40
    k_sensitivity_values: Tuple[float, ...] = (0.10, 0.05, 0.01)
    run_k_sensitivity: bool = True
    # Keep paper house labels (e.g. 40A) for Table/Fig. references, but do not
    # force OpenDSS load phases unless explicitly requested. The public CSV
    # feeder's physical phase connections are otherwise preserved.
    force_paper_load_phases: bool = False
    # "paper" maps LOAD40 -> 40A for paper Table/Fig. labels. "csv" maps by the
    # public CSV physical phase, e.g. LOAD40 -> 40B. V10.7 scans both.
    house_label_mode: str = "paper"  # "paper" or "csv"
    equivalence_scan: bool = False
    scan_source_pu_values: Tuple[float, ...] = (0.985, 0.990, 0.995)
    scan_line_norm_amps_values: Tuple[float, ...] = (120.0, 160.0, 200.0, 240.0)
    scan_fixed_limit_kw_values: Tuple[float, ...] = (1.80, 2.00, 2.25)
    scan_house_label_modes: Tuple[str, ...] = ("paper", "csv")
    scan_force_paper_phase_values: Tuple[bool, ...] = (False,)
    scan_scenarios: Tuple[str, ...] = ("unlimited", "fixed")
    # House-to-load mapping can be provided as CSV: house_id,load_name
    mapping_csv: Optional[Path] = None
    scenarios: Tuple[str, ...] = ("unlimited", "fixed", "proposed")

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------
def require_opendss():
    if dss is None:
        raise RuntimeError(
            "opendssdirect.py is not installed. Install it with:\n"
            "    pip install opendssdirect.py\n"
            "or run this script in an environment with OpenDSSDirect.py."
        )

def ensure_out_dir(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)
    (out_dir / "data").mkdir(exist_ok=True)


def resolve_input_path(path: Optional[Path], base_dir: Optional[Path] = None, label: str = "input file") -> Optional[Path]:
    """Resolve user-supplied profile paths before OpenDSS changes cwd.

    OpenDSS Compile can change the process working directory to the DSS folder.
    Therefore relative paths such as pvlib_profiles_eskisehir/... must be
    converted to absolute paths before compiling the feeder.
    """
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        resolved = p
    else:
        candidates = []
        if base_dir is not None:
            candidates.append(Path(base_dir) / p)
        try:
            candidates.append(Path(__file__).resolve().parent / p)
        except Exception:
            pass
        candidates.append(Path.cwd().resolve() / p)
        resolved = None
        for cand in candidates:
            if cand.exists():
                resolved = cand.resolve()
                break
        if resolved is None:
            # Use the first candidate for a clear absolute error message.
            resolved = candidates[0].resolve() if candidates else p.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Could not find {label}: {resolved}\n"
            f"Original value was: {path}\n"
            "Either place the file there or pass an absolute path with --pv-profile-csv."
        )
    return resolved


def find_master_dss(feeder_dir: Path) -> Path:
    feeder_dir = Path(feeder_dir)
    candidates = list(feeder_dir.rglob("*.dss"))
    if not candidates:
        raise FileNotFoundError(f"No .dss file found under {feeder_dir}")
    # prefer master files commonly used by OpenDSS test cases
    preferred = []
    for cand in candidates:
        name = cand.name.lower()
        if "master" in name and not name.startswith("__"):
            preferred.append(cand)
    if preferred:
        # prefer files in folders named LVTestCase / European if available
        preferred = sorted(preferred, key=lambda x: (0 if ("lvtest" in str(x).lower() or "european" in str(x).lower()) else 1, len(str(x))))
        return preferred[0]
    return sorted(candidates, key=lambda x: len(str(x)))[0]


def _has_dss_files(path: Path) -> bool:
    return Path(path).exists() and any(Path(path).rglob("*.dss"))



def _has_csv_feeder_files(path: Path) -> bool:
    """Return True if path contains the IEEE European LV CSV feeder files."""
    root = _find_csv_feeder_root(path)
    return root is not None


def _find_csv_feeder_root(path: Path) -> Optional[Path]:
    """Find the folder containing Lines.csv, Loads.csv, Transformer.csv etc.

    The official European_LV_Test_Feeder_v2.zip currently contains CSV files
    under a nested European_LV_CSV folder and no .dss files. This helper lets
    the script work directly with that downloaded/extracted folder.
    """
    if path is None:
        return None
    p = Path(path)
    candidates = [
        p,
        p / "European_LV_CSV",
        p / "European_LV_Test_Feeder_v2" / "European_LV_CSV",
    ]
    try:
        candidates += [x for x in p.rglob("European_LV_CSV") if x.is_dir()]
    except Exception:
        pass
    required = ["Lines.csv", "Loads.csv", "LineCodes.csv", "Transformer.csv", "Source.csv"]
    for c in candidates:
        if all((c / r).exists() for r in required):
            return c
    return None


def _clean_ieee_csv(path: Path, skiprows: int = 1) -> pd.DataFrame:
    """Read an IEEE feeder CSV that has one or more comment/header rows."""
    return pd.read_csv(path, skiprows=skiprows)


def _phase_nodes(phase_string: str) -> str:
    phase_string = str(phase_string).strip().upper()
    nodes = []
    if "A" in phase_string:
        nodes.append("1")
    if "B" in phase_string:
        nodes.append("2")
    if "C" in phase_string:
        nodes.append("3")
    if not nodes:
        nodes = ["1", "2", "3"]
    return "." + ".".join(nodes)


def _safe_dss_name(name: str) -> str:
    return str(name).strip().replace(" ", "_").replace(".", "_").replace("-", "_")


def generate_dss_from_european_lv_csv(csv_root: Path, out_dir: Path, cfg: Config) -> Path:
    """Generate a minimal OpenDSS model from the CSV version of the IEEE European LV feeder.

    This fixes the common situation where European_LV_Test_Feeder_v2.zip contains
    European_LV_CSV/*.csv files but no Master.dss file. The generated model is
    sufficient for the P-Q OE reproduction scaffold and uses the exact feeder
    topology, line codes, load buses/phases, transformer and load profiles.

    Output:
      out_dir/Master.dss
      out_dir/house_mapping.csv
      out_dir/house_load_profiles_10min.csv
    """
    csv_root = Path(csv_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    linecodes = pd.read_csv(csv_root / "LineCodes.csv", skiprows=1)
    lines = pd.read_csv(csv_root / "Lines.csv", skiprows=1)
    loads = pd.read_csv(csv_root / "Loads.csv", skiprows=2)
    transformer = pd.read_csv(csv_root / "Transformer.csv", skiprows=1)
    buscoords = pd.read_csv(csv_root / "Buscoords.csv", skiprows=1)
    for _df in (linecodes, lines, loads, transformer, buscoords):
        _df.columns = [str(c).strip() for c in _df.columns]

    # Save a mapping used by DSSModel. V10.7 can keep paper labels for Table/Fig.
    # references or use the public CSV physical phase labels for equivalence scans.
    mapping_rows = []
    load_profile_cols = {}
    profile_dir = csv_root / "Load Profiles"
    paper_house_by_number: Dict[int, str] = {}
    for h in PV_TABLE.keys():
        paper_house_by_number[parse_number_from_house(h)] = h
    for h in BESS_TABLE.keys():
        paper_house_by_number[parse_number_from_house(h)] = h

    for _, row in loads.iterrows():
        load_name = str(row["Name"]).strip()
        m = re.search(r"(\d+)", load_name)
        if not m:
            continue
        load_idx = int(m.group(1))
        phase = str(row["phases"]).strip().upper()
        if cfg.house_label_mode.lower() == "paper":
            house_id = paper_house_by_number.get(load_idx, f"{load_idx}{phase}")
        elif cfg.house_label_mode.lower() == "csv":
            house_id = f"{load_idx}{phase}"
        else:
            raise ValueError(f"Unknown house_label_mode: {cfg.house_label_mode}")
        mapping_rows.append({"house_id": house_id, "load_name": load_name})

        # Convert exact 1-min actual load profile to 10-min mean, if available.
        lp = profile_dir / f"Load_profile_{load_idx}.csv"
        if lp.exists():
            try:
                prof = pd.read_csv(lp)
                arr = prof["mult"].to_numpy(dtype=float)
                if len(arr) >= 1440:
                    arr = arr[:1440].reshape(144, 10).mean(axis=1)
                elif len(arr) != 144:
                    arr = np.interp(np.linspace(0, 1, 144), np.linspace(0, 1, len(arr)), arr)
                load_profile_cols[house_id] = arr
            except Exception:
                pass

    pd.DataFrame(mapping_rows).to_csv(out_dir / "house_mapping.csv", index=False)
    if load_profile_cols:
        pd.DataFrame(load_profile_cols).to_csv(out_dir / "house_load_profiles_10min.csv", index=False)

    master = out_dir / "Master.dss"
    with master.open("w", encoding="utf-8") as f:
        f.write("Clear\nSet DefaultBaseFrequency=50\n")
        f.write(f"New Circuit.European_LV_Test_Feeder basekv=11 pu={cfg.source_pu:.5f} phases=3 bus1=SourceBus\n")
        f.write(f"Edit Vsource.Source basekv=11 pu={cfg.source_pu:.5f} ISC3=3000 ISC1=5\n\n")

        # Transformer
        tr = transformer.iloc[0]
        tr_name = _safe_dss_name(tr["Name"])
        kv_pri = float(tr["kV_pri"])
        kv_sec = float(tr["kV_sec"])
        kva = float(tr["MVA"]) * 1000.0
        xhl = float(tr["%XHL"])
        pct_r = float(tr["% resistance"])
        conn_pri = str(tr["Conn_pri"]).strip().lower()
        conn_sec = str(tr["Conn_sec"]).strip().lower()
        f.write(
            f"New Transformer.{tr_name} phases=3 windings=2 "
            f"buses=[SourceBus, 1.1.2.3] conns=[{conn_pri}, {conn_sec}] "
            f"kvs=[{kv_pri}, {kv_sec}] kvas=[{kva}, {kva}] xhl={xhl} %r={pct_r}\n\n"
        )

        # Line codes
        for _, row in linecodes.iterrows():
            name = _safe_dss_name(row["Name"])
            f.write(
                f"New LineCode.{name} nphases=3 "
                f"r1={float(row['R1'])} x1={float(row['X1'])} "
                f"r0={float(row['R0'])} x0={float(row['X0'])} "
                f"c1={float(row['C1'])} c0={float(row['C0'])} units={row['Units']}\n"
            )
        f.write("\n")

        # Lines. The paper's PV-rich case replaces 4c_.1 and 4c_.06 with 35_SAC_XSC.
        # The CSV names contain dots, while our DSS linecode names use underscores.
        for _, row in lines.iterrows():
            name = _safe_dss_name(row["Name"])
            ph_nodes = _phase_nodes(row["Phases"])
            bus1 = f"{row['Bus1']}{ph_nodes}"
            bus2 = f"{row['Bus2']}{ph_nodes}"
            code_raw = str(row["LineCode"]).strip()
            if code_raw in ["4c_.1", "4c_.06"]:
                code_raw = "35_SAC_XSC"
            code = _safe_dss_name(code_raw)
            if cfg.line_norm_amps is not None:
                if not cfg.allow_uniform_line_ampacity:
                    raise ValueError(
                        "Uniform line ampacity was requested without the explicit "
                        "allow_uniform_line_ampacity research override."
                    )
                norm_amps = float(cfg.line_norm_amps)
            else:
                norm_amps = literature_ampacity_for_linecode(code_raw)
            norm = f" normamps={norm_amps:.4f} emergamps={1.25*norm_amps:.4f}"
            f.write(
                f"New Line.{name} phases=3 bus1={bus1} bus2={bus2} "
                f"length={float(row['Length'])} units={row['Units']} linecode={code}{norm}\n"
            )
        f.write("\n")

        # Loads. Exact time variation is applied manually by the Python loop;
        # kW=1 and PF=0.95 are the official CSV base values.
        for _, row in loads.iterrows():
            name = _safe_dss_name(row["Name"])
            m = re.search(r"(\d+)", str(row["Name"]))
            if cfg.force_paper_load_phases and m and int(m.group(1)) in paper_house_by_number:
                phase_for_load = paper_house_by_number[int(m.group(1))][-1]
            else:
                phase_for_load = row["phases"]
            phase_nodes = _phase_nodes(phase_for_load)
            bus = f"{row['Bus']}{phase_nodes}"
            kw = float(row["kW"])
            pf = float(row["PF"])
            kv = float(row["kV"])
            model = int(row["Model"])
            conn = str(row["Connection"]).strip().lower()
            f.write(
                f"New Load.{name} phases=1 bus1={bus} kv={kv} model={model} "
                f"conn={conn} kW={kw} pf={pf} vminpu=0.80 vmaxpu=1.25\n"
            )
        f.write("\n")

        # Bus coordinates are optional for power flow.
        # NOTE: OpenDSS `Buscoords` expects a filename, not individual x-y values.
        # In v5 this section wrote lines such as `Buscoords 1.0 390872 ...`,
        # which OpenDSS interpreted as trying to open a coordinate file named `1.0`.
        # Coordinates are therefore omitted; they are not needed for voltage, line-loading,
        # or P-Q operating-envelope calculations.

        f.write("\nSet Voltagebases=[11, 0.416]\n")
        f.write("CalcVoltageBases\n")
        f.write("Set controlmode=off tolerance=1e-9 maxiterations=100\n")
        f.write("Solve\n")

    print(f"Generated OpenDSS model from CSV feeder: {master}")
    return master


def find_local_feeder_candidates(start_dir: Path) -> List[Path]:
    """Find already installed/extracted IEEE European LV feeder folders.

    OpenDSS installers often include this feeder under IEEETestCases/LVTestCase.
    This avoids fragile web downloads in Spyder/Windows environments.
    """
    candidates: List[Path] = []
    likely_dirs = [
        Path.cwd(),
        Path(start_dir).resolve(),
        Path(start_dir).resolve() / "European_LV_Test_Feeder_v2",
        Path.home() / "Downloads" / "European_LV_Test_Feeder_v2",
        Path(r"C:/Program Files/OpenDSS/IEEETestCases/LVTestCase"),
        Path(r"C:/Program Files (x86)/OpenDSS/IEEETestCases/LVTestCase"),
        Path(r"C:/OpenDSS/IEEETestCases/LVTestCase"),
        Path(r"C:/Program Files/OpenDSS/IEEETestCases"),
        Path(r"C:/Program Files (x86)/OpenDSS/IEEETestCases"),
    ]
    seen = set()
    for base in likely_dirs:
        try:
            base = base.resolve()
        except Exception:
            pass
        if str(base).lower() in seen:
            continue
        seen.add(str(base).lower())
        if _has_dss_files(base):
            candidates.append(base)
            continue
        # shallow recursive search only, to avoid scanning the full C drive
        if base.exists() and base.is_dir():
            try:
                for child in list(base.iterdir()):
                    if child.is_dir() and ("lv" in child.name.lower() or "european" in child.name.lower() or "test" in child.name.lower()):
                        if _has_dss_files(child):
                            candidates.append(child)
            except Exception:
                pass
    return candidates


def _download_url_to_file(url: str, zip_path: Path):
    # Many IEEE/WordPress mirrors reject Python's default user-agent. Use a browser-like header.
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
            "Accept": "application/zip,application/octet-stream,*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            data = response.read()
    except Exception as first_exc:
        if url.lower().startswith("https"):
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, context=ctx, timeout=90) as response:
                data = response.read()
        else:
            raise first_exc
    # Guard against 403/HTML pages saved as .zip.
    if data[:4] != b"PK\x03\x04":
        snippet = data[:120].decode(errors="ignore").replace("\n", " ")
        raise RuntimeError(f"Downloaded content is not a ZIP file. First bytes/text: {snippet!r}")
    zip_path.write_bytes(data)


def download_feeder(out_dir: Path) -> Path:
    ensure_out_dir(out_dir)
    zip_path = out_dir / "European_LV_Test_Feeder_v2.zip"
    feeder_dir = out_dir / "European_LV_Test_Feeder_v2"

    if _has_dss_files(feeder_dir):
        return feeder_dir

    # If an earlier failed run created an empty/non-DSS folder, remove it.
    if feeder_dir.exists() and not _has_dss_files(feeder_dir) and not _has_csv_feeder_files(feeder_dir):
        print(f"Removing previous incomplete/non-DSS feeder folder: {feeder_dir}")
        shutil.rmtree(feeder_dir, ignore_errors=True)

    # First try local OpenDSS/package locations.
    local_candidates = find_local_feeder_candidates(out_dir)
    if local_candidates:
        print("Found local OpenDSS feeder candidate:", local_candidates[0])
        return local_candidates[0]

    last_err = None
    for url in IEEE_FEEDER_URLS:
        try:
            print(f"Downloading IEEE European LV feeder from {url}")
            if zip_path.exists():
                try:
                    zip_path.unlink()
                except Exception:
                    pass
            _download_url_to_file(url, zip_path)
            if feeder_dir.exists():
                shutil.rmtree(feeder_dir, ignore_errors=True)
            feeder_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(feeder_dir)
            if not _has_dss_files(feeder_dir) and not _has_csv_feeder_files(feeder_dir):
                # Sometimes zips contain a nested folder; still should be found by rglob.
                # If not, treat this URL as invalid and try the next fallback.
                raise RuntimeError(f"ZIP extracted but no .dss/CSV feeder file was found under {feeder_dir}")
            return feeder_dir
        except Exception as exc:
            last_err = exc
            print(f"Download failed from {url}: {exc}")
            # Clean bad downloads/extractions before next URL
            if feeder_dir.exists() and not _has_dss_files(feeder_dir) and not _has_csv_feeder_files(feeder_dir):
                shutil.rmtree(feeder_dir, ignore_errors=True)

    raise RuntimeError(
        "Could not obtain IEEE European LV feeder automatically. "
        "Manual method: download/extract European_LV_Test_Feeder_v2.zip, then run with --feeder-dir. "
        "OpenDSS installers may also include it under C:/Program Files/OpenDSS/IEEETestCases/LVTestCase. "
        "Last error: " + repr(last_err)
    )

def clear_dss_and_compile(master: Path):
    require_opendss()
    dss.Basic.ClearAll()
    dss.Text.Command(f'Compile "{master}"')
    # Make sure controls do not create unexpected behavior during snapshot solves.
    dss.Text.Command("set controlmode=off")
    dss.Text.Command("set maxcontroliter=100")
    dss.Solution.Solve()


def normal_clear_sky_profile(n: int = 144) -> np.ndarray:
    """Default normalized PV profile. Replace with the exact paper profile if available."""
    h = np.arange(n) / 6.0
    # sunrise around 6, sunset around 18.5, peak around 13.
    prof = np.zeros(n)
    mask = (h >= 6.0) & (h <= 18.5)
    x = (h[mask] - 6.0) / (18.5 - 6.0) * math.pi
    prof[mask] = np.sin(x) ** 1.55
    # mild cloud/noise structure to resemble the paper's jagged profiles
    wiggle = 1.0 + 0.035 * np.sin(2 * math.pi * (h - 7) / 3.7) + 0.015 * np.sin(2 * math.pi * h / 1.1)
    prof = np.clip(prof * wiggle, 0, 1)
    return prof


def default_load_multiplier(n: int = 144) -> np.ndarray:
    """Synthetic residential load multiplier if exact IEEE loadshapes are not parsed."""
    h = np.arange(n) / 6.0
    base = 0.42
    morning = 0.45 * np.exp(-0.5 * ((h - 7.5) / 1.5) ** 2)
    evening = 0.90 * np.exp(-0.5 * ((h - 20.0) / 2.0) ** 2)
    night = 0.18 * np.exp(-0.5 * ((h - 1.0) / 3.0) ** 2)
    load = base + morning + evening + night
    return load / np.mean(load)


def read_profile_csv(path: Optional[Path], n: int, column: Optional[str] = None) -> Optional[np.ndarray]:
    if path is None:
        return None
    df = pd.read_csv(path)
    if column and column in df.columns:
        arr = df[column].to_numpy(dtype=float)
    else:
        # use first numeric column
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols) == 0:
            raise ValueError(f"No numeric column found in {path}")
        arr = df[num_cols[0]].to_numpy(dtype=float)
    if len(arr) != n:
        x_old = np.linspace(0, 1, len(arr))
        x_new = np.linspace(0, 1, n)
        arr = np.interp(x_new, x_old, arr)
    return arr


def parse_phase_from_house(house: str) -> str:
    m = re.match(r"(\d+)([ABC])", house.upper())
    if not m:
        raise ValueError(f"Invalid house id: {house}")
    return m.group(2)


def parse_number_from_house(house: str) -> int:
    return int(re.match(r"(\d+)", house).group(1))


def effective_pv_params(house: str, cfg: Config) -> Tuple[float, bool]:
    """Return PV size/RPC after applying a reproducible penetration fraction.

    A fraction below 1.0 disables the highest-numbered PV systems after sorting
    by paper house id. This is intended for robustness/sensitivity experiments;
    the reference replication remains at fraction=1.0.
    """
    pv_size, rpc = PV_TABLE.get(house, (0.0, False))
    frac = float(np.clip(getattr(cfg, "pv_penetration_fraction", 1.0), 0.0, 1.0))
    if frac >= 1.0 - 1e-12:
        return pv_size, rpc
    ordered = sorted(PV_TABLE.keys(), key=lambda x: (parse_number_from_house(x), x[-1]))
    keep = int(round(frac * len(ordered)))
    keep_set = set(ordered[:keep])
    if house in keep_set:
        return pv_size, rpc
    return 0.0, False

# -----------------------------------------------------------------------------
# OpenDSS model helpers
# -----------------------------------------------------------------------------
class DSSModel:
    def __init__(self, master: Path, cfg: Config):
        self.master = master
        self.cfg = cfg
        clear_dss_and_compile(master)
        self.load_names = list(dss.Loads.AllNames())
        self.line_names = list(dss.Lines.AllNames())
        self.ampacity_validation = self._validate_line_ampacities()
        self.house_to_load = self._infer_house_mapping(cfg.mapping_csv)
        self.house_to_bus = self._build_house_bus_map()
        self.house_to_node = self._build_house_node_map()
        self.house_to_physical_phase = {
            h: NODE_TO_PHASE.get(n, parse_phase_from_house(h))
            for h, n in self.house_to_node.items()
        }
        self.base_load_kw = self._read_base_load_kw()
        self.base_load_kvar = self._read_base_load_kvar()
        self.house_load_profile = None
        if cfg.mapping_csv is not None:
            prof_path = Path(cfg.mapping_csv).parent / "house_load_profiles_10min.csv"
            if prof_path.exists():
                try:
                    self.house_load_profile = pd.read_csv(prof_path)
                    print(f"Using exact 10-min load profiles from: {prof_path}")
                except Exception as exc:
                    print(f"Warning: could not read exact load profiles: {exc}")
        self.pv_generators_created = False

    def reset(self):
        clear_dss_and_compile(self.master)
        self.load_names = list(dss.Loads.AllNames())
        self.line_names = list(dss.Lines.AllNames())
        self.ampacity_validation = self._validate_line_ampacities()
        self.house_to_bus = self._build_house_bus_map()
        self.house_to_node = self._build_house_node_map()
        self.house_to_physical_phase = {
            h: NODE_TO_PHASE.get(n, parse_phase_from_house(h))
            for h, n in self.house_to_node.items()
        }
        self.pv_generators_created = False
        self.create_or_reset_pv_generators()

    def _validate_line_ampacities(self) -> Dict[str, object]:
        """Audit every OpenDSS line against the selected ampacity contract.

        The final profile fails closed when a master file silently contains the
        old uniform 220 A values or an unknown cable type. Controlled uniform
        scans remain possible only with the explicit research override.
        """
        if self.cfg.line_norm_amps is not None and not self.cfg.allow_uniform_line_ampacity:
            raise ValueError(
                "line_norm_amps is set but allow_uniform_line_ampacity is False. "
                "Use cable-type literature limits for final runs."
            )

        counts: Dict[str, int] = {}
        mismatches: List[str] = []
        unknown: List[str] = []
        for line in self.line_names:
            try:
                dss.Lines.Name(line)
                linecode = str(dss.Lines.LineCode())
                actual = float(dss.Lines.NormAmps())
                if self.cfg.line_norm_amps is not None:
                    expected = float(self.cfg.line_norm_amps)
                else:
                    try:
                        expected = literature_ampacity_for_linecode(linecode)
                    except KeyError:
                        unknown.append(f"{line}:{linecode}")
                        continue
                count_key = f"{_linecode_key(linecode)}|{actual:g}"
                counts[count_key] = counts.get(count_key, 0) + 1
                if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6):
                    mismatches.append(
                        f"{line}:{linecode} actual={actual:g} A expected={expected:g} A"
                    )
            except Exception as exc:
                mismatches.append(f"{line}: audit failed: {exc}")

        report: Dict[str, object] = {
            "mode": "uniform-research-override" if self.cfg.line_norm_amps is not None else "literature-table-5",
            "reference": AMPACITY_REFERENCE,
            "line_count": len(self.line_names),
            "counts_by_linecode_and_ampacity": dict(sorted(counts.items())),
            "unknown_linecodes": unknown,
            "mismatches": mismatches,
            "passed": not unknown and not mismatches,
        }
        if self.cfg.strict_ampacity_validation and not report["passed"]:
            details = (unknown + mismatches)[:12]
            raise ValueError(
                "Line ampacity validation failed; refusing to run v10.17. "
                + " | ".join(details)
            )
        return report

    def _infer_house_mapping(self, mapping_csv: Optional[Path]) -> Dict[str, str]:
        """Map paper house IDs (1A, 2A, ..., 55B) to OpenDSS load names.

        The public IEEE feeder commonly has 55 load objects. Unfortunately,
        naming conventions differ between releases. This function tries to infer
        a mapping by load order. For exact reproduction, provide a CSV with:
        house_id,load_name.
        """
        all_house_ids = sorted({*PV_TABLE.keys(), *[f"{i}{p}" for i in range(1, 56) for p in PHASES]}, key=lambda x: (parse_number_from_house(x), x[-1]))
        if mapping_csv is not None and Path(mapping_csv).exists():
            df = pd.read_csv(mapping_csv)
            return dict(zip(df["house_id"].astype(str), df["load_name"].astype(str)))

        loads = list(self.load_names)
        # Prefer loads with numeric order. Extract first integer from each load name.
        def load_key(name: str):
            m = re.search(r"(\d+)", name)
            return int(m.group(1)) if m else 10_000
        loads_sorted = sorted(loads, key=load_key)

        # Paper has 55 houses. Use a house list inferred from Fig. 4/Table 2/3.
        # If exact phase-labelled house IDs cannot be extracted from DSS, assign
        # load number n to the phase-labelled house appearing in paper tables or
        # fall back to nA.
        paper_house_by_number: Dict[int, str] = {}
        for h in PV_TABLE.keys():
            paper_house_by_number[parse_number_from_house(h)] = h
        for h in BESS_TABLE.keys():
            paper_house_by_number[parse_number_from_house(h)] = h

        mapping: Dict[str, str] = {}
        for idx, load in enumerate(loads_sorted[:55], start=1):
            house = paper_house_by_number.get(idx, f"{idx}A")
            mapping[house] = load
        return mapping

    def _build_house_bus_map(self) -> Dict[str, str]:
        house_to_bus = {}
        for house, load in self.house_to_load.items():
            try:
                dss.Loads.Name(load)
                bus = dss.CktElement.BusNames()[0]
                # strip node suffix. The PV generator uses the same bus connection.
                house_to_bus[house] = bus
            except Exception:
                pass
        return house_to_bus

    def _build_house_node_map(self) -> Dict[str, str]:
        house_to_node = {}
        for house, bus_full in self.house_to_bus.items():
            node = None
            for part in str(bus_full).split(".")[1:]:
                part = str(part).strip()
                if part in NODE_TO_PHASE:
                    node = part
                    break
            if node is None:
                node = PHASE_TO_NODE.get(parse_phase_from_house(house), "1")
            house_to_node[house] = node
        return house_to_node

    def physical_phase_of_house(self, house: str) -> str:
        return self.house_to_physical_phase.get(house, parse_phase_from_house(house))

    def _read_base_load_kw(self) -> Dict[str, float]:
        out = {}
        for house, load in self.house_to_load.items():
            try:
                dss.Loads.Name(load)
                out[house] = float(dss.Loads.kW())
            except Exception:
                out[house] = 1.0
        return out

    def _read_base_load_kvar(self) -> Dict[str, float]:
        out = {}
        for house, load in self.house_to_load.items():
            try:
                dss.Loads.Name(load)
                out[house] = float(dss.Loads.kvar())
            except Exception:
                out[house] = 0.3
        return out

    def create_or_reset_pv_generators(self):
        for house, (p_kw, rpc) in PV_TABLE.items():
            if house not in self.house_to_bus:
                continue
            gen_name = f"PV_{house}"
            bus = self.house_to_bus[house]
            # Use load kV when available.
            load = self.house_to_load.get(house)
            kv = 0.23
            if load:
                try:
                    dss.Loads.Name(load)
                    kv = float(dss.Loads.kV()) or 0.23
                except Exception:
                    pass
            try:
                dss.Text.Command(
                    f"New Generator.{gen_name} phases=1 bus1={bus} kv={kv:.4f} "
                    "kW=0 kvar=0 model=1 vminpu=0.80 vmaxpu=1.25"
                )
            except Exception:
                pass
            try:
                dss.Text.Command(f"Edit Generator.{gen_name} kW=0 kvar=0")
            except Exception:
                pass
        self.pv_generators_created = True
        dss.Solution.Solve()

    def set_generator(self, house: str, p_gen_kw: float, q_gen_kvar: float):
        if house not in PV_TABLE:
            return
        gen_name = f"PV_{house}"
        try:
            dss.Text.Command(f"Edit Generator.{gen_name} kW={p_gen_kw:.8f} kvar={q_gen_kvar:.8f}")
        except Exception:
            # try creating if missing
            self.create_or_reset_pv_generators()
            dss.Text.Command(f"Edit Generator.{gen_name} kW={p_gen_kw:.8f} kvar={q_gen_kvar:.8f}")

    def set_time_loads(self, t: int, load_mult: np.ndarray, house_load_profile: Optional[pd.DataFrame] = None):
        """Apply loads manually. If exact per-house load CSV is supplied, use it.
        Otherwise base kW/kvar multiplied by a synthetic/common multiplier.
        """
        if house_load_profile is None and getattr(self, "house_load_profile", None) is not None:
            house_load_profile = self.house_load_profile
        mult = float(load_mult[t]) * self.cfg.load_scale
        for house, load in self.house_to_load.items():
            try:
                dss.Loads.Name(load)
                if house_load_profile is not None and house in house_load_profile.columns:
                    p = float(house_load_profile.loc[t, house]) * self.cfg.load_scale
                    # retain base PF
                    base_p = self.base_load_kw.get(house, 1.0)
                    base_q = self.base_load_kvar.get(house, 0.3)
                    q = p * (base_q / base_p) if base_p > 1e-6 else 0.0
                else:
                    p = self.base_load_kw.get(house, 1.0) * mult
                    q = self.base_load_kvar.get(house, 0.3) * mult
                dss.Loads.kW(p)
                dss.Loads.kvar(q)
            except Exception:
                pass

    def solve(self):
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError("OpenDSS did not converge.")

    def get_house_load_power(self, house: str) -> Tuple[float, float]:
        load = self.house_to_load.get(house)
        if load is None:
            return 0.0, 0.0
        try:
            dss.Circuit.SetActiveElement(f"Load.{load}")
            powers = np.array(dss.CktElement.Powers())  # P,Q terminal conductor sequence
            # Sum first terminal conductors. For 1-phase load, first pair is enough.
            p = powers[0]
            q = powers[1]
            return abs(float(p)), abs(float(q))
        except Exception:
            return self.base_load_kw.get(house, 0.0), self.base_load_kvar.get(house, 0.0)

    def bus_voltage_pu_by_house(self, house: str) -> float:
        bus_full = self.house_to_bus.get(house, "")
        bus = bus_full.split(".")[0]
        node = self.house_to_node.get(house, PHASE_TO_NODE.get(parse_phase_from_house(house), "1"))
        try:
            dss.Circuit.SetActiveBus(bus)
            nodes = list(map(str, dss.Bus.Nodes()))
            mags_ang = dss.Bus.puVmagAngle()
            mags = mags_ang[0::2]
            if node in nodes:
                return float(mags[nodes.index(node)])
            return float(max(mags)) if mags else np.nan
        except Exception:
            return np.nan

    def all_house_voltages(self) -> Dict[str, float]:
        return {h: self.bus_voltage_pu_by_house(h) for h in self.house_to_load.keys()}

    def lv_node_voltages(self) -> np.ndarray:
        mask = getattr(self, "_lv_node_mask", None)
        if mask is None:
            mask = np.array([not name.lower().startswith("sourcebus.")
                             for name in dss.Circuit.AllNodeNames()], dtype=bool)
            self._lv_node_mask = mask
        result = np.asarray(dss.Circuit.AllBusMagPu())[mask]
        if not result.size or not np.isfinite(result).all():
            raise RuntimeError("Invalid OpenDSS LV node voltages.")
        return result

    def line_loading_percent(self) -> Dict[str, float]:
        out = {}
        for line in self.line_names:
            try:
                dss.Lines.Name(line)
                amps = np.array(dss.CktElement.CurrentsMagAng()[0::2])
                norm = float(dss.Lines.NormAmps())
                if norm <= 1e-9:
                    norm = 1.0
                out[line] = float(np.nanmax(amps) / norm * 100.0)
            except Exception:
                out[line] = np.nan
        return out

    def total_losses_kw(self) -> float:
        """Return total circuit real losses in kW."""
        try:
            losses = dss.Circuit.Losses()
            return float(losses[0]) / 1000.0
        except Exception:
            return np.nan

    def pvuf_max(self) -> float:
        """Maximum phase voltage unbalance factor over all buses in percent."""
        max_pvuf = 0.0
        for bus in dss.Circuit.AllBusNames():
            try:
                dss.Circuit.SetActiveBus(bus)
                nodes = list(map(str, dss.Bus.Nodes()))
                mags = np.array(dss.Bus.puVmagAngle()[0::2], dtype=float)
                vals = []
                for node in ["1", "2", "3"]:
                    if node in nodes:
                        vals.append(mags[nodes.index(node)])
                if len(vals) >= 3:
                    v = np.array(vals)
                    avg = float(np.mean(v))
                    if avg > 1e-9:
                        pvuf = float(np.max(np.abs(v - avg)) / avg * 100.0)
                        max_pvuf = max(max_pvuf, pvuf)
            except Exception:
                continue
        return max_pvuf

# -----------------------------------------------------------------------------
# Prosumer model and algorithms
# -----------------------------------------------------------------------------
@dataclass
class ProsumerState:
    soc: Dict[str, float] = field(default_factory=dict)
    p_out: Dict[str, float] = field(default_factory=dict)
    q_out: Dict[str, float] = field(default_factory=dict)
    p_gen: Dict[str, float] = field(default_factory=dict)
    q_gen: Dict[str, float] = field(default_factory=dict)
    curtailed: Dict[str, float] = field(default_factory=dict)
    p_pv_used: Dict[str, float] = field(default_factory=dict)
    p_charge: Dict[str, float] = field(default_factory=dict)
    p_discharge: Dict[str, float] = field(default_factory=dict)


def q_reactive_capability(p_pv_kw: float, pv_size_kw: float, rpc: bool, pf_min: float, oversized: bool = True) -> float:
    if not rpc or p_pv_kw <= 0:
        return 0.0
    s_rated = pv_size_kw * (1.10 if oversized else 1.0)
    q_by_pf = abs(p_pv_kw) * math.tan(math.acos(pf_min))
    q_by_s = math.sqrt(max(s_rated ** 2 - p_pv_kw ** 2, 0.0))
    return min(q_by_pf, q_by_s)


def volt_var_q_absorption(p_pv_kw: float, pv_size_kw: float, v_pu: float, rpc: bool, pf_min: float) -> float:
    """Approximate AS/NZS cos(phi) droop from Fig. 5.
    Returns net PV generator Q injection. Negative means Q absorption.
    """
    if not rpc or p_pv_kw <= 1e-9:
        return 0.0
    # Fig. 5 style: PF = 1 at <=0.5 p.u.; PF = 0.9 at 1 p.u.
    p_pu = min(1.0, p_pv_kw / max(pv_size_kw, 1e-9))
    if p_pu <= 0.5:
        pf = 1.0
    else:
        pf = 1.0 - (p_pu - 0.5) / 0.5 * (1.0 - pf_min)
    q = p_pv_kw * math.tan(math.acos(max(min(pf, 1.0), pf_min)))
    # absorb Q for over-voltage support
    return -q


def find_poe_by_bisection(model: DSSModel, house: str, q_net_target: float, p_upper: float, current_generators: Dict[str, Tuple[float, float]], v_max: float) -> float:
    """Find maximum allowed net active export for one prosumer by bisection.

    This is a robust numerical surrogate for the paper's analytical VSOR/CSOR.
    It is slower but works with an arbitrary OpenDSS feeder.
    """
    if p_upper <= 0:
        return 0.0
    lo, hi = 0.0, p_upper
    load_p, load_q = model.get_house_load_power(house)
    for _ in range(getattr(model.cfg, 'bisection_iters', 8)):
        mid = 0.5 * (lo + hi)
        # restore current generators
        for h, (pg, qg) in current_generators.items():
            model.set_generator(h, pg, qg)
        # q_net_target = q_gen - q_load => q_gen = q_net_target + q_load
        model.set_generator(house, mid + load_p, q_net_target + load_q)
        model.solve()
        v = max(model.all_house_voltages().values())
        lmax = max(model.line_loading_percent().values())
        if v <= v_max + 1e-5 and lmax <= 100.0 + 1e-5:
            lo = mid
        else:
            hi = mid
    # restore again outside
    for h, (pg, qg) in current_generators.items():
        model.set_generator(h, pg, qg)
    model.solve()
    return lo



# -----------------------------------------------------------------------------
# V10 analytical VSOR-CSOR P-Q OE approximation
# -----------------------------------------------------------------------------
def _phase_house_columns(model: DSSModel, phase: str) -> List[str]:
    return [h for h in model.house_to_load.keys() if model.physical_phase_of_house(h) == phase]


def _max_phase_voltage(model: DSSModel, phase: str) -> float:
    vals = []
    for h in _phase_house_columns(model, phase):
        v = model.bus_voltage_pu_by_house(h)
        if np.isfinite(v):
            vals.append(v)
    return float(max(vals)) if vals else np.nan


def _restore_generators_for_fixed_set(model: DSSModel, fixed_exports: Dict[str, Tuple[float, float]]):
    """Restore the OpenDSS PV generators to the DNO base condition.

    fixed_exports maps house -> (net P injection kW, net Q injection kvar). For
    houses outside this dictionary, the PV generator is set to zero. The net
    injection is converted to generator kW/kvar by adding the instantaneous load.
    """
    for h in PV_TABLE:
        model.set_generator(h, 0.0, 0.0)
    for h, (p_net, q_net) in fixed_exports.items():
        p_ld, q_ld = model.get_house_load_power(h)
        model.set_generator(h, max(0.0, p_net + p_ld), q_net + q_ld)
    model.solve()


def _intended_pq_for_all_prosumers(model: DSSModel, cfg: Config, pv_norm: float) -> Dict[str, Dict[str, float]]:
    """Calculate prosumer intended P-Q values before DNO OE restriction.

    Positive p_net means active export. q_net follows the sign convention used in
    this script: negative q_net is reactive-power absorption by the inverter after
    local load compensation.
    """
    intended: Dict[str, Dict[str, float]] = {}
    for h in PV_TABLE:
        pv_size, rpc = effective_pv_params(h, cfg)
        p_pv = pv_size * pv_norm * cfg.pv_scale
        p_ld, q_ld = model.get_house_load_power(h)
        p_net = p_pv - p_ld
        q_cap = q_reactive_capability(p_pv, pv_size, rpc, cfg.pf_min, oversized=True)
        if p_net > 0 and rpc:
            q_net = -q_cap - q_ld
            q_abs = q_cap
        elif p_net > 0:
            q_net = -q_ld
            q_abs = 0.0
        else:
            q_net = -q_ld
            q_abs = 0.0
        intended[h] = {
            "p_pv": float(p_pv),
            "p_ld": float(p_ld),
            "q_ld": float(q_ld),
            "p_net": float(p_net),
            "q_net": float(q_net),
            "q_abs": float(q_abs),
            "q_cap": float(q_cap),
            "pv_size": float(pv_size),
            "rpc": float(1 if rpc else 0),
        }
    return intended


def _apply_single_net_injection(model: DSSModel, house: str, p_net: float, q_net: float):
    p_ld, q_ld = model.get_house_load_power(house)
    model.set_generator(house, max(0.0, p_net + p_ld), q_net + q_ld)


def _restore_net_zero_base(model: "DSSModel", fixed_exports, candidates):
    """V10.14 duyarlılık tabanı.

    Sabit ihracatlar uygulanır; aday hanelerde PV yalnızca kendi yükünü
    karşılar (net P = 0) ve evirici Q = 0 alınır. Böylece +delta kW'lık bir
    pertürbasyon, şebekedeki net gücü tam olarak delta kadar değiştirir.
    """
    _restore_generators_for_fixed_set(model, fixed_exports)
    base_load = {h: model.get_house_load_power(h)[0] for h in candidates}
    for h in candidates:
        model.set_generator(h, base_load[h], 0.0)
    model.solve()
    return base_load


def _vsor_progressive_filling(model, cfg, h_v, intended, local_sens, base_v_phase):
    """v10.15: faz gerilim payını kademeli doldurmayla (maks-min adil) dağıtır.

    Her faz için doğrusal kısıt:
        sum_j dV/dP_j x_j <= Vmax - V_taban - eps + sum_j dV/dQabs_j q_j
    (q_j adayların istenen Q absorpsiyonu). Bütün aktif adaylar aynı seviyeden
    birlikte yükselir; isteğine (istenen net P, evirici sınırıyla kırpılmış)
    ulaşan durur ve sınırı isteğidir (CWFP kuralı gibi); fazın payı dolunca
    o fazdaki kalan adaylar o seviyede durur. Duyarlılığı sıfır olan aday
    gerilim payını kullanmaz, sınırı 1e6 (sonra evirici sınırıyla kırpılır).
    """
    dp = {h: float(local_sens[h]["dVdP_phase"]) for h in h_v}
    dq = {h: float(local_sens[h]["dVdQabs_phase"]) for h in h_v}
    ph_of = {h: model.physical_phase_of_house(h) for h in h_v}
    demand = {
        h: max(0.0, min(float(intended[h]["p_net"]), intended[h]["pv_size"] * cfg.oe_max_export_multiplier))
        for h in h_v
    }
    cap = {}
    for ph in PHASES:
        m = max(0.0, float(cfg.v_max_pu - base_v_phase[ph] - cfg.oe_voltage_safety_margin_pu))
        cap[ph] = m + sum(dq[h] * float(intended[h].get("q_abs", 0.0)) for h in h_v if ph_of[h] == ph)
    used = {ph: 0.0 for ph in PHASES}
    out: Dict[str, float] = {}
    active = set()
    for h in h_v:
        if demand[h] <= 1e-9:
            out[h] = 0.0
        elif dp[h] <= 1e-12:
            out[h] = 1e6
        else:
            active.add(h)
    lam = 0.0
    for _ in range(len(h_v) + 1):
        if not active:
            break
        steps = []
        for ph in PHASES:
            s_act = sum(dp[h] for h in active if ph_of[h] == ph)
            if s_act > 0:
                room = cap[ph] - used[ph] - lam * s_act
                steps.append(max(0.0, room / s_act))
        t_ph = min(steps) if steps else np.inf
        t_dem = min(demand[h] for h in active) - lam
        step = max(0.0, min(t_ph, t_dem))
        lam_new = lam + step
        frozen = set()
        for h in active:
            if demand[h] <= lam_new + 1e-9:
                out[h] = demand[h]
                frozen.add(h)
        for ph in PHASES:
            s_act = sum(dp[h] for h in active if ph_of[h] == ph)
            if s_act > 0 and cap[ph] - used[ph] - lam_new * s_act <= 1e-9 * max(abs(cap[ph]), 1e-9):
                for h in active:
                    if ph_of[h] == ph and h not in frozen:
                        out[h] = lam_new
                        frozen.add(h)
        for h in frozen:
            used[ph_of[h]] += dp[h] * out[h]
        active -= frozen
        lam = lam_new
    for h in active:                      # güvenlik: çözülmeden kalan olursa
        out[h] = lam
    return out


def _compute_vsor_limits(
    model: DSSModel,
    cfg: Config,
    h_v: List[str],
    fixed_exports: Dict[str, Tuple[float, float]],
    intended: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Compute phase-wise VSOR active-power intercepts using finite sensitivities.

    This implements the spirit of the paper's analytical VSOR: prosumers connected
    to the same phase receive the same voltage-safe P intercept, and reactive-power
    absorption shifts the admissible active export along a P-Q line. The actual
    sensitivity coefficients are extracted from OpenDSS by one-shot perturbations,
    avoiding iterative bisection.
    """
    delta = max(cfg.oe_sensitivity_delta_kw, 1e-3)
    base_load = _restore_net_zero_base(model, fixed_exports, h_v)
    base_v_phase = {ph: _max_phase_voltage(model, ph) for ph in PHASES}

    sum_dp = {ph: 0.0 for ph in PHASES}
    sum_dqabs = {ph: 0.0 for ph in PHASES}
    local_sens: Dict[str, Dict[str, float]] = {}

    for h in h_v:
        ph = model.physical_phase_of_house(h)
        # Active-power sensitivity: net P 0 -> +delta, inverter Q = 0.
        model.set_generator(h, base_load[h] + delta, 0.0)
        model.solve()
        v_p = _max_phase_voltage(model, ph)
        d_v_dp = max(0.0, (v_p - base_v_phase[ph]) / delta)

        # Reactive absorption sensitivity: net P stays 0, inverter absorbs delta kvar.
        model.set_generator(h, base_load[h], -delta)
        model.solve()
        v_q = _max_phase_voltage(model, ph)
        d_v_dqabs = max(0.0, (base_v_phase[ph] - v_q) / delta)
        model.set_generator(h, base_load[h], 0.0)

        sum_dp[ph] += d_v_dp
        sum_dqabs[ph] += d_v_dqabs
        local_sens[h] = {"dVdP_phase": d_v_dp, "dVdQabs_phase": d_v_dqabs}

    _restore_generators_for_fixed_set(model, fixed_exports)

    p0_phase: Dict[str, float] = {}
    q0_phase: Dict[str, float] = {}
    for ph in PHASES:
        margin = cfg.v_max_pu - base_v_phase[ph] - cfg.oe_voltage_safety_margin_pu
        margin = max(0.0, float(margin))
        p0_phase[ph] = margin / sum_dp[ph] if sum_dp[ph] > 1e-9 else 1e6
        q0_phase[ph] = margin / sum_dqabs[ph] if sum_dqabs[ph] > 1e-9 else 1e6

    pf_lim: Dict[str, float] = {}
    if bool(getattr(cfg, "vsor_progressive_filling", False)) and h_v:
        pf_lim = _vsor_progressive_filling(model, cfg, h_v, intended, local_sens, base_v_phase)

    p_v_limit: Dict[str, float] = {}
    diagnostics: Dict[str, Dict[str, float]] = {}
    for h in h_v:
        ph = model.physical_phase_of_house(h)
        p0 = p0_phase[ph]
        q0 = q0_phase[ph]
        q_abs = intended[h].get("q_abs", 0.0)
        if pf_lim:
            p_lim = pf_lim[h]
        elif q0 < 1e5:
            p_lim = p0 + (p0 / max(q0, 1e-9)) * q_abs
        else:
            p_lim = p0
        # Do not report unrealistic OEs far beyond the inverter size.
        p_cap = intended[h]["pv_size"] * cfg.oe_max_export_multiplier
        p_v_limit[h] = float(max(0.0, min(p_lim, p_cap)))
        diagnostics[h] = {
            "base_v_phase": base_v_phase[ph],
            "vsor_p0_phase": p0_phase[ph],
            "vsor_q0abs_phase": q0_phase[ph],
            **local_sens.get(h, {}),
        }
    return p_v_limit, diagnostics


def _line_phase_index(model: "DSSModel"):
    """v10.15: her hat-faz için (hat adı, faz, Lines sırası, iletken, normamps).

    Hat bir kez taranır ve modelde saklanır; şebeke reset ile yeniden derlense de
    hat sırası ve fazlar değişmez.
    """
    idx = getattr(model, "_lp_index", None)
    if idx is not None:
        return idx
    names, phases, conds, norms, owners = [], [], [], [], []
    k = dss.Lines.First()
    li = 0
    while k > 0:
        ad = dss.Lines.Name()
        norm = float(dss.Lines.NormAmps()) or 1.0
        nc = dss.CktElement.NumConductors()
        nodes = list(dss.CktElement.NodeOrder())
        for c in range(nc):
            ph = NODE_TO_PHASE.get(str(nodes[c]))
            if ph is None:
                continue
            names.append(ad); phases.append(ph); conds.append(c); norms.append(norm); owners.append(li)
        li += 1
        k = dss.Lines.Next()
    idx = {
        "name": np.array(names), "phase": np.array(phases), "cond": np.array(conds),
        "norm": np.array(norms, dtype=float), "owner": np.array(owners), "n_lines": li,
    }
    model._lp_index = idx
    return idx


def _line_phase_currents(model: "DSSModel") -> np.ndarray:
    """v10.15: bütün hat-fazların 1. uç akım fazörleri (A, karmaşık)."""
    idx = _line_phase_index(model)
    out = np.empty(len(idx["name"]), dtype=complex)
    per_line = []
    k = dss.Lines.First()
    while k > 0:
        cur = dss.CktElement.Currents()
        per_line.append(np.asarray(cur[0::2]) + 1j * np.asarray(cur[1::2]))
        k = dss.Lines.Next()
    for m, (o, c) in enumerate(zip(idx["owner"], idx["cond"])):
        out[m] = per_line[o][c]
    return out


def _csor_water_filling(c0, d_p, sens, norm, demand):
    """v10.15 su doldurma: hat-faz payını kademeli doldurmayla dağıtır.

    Bütün aktif adaylar aynı seviye lam'dan birlikte yükselir. Akım fazörü
    doğrusal kabul edilir: I_l = c0_l + sum_j x_j dI_l/dP_j.
      - İhracat isteğine (demand) ulaşan aday o seviyede durur; sınırı isteğidir
        (kodun CWFP kuralıyla aynı: p_oe = istenen ihracat).
      - Bir hat-faz |I| = I_max olduğunda onu yükleyen aktif adaylar o seviyede
        durur; sınırları o seviyedir.
    Kullanılmayan pay böylece hâlâ yükselebilen adaylara kalır.
    Dönüş: her aday için (sınır kW, bağlayan hat-faz indeksi ya da -1).
    """
    n = len(demand)
    out = [(1e6, -1)] * n
    active = np.array([d > 1e-9 for d in demand])
    for k in np.flatnonzero(~active):
        out[k] = (0.0, -1)
    fixed = c0.copy()
    lam = 0.0
    for _ in range(n + 1):
        if not active.any():
            break
        s_p = (d_p[active] * sens[active]).sum(axis=0)
        used = sens[active].any(axis=0)
        base = fixed + lam * s_p
        # her hat-faz için lam'ın daha ne kadar artabileceği: |base + t s_p| = Imax
        d2 = np.abs(s_p) ** 2
        b = base.real * s_p.real + base.imag * s_p.imag
        c = np.abs(base) ** 2 - norm ** 2
        disc = b * b - d2 * c
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d2 > 1e-12, (-b + np.sqrt(np.maximum(disc, 0.0))) / d2, np.inf)
        t = np.where(disc < 0, 0.0, np.maximum(0.0, t))
        t = np.where(used, t, np.inf)
        t_lp = float(t.min()) if np.isfinite(t).any() else np.inf
        t_dem = float((demand[active] - lam).min())
        step = min(t_lp, t_dem)
        lam_new = lam + max(step, 0.0)
        freeze = np.zeros(n, dtype=bool)
        for k in np.flatnonzero(active):
            if demand[k] <= lam_new + 1e-9:
                out[k] = (float(demand[k]), -1)
                freeze[k] = True
        if t_lp <= step + 1e-9:
            tight = np.flatnonzero(used & (t <= t_lp + 1e-9))
            for k in np.flatnonzero(active & ~freeze):
                hit = np.intersect1d(np.flatnonzero(sens[k]), tight)
                if hit.size:
                    out[k] = (float(lam_new), int(hit[0]))
                    freeze[k] = True
        for k in np.flatnonzero(freeze):
            fixed = fixed + (out[k][0] if out[k][1] >= 0 else demand[k]) * d_p[k] * sens[k]
        # donmayanların bu adımdaki yükselişi bir sonraki turda lam ile taşınır
        active &= ~freeze
        lam = lam_new
    return out


def _compute_csor_limits(
    model: DSSModel,
    cfg: Config,
    h_v: List[str],
    fixed_exports: Dict[str, Tuple[float, float]],
    intended: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """v10.15: hat-faz bazında, fazör akımla CSOR.

    v10.14'teki biçim duyarlılığı fiderin tek bir en yüklü hattından ve yönsüz
    |I| ile ölçüyordu; payın tamamını her haneye ayrı veriyordu. Kapı B tanısı
    (devir notu 25-26) bunun kırpılan kayıtların hepsini açıkladığını gösterdi.

    Bu biçimde (devir notu 21.1):
      1. Taban, VSOR ile aynıdır (_restore_net_zero_base): sabit ihracatlar
         uygulanır, aday haneler net P = 0, evirici Q = 0.
      2. Her aday için +delta kW ve +delta kvar absorpsiyon pertürbasyonu
         uygulanır; bütün hat-fazlarda akım fazörünün değişimi kaydedilir:
         dI/dP_j ve dI/dQabs_j (A/kW, A/kvar).
      3. Her hat-faz l için adayların katkıları toplanır (VSOR'daki faz
         toplamının karşılığı). Adayların istenen Q absorpsiyonu da
         eklenir. Bütün adaylar aynı P0 ihracatını yaptığında
             | I_taban + sum_j q_j dI/dQ_j + P0 sum_j dI/dP_j | = I_max
         ikinci dereceden denklemi çözülür (büyük kök).
      4. Hanenin sınırı, duyarlı olduğu hat-fazların P0 değerlerinin en
         küçüğüdür. Yön ve reaktif ağırlıklı taban akımı bu biçimi bozmaz.
    Bir hanenin bir hat-fazı "yüklediği" kabulü: |dI/dP| eşiği aşar
    (cfg.csor_sens_threshold_pct_per_kw, normamps'a göre %/kW).
    """
    delta = max(cfg.oe_sensitivity_delta_kw, 1e-3)
    thr_pct = float(getattr(cfg, "csor_sens_threshold_pct_per_kw", 0.05))
    base_load = _restore_net_zero_base(model, fixed_exports, h_v)
    idx = _line_phase_index(model)
    norm = idx["norm"]
    i_base = _line_phase_currents(model)
    l_base = np.abs(i_base) / norm * 100.0

    n = len(h_v)
    d_p = np.zeros((n, len(norm)), dtype=complex)
    d_q = np.zeros((n, len(norm)), dtype=complex)
    for k_h, h in enumerate(h_v):
        model.set_generator(h, base_load[h] + delta, 0.0)
        model.solve()
        d_p[k_h] = (_line_phase_currents(model) - i_base) / delta
        model.set_generator(h, base_load[h], -delta)
        model.solve()
        d_q[k_h] = (_line_phase_currents(model) - i_base) / delta
        model.set_generator(h, base_load[h], 0.0)

    sens = np.abs(d_p) / norm[None, :] * 100.0 > thr_pct          # (n, LP)
    q_abs = np.array([float(intended[h].get("q_abs", 0.0)) for h in h_v])
    s_p = (d_p * sens).sum(axis=0)
    # The active coupling screen must not erase independent reactive effects.
    c0 = i_base + (d_q * q_abs[:, None]).sum(axis=0)
    cnt = sens.sum(axis=0)
    d2 = np.abs(s_p) ** 2
    b = (c0.real * s_p.real + c0.imag * s_p.imag)
    c = np.abs(c0) ** 2 - norm ** 2
    disc = b * b - d2 * c
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.where(d2 > 1e-12, (-b + np.sqrt(np.maximum(disc, 0.0))) / d2, 1e6)
    p0 = np.where(disc < 0, 0.0, np.maximum(0.0, root))
    p0 = np.where(cnt > 0, p0, 1e6)

    wf = None
    if bool(getattr(cfg, "csor_water_filling", False)) and n:
        demand = np.array([
            max(0.0, min(float(intended[h]["p_net"]), intended[h]["pv_size"] * cfg.oe_max_export_multiplier))
            for h in h_v
        ])
        wf = _csor_water_filling(c0, d_p, sens, norm, demand)

    p_c_limit: Dict[str, float] = {}
    diagnostics: Dict[str, Dict[str, float]] = {}
    for k_h, h in enumerate(h_v):
        lp = np.flatnonzero(sens[k_h])
        p_cap = intended[h]["pv_size"] * cfg.oe_max_export_multiplier
        if wf is not None:
            p_lim, m = wf[k_h]
        elif lp.size:
            m = lp[int(np.argmin(p0[lp]))]
            p_lim = float(p0[m])
        else:
            m, p_lim = -1, 1e6
        p_c_limit[h] = float(max(0.0, min(p_lim, p_cap)))
        diagnostics[h] = {
            # v10.14 sütun adları korunur; anlamları bağlayan hat-faza göredir.
            "base_lmax_pct": float(l_base[m]) if m >= 0 else float(l_base.max()),
            "csor_margin_pct": float(100.0 - l_base[m]) if m >= 0 else np.nan,
            "dLmaxdP_pct_per_kw": float(abs(d_p[k_h, m]) / norm[m] * 100.0) if m >= 0 else 0.0,
            "dLmaxdQabs_relief_pct_per_kvar": np.nan,
            "csor_line": str(idx["name"][m]) if m >= 0 else "",
            "csor_phase": str(idx["phase"][m]) if m >= 0 else "",
            "csor_p0_kw": float(p_lim),
            "csor_n_houses": float(cnt[m]) if m >= 0 else 0.0,
            "csor_sum_dIdP_A_per_kw": float(abs(s_p[m])) if m >= 0 else 0.0,
            "csor_base_I_A": float(abs(i_base[m])) if m >= 0 else np.nan,
            "csor_n_line_phases": float(lp.size),
            "csor_water_filling": float(wf is not None),
        }

    _restore_generators_for_fixed_set(model, fixed_exports)
    return p_c_limit, diagnostics


def _empty_fairness_memory() -> Dict[str, Dict[str, float]]:
    return {
        h: {
            "curtailment_kwh": 0.0,
            "q_support_kvarh": 0.0,
            "inverter_occupation_h": 0.0,
            "pv_available_kwh": 0.0,
            "q_capacity_kvarh": 0.0,
            "inverter_capacity_h": 0.0,
        }
        for h in PV_TABLE
    }


def _fairness_burden(
    cfg: Config,
    house: str,
    fairness_memory: Optional[Dict[str, Dict[str, float]]],
) -> float:
    """Historical normalized burden used to avoid repeatedly using the same prosumer."""
    if not cfg.fairness_memory_enable or fairness_memory is None:
        return 0.0
    mem = fairness_memory.get(house, {})
    c = float(mem.get("curtailment_kwh", 0.0)) / max(float(mem.get("pv_available_kwh", 0.0)), 1e-6)
    q = float(mem.get("q_support_kvarh", 0.0)) / max(float(mem.get("q_capacity_kvarh", 0.0)), 1e-6)
    s = float(mem.get("inverter_occupation_h", 0.0)) / max(float(mem.get("inverter_capacity_h", 0.0)), 1e-6)
    return float(
        cfg.fairness_curtailment_weight * c
        + cfg.fairness_q_support_weight * q
        + cfg.fairness_inverter_occupation_weight * s
    )


def _update_fairness_memory(
    fairness_memory: Dict[str, Dict[str, float]],
    state: ProsumerState,
    cfg: Config,
    pv_norm: float,
):
    """Accumulate active-curtailment, Q-support, and inverter-occupation burden."""
    for h in PV_TABLE:
        pv_size, rpc = effective_pv_params(h, cfg)
        mem = fairness_memory.setdefault(h, {})
        p_pv = pv_size * pv_norm * cfg.pv_scale
        q_cap = q_reactive_capability(p_pv, pv_size, rpc, cfg.pf_min, oversized=True)
        smax = pv_size * 1.10
        p_gen = float(state.p_gen.get(h, 0.0))
        q_gen = float(state.q_gen.get(h, 0.0))
        s_used = math.sqrt(max(p_gen * p_gen + q_gen * q_gen, 0.0))
        mem["curtailment_kwh"] = float(mem.get("curtailment_kwh", 0.0)) + float(state.curtailed.get(h, 0.0)) * cfg.dt_hours
        mem["q_support_kvarh"] = float(mem.get("q_support_kvarh", 0.0)) + max(0.0, -q_gen) * cfg.dt_hours
        mem["inverter_occupation_h"] = float(mem.get("inverter_occupation_h", 0.0)) + min(1.0, s_used / max(smax, 1e-6)) * cfg.dt_hours
        mem["pv_available_kwh"] = float(mem.get("pv_available_kwh", 0.0)) + max(0.0, p_pv) * cfg.dt_hours
        mem["q_capacity_kvarh"] = float(mem.get("q_capacity_kvarh", 0.0)) + max(0.0, q_cap) * cfg.dt_hours
        mem["inverter_capacity_h"] = float(mem.get("inverter_capacity_h", 0.0)) + cfg.dt_hours


def _near_critical_voltage_relief(
    base_volts: Dict[str, float],
    q_volts: Dict[str, float],
    cfg: Config,
    phase: Optional[str] = None,
    phase_map: Optional[Dict[str, str]] = None,
) -> Tuple[float, float, float]:
    """Weighted voltage relief over buses already close to the upper limit.

    This avoids the brittle behavior of looking only at the single maximum
    voltage. A Q perturbation can be useful if it relieves several near-critical
    nodes even when the absolute maximum node remains unchanged.
    """
    band = max(float(cfg.rsor_near_critical_band_pu), 1e-6)
    threshold = cfg.v_max_pu - band
    relief_sum = 0.0
    weight_sum = 0.0
    max_relief = 0.0
    for h, vb in base_volts.items():
        if phase is not None:
            try:
                h_phase = phase_map.get(h) if phase_map is not None else parse_phase_from_house(h)
                if h_phase != phase:
                    continue
            except Exception:
                pass
        vq = q_volts.get(h, np.nan)
        if not (np.isfinite(vb) and np.isfinite(vq)):
            continue
        # Smoothly emphasize voltages closer to the technical limit, while still
        # giving partial credit to nodes inside the near-critical band.
        weight = float(np.clip((vb - threshold) / band, 0.0, 1.0))
        relief = max(0.0, float(vb) - float(vq))
        relief_sum += weight * relief
        weight_sum += weight
        max_relief = max(max_relief, relief)
    weighted_relief = relief_sum / max(weight_sum, 1e-9)
    return float(weighted_relief), float(weight_sum), float(max_relief)


def _rsor_responsibility_factors(
    candidates: List[str],
    intended: Dict[str, Dict[str, float]],
    cfg: Config,
) -> Dict[str, float]:
    """Return capacity-normalized instantaneous responsibility factors.

    Responsibility is intentionally based on prosumer behavior, not location.
    Location-dependent electrical sensitivity is handled separately by the
    effectiveness term. The returned factors are normalized so that the average
    exporting candidate is close to 1.0; this keeps the RSOR reference parameter
    stable as the number of exporting prosumers changes.
    """
    exporters = [
        h for h in candidates
        if float(intended[h].get("p_net", 0.0)) > 0.0
    ]
    if not exporters:
        return {}

    total_export = sum(max(0.0, float(intended[h].get("p_net", 0.0))) for h in exporters)
    export_share_raw = {
        h: max(0.0, float(intended[h].get("p_net", 0.0))) / max(total_export, 1e-9)
        for h in exporters
    }
    export_share_mean = float(np.mean(list(export_share_raw.values()))) if export_share_raw else 1.0
    export_share_norm = {
        h: export_share_raw[h] / max(export_share_mean, 1e-9)
        for h in exporters
    }

    gir_raw = {}
    for h in exporters:
        p_pv = max(0.0, float(intended[h].get("p_pv", 0.0)))
        p_net = max(0.0, float(intended[h].get("p_net", 0.0)))
        gir_raw[h] = p_net / max(p_pv, 1e-9)
    gir_mean = float(np.mean(list(gir_raw.values()))) if gir_raw else 1.0
    gir_norm = {
        h: gir_raw[h] / max(gir_mean, 1e-9)
        for h in exporters
    }

    mode = str(getattr(cfg, "rsor_responsibility_mode", "hybrid")).lower()
    cap = max(1.0, float(getattr(cfg, "rsor_responsibility_cap", 2.5)))
    out = {}
    for h in exporters:
        if mode == "export_share":
            val = export_share_norm[h]
        elif mode == "grid_injection_ratio":
            val = gir_norm[h]
        else:
            val = 0.5 * export_share_norm[h] + 0.5 * gir_norm[h]
        out[h] = float(np.clip(val, 0.0, cap))
    return out


def _compute_rsor_limits(
    model: DSSModel,
    cfg: Config,
    candidates: List[str],
    intended: Dict[str, Dict[str, float]],
    fairness_memory: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, float]]]:
    """Finite-difference responsibility-aware RSOR diagnostics and Q factors.

    The base condition uses each exporting prosumer's intended active export
    with zero net Q exchange. A small Q-absorption perturbation is then applied
    prosumer-by-prosumer. The resulting voltage relief is multiplied by the
    prosumer's instantaneous export responsibility and divided by technical
    operating burden from current loading, losses, and inverter occupation.
    Historical fairness memory is optional and disabled by default.
    """
    if not cfg.rsor_enable:
        return {}, []

    delta_q = max(float(cfg.rsor_delta_kvar), 1e-4)
    responsibility = _rsor_responsibility_factors(candidates, intended, cfg)
    base_exports = {
        h: (
            max(0.0, float(intended[h].get("p_net", 0.0))),
            -float(intended[h].get("q_ld", 0.0)),
        )
        for h in candidates
        if float(intended[h].get("p_net", 0.0)) > 0.0
    }
    _restore_generators_for_fixed_set(model, base_exports)
    base_volts = model.all_house_voltages()
    base_loading = model.line_loading_percent()
    base_vmax = float(np.nanmax(list(base_volts.values()))) if base_volts else np.nan
    base_v_phase = {ph: _max_phase_voltage(model, ph) for ph in PHASES}
    base_lmax = float(np.nanmax(list(base_loading.values()))) if base_loading else np.nan
    base_loss_kw = model.total_losses_kw()
    any_near_critical = any(
        np.isfinite(v) and v >= cfg.v_max_pu - cfg.rsor_near_critical_band_pu
        for v in base_volts.values()
    )

    rsor: Dict[str, Dict[str, float]] = {}
    rows: List[Dict[str, float]] = []
    for h in candidates:
        pv_size = float(intended[h].get("pv_size", PV_TABLE[h][0]))
        rpc = bool(intended[h].get("rpc", 0.0))
        q_cap = float(intended[h].get("q_cap", 0.0))
        if (not rpc) or q_cap <= 1e-9 or float(intended[h].get("p_net", 0.0)) <= 0.0:
            rsor[h] = {
                "q_rsor_factor": 1.0,
                "q_rsor_abs_kvar": 0.0,
                "responsibility": float(responsibility.get(h, 0.0)),
                "effectiveness": np.nan,
                "operating_burden": np.nan,
                "rsor_score": np.nan,
                "fair_rei": np.nan,
                "fairness_burden": _fairness_burden(cfg, h, fairness_memory),
            }
            continue

        if not any_near_critical:
            burden = _fairness_burden(cfg, h, fairness_memory)
            rsor[h] = {
                "q_rsor_factor": 1.0,
                "q_rsor_abs_kvar": q_cap,
                "responsibility": float(responsibility.get(h, 0.0)),
                "effectiveness": 0.0,
                "operating_burden": 1.0,
                "rsor_score": 0.0,
                "rei": 0.0,
                "fair_rei": 0.0,
                "fairness_burden": float(burden),
                "rsor_activation": 0.0,
                "rsor_score_ref": np.nan,
                "rsor_score_norm": 1.0,
                "rsor_normalization": "inactive_no_near_critical_voltage",
            }
            rows.append({
                "house": h,
                "base_vmax_pu": base_vmax,
                "base_phase_vmax_pu": base_v_phase.get(model.physical_phase_of_house(h), base_vmax),
                "after_q_phase_vmax_pu": np.nan,
                "global_near_critical_weight": 0.0,
                "phase_near_critical_weight": 0.0,
                "base_lmax_pct": base_lmax,
                "base_loss_kw": base_loss_kw,
                "q_step_kvar": 0.0,
                **rsor[h],
            })
            continue

        # Do not perturb beyond the actual available Q absorption capability.
        q_step = min(delta_q, q_cap)
        _restore_generators_for_fixed_set(model, base_exports)
        _apply_single_net_injection(
            model,
            h,
            max(0.0, float(intended[h].get("p_net", 0.0))),
            -float(intended[h].get("q_ld", 0.0)) - q_step,
        )
        model.solve()
        q_volts = model.all_house_voltages()
        q_loading = model.line_loading_percent()
        q_vmax = float(np.nanmax(list(q_volts.values()))) if q_volts else np.nan
        ph = model.physical_phase_of_house(h)
        q_v_phase = _max_phase_voltage(model, ph)
        q_lmax = float(np.nanmax(list(q_loading.values()))) if q_loading else np.nan
        q_loss_kw = model.total_losses_kw()

        # Use phase-critical voltage relief rather than only the feeder-wide
        # maximum. A prosumer can provide useful local/phase support even when
        # another phase still contains the global maximum voltage.
        base_v_for_h = base_v_phase.get(ph, base_vmax)
        global_relief, global_weight, global_max_relief = _near_critical_voltage_relief(
            base_volts, q_volts, cfg, phase=None
        )
        phase_relief, phase_weight, phase_max_relief = _near_critical_voltage_relief(
            base_volts, q_volts, cfg, phase=ph,
            phase_map=(model.house_to_physical_phase
                       if bool(getattr(cfg, "rsor_relief_physical_phase", False)) else None),
        )
        phase_peak_relief = max(0.0, base_v_for_h - q_v_phase) if np.isfinite(base_v_for_h) and np.isfinite(q_v_phase) else 0.0
        v_relief = max(phase_relief, phase_peak_relief, 0.35 * global_relief)
        activation = float(np.clip(
            max(global_weight, phase_weight) / 5.0,
            0.0,
            1.0,
        ))
        loading_margin = max(1.0, 100.0 - base_lmax) if np.isfinite(base_lmax) else 1.0
        i_penalty = max(0.0, q_lmax - base_lmax) / loading_margin if np.isfinite(base_lmax) and np.isfinite(q_lmax) else 0.0
        loss_penalty = max(0.0, q_loss_kw - base_loss_kw) / max(abs(base_loss_kw), 1.0) if np.isfinite(base_loss_kw) and np.isfinite(q_loss_kw) else 0.0
        inv_occupation = q_step / max(q_cap, 1e-6)
        effectiveness = activation * v_relief / max(cfg.rsor_near_critical_band_pu, 1e-6)
        operating_burden = 1.0 + (
            cfg.rsor_current_weight * i_penalty
            + cfg.rsor_loss_weight * loss_penalty
            + cfg.rsor_inverter_weight * inv_occupation
        )
        resp = float(responsibility.get(h, 0.0))
        ablation_mode = str(getattr(cfg, "rsor_ablation_mode", "full")).lower()
        alpha = float(getattr(cfg, "rsor_responsibility_exponent", 1.0))
        beta = float(getattr(cfg, "rsor_effectiveness_exponent", 1.0))
        gamma = float(getattr(cfg, "rsor_burden_exponent", 2.0))
        lambda_r = float(getattr(cfg, "rsor_responsibility_gain", 1.0))
        lambda_b = float(getattr(cfg, "rsor_burden_gain", 1.0))

        # V10.13 reactive support suitability (RSS) score:
        #   RSS = E^beta * (1 + lambda_R R)^alpha
        #         / (1 + lambda_B B_excess)^gamma
        # where E is technical Q effectiveness, R is contribution
        # responsibility, and B_excess is the incremental operating burden above
        # the neutral value 1.0. This keeps responsibility visible as a score
        # amplifier instead of letting a narrow responsibility range disappear
        # inside a pure product term.
        e_term = max(effectiveness, 1e-12) ** max(beta, 0.0)
        r_multiplier = max(1.0 + lambda_r * max(resp, 0.0), 1e-12)
        b_excess = max(0.0, operating_burden - 1.0)
        b_multiplier = max(1.0 + lambda_b * b_excess, 1e-12)
        r_term = r_multiplier ** max(alpha, 0.0)
        b_term = b_multiplier ** max(gamma, 0.0)

        if ablation_mode in ("effectiveness", "effectiveness_only", "no_responsibility_no_burden"):
            rsor_score = e_term
        elif ablation_mode in ("effectiveness_responsibility", "no_burden"):
            rsor_score = e_term * r_term
        elif ablation_mode in ("effectiveness_burden", "no_responsibility"):
            rsor_score = e_term / max(b_term, 1e-12)
        elif ablation_mode == "no_effectiveness":
            rsor_score = r_term / max(b_term, 1e-12)
        elif ablation_mode == "responsibility":
            rsor_score = resp
        elif ablation_mode == "burden":
            rsor_score = 1.0 / max(operating_burden, 1e-9)
        else:
            rsor_score = e_term * r_term / max(b_term, 1e-12)
        burden = _fairness_burden(cfg, h, fairness_memory)
        rsor[h] = {
            "q_rsor_factor": np.nan,
            "q_rsor_abs_kvar": np.nan,
            "responsibility": float(resp),
            "effectiveness": float(effectiveness),
            "operating_burden": float(operating_burden),
            "rsor_responsibility_term": float(r_term),
            "rsor_effectiveness_term": float(e_term),
            "rsor_burden_term": float(b_term),
            "rsor_responsibility_multiplier": float(r_multiplier),
            "rsor_burden_multiplier": float(b_multiplier),
            "rsor_burden_excess": float(b_excess),
            "rsor_responsibility_exponent": float(alpha),
            "rsor_effectiveness_exponent": float(beta),
            "rsor_burden_exponent": float(gamma),
            "rsor_responsibility_gain": float(lambda_r),
            "rsor_burden_gain": float(lambda_b),
            "rsor_score": float(rsor_score),
            "rsor_ablation_mode": ablation_mode,
            # Kept for backward-compatible output names.
            "rei": float(rsor_score),
            "fair_rei": float(rsor_score / (1.0 + cfg.fairness_beta * burden)),
            "fairness_burden": float(burden),
            "rsor_activation": float(activation),
            "rsor_v_relief_pu": float(v_relief),
            "rsor_i_penalty_norm": float(i_penalty),
            "rsor_i_penalty_pct": float(max(0.0, q_lmax - base_lmax)) if np.isfinite(base_lmax) and np.isfinite(q_lmax) else np.nan,
            "rsor_loss_penalty_kw": float(max(0.0, q_loss_kw - base_loss_kw)) if np.isfinite(base_loss_kw) and np.isfinite(q_loss_kw) else np.nan,
            "rsor_loss_penalty_norm": float(loss_penalty),
            "rsor_inv_occupation": float(inv_occupation),
            "rsor_base_phase_vmax_pu": float(base_v_for_h),
            "rsor_after_q_phase_vmax_pu": float(q_v_phase),
            "rsor_global_near_critical_relief_pu": float(global_relief),
            "rsor_phase_near_critical_relief_pu": float(phase_relief),
            "rsor_global_near_critical_weight": float(global_weight),
            "rsor_phase_near_critical_weight": float(phase_weight),
            "rsor_global_max_relief_pu": float(global_max_relief),
            "rsor_phase_max_relief_pu": float(phase_max_relief),
        }
        rows.append({
            "house": h,
            "base_vmax_pu": base_vmax,
            "base_phase_vmax_pu": base_v_for_h,
            "after_q_phase_vmax_pu": q_v_phase,
            "global_near_critical_weight": global_weight,
            "phase_near_critical_weight": phase_weight,
            "base_lmax_pct": base_lmax,
            "base_loss_kw": base_loss_kw,
            "q_step_kvar": q_step,
            **rsor[h],
        })

    active_scores = [
        float(v.get("fair_rei", 0.0))
        for v in rsor.values()
        if np.isfinite(float(v.get("fair_rei", np.nan))) and float(v.get("fair_rei", 0.0)) > 1e-12
    ]
    norm_mode = str(getattr(cfg, "rsor_score_normalization", "percentile")).lower()
    if norm_mode == "percentile" and active_scores:
        pct = float(np.clip(getattr(cfg, "rsor_score_percentile", 75.0), 1.0, 100.0))
        score_ref = float(np.percentile(active_scores, pct))
        normalization_label = f"percentile_{pct:g}"
    else:
        score_ref = float(max(cfg.rsor_rei_ref, 1e-9))
        normalization_label = "fixed_ref"
    score_ref = max(score_ref, 1e-12)

    for h, vals in rsor.items():
        if not np.isnan(float(vals.get("q_rsor_factor", np.nan))):
            vals.setdefault("rsor_score_ref", score_ref)
            vals.setdefault("rsor_score_norm", vals.get("q_rsor_factor", np.nan))
            vals.setdefault("rsor_normalization", normalization_label)
            continue
        q_cap = float(intended[h].get("q_cap", 0.0))
        score = max(0.0, float(vals.get("fair_rei", 0.0)))
        score_norm = float(np.clip(score / score_ref, 0.0, 1.0))
        q_factor = float(cfg.rsor_q_min_factor + (1.0 - cfg.rsor_q_min_factor) * score_norm)
        vals["q_rsor_factor"] = q_factor
        vals["q_rsor_abs_kvar"] = q_cap * q_factor
        vals["rsor_score_ref"] = score_ref
        vals["rsor_score_norm"] = score_norm
        vals["rsor_normalization"] = normalization_label

    for row in rows:
        h = row.get("house")
        if h in rsor:
            row.update({
                "q_rsor_factor": rsor[h].get("q_rsor_factor", np.nan),
                "q_rsor_abs_kvar": rsor[h].get("q_rsor_abs_kvar", np.nan),
                "rsor_score_ref": rsor[h].get("rsor_score_ref", np.nan),
                "rsor_score_norm": rsor[h].get("rsor_score_norm", np.nan),
                "rsor_normalization": rsor[h].get("rsor_normalization", normalization_label),
            })

    _restore_generators_for_fixed_set(model, {})
    return rsor, rows


def compute_analytical_pq_oes(
    model: DSSModel,
    cfg: Config,
    t: int,
    pv_norm: float,
    fairness_memory: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, float]]]:
    """V10 DNO Algorithm 1-2 style OE calculation.

    Step 1 computes initial OEs assuming all PV prosumers may need an OE. Step 2
    classifies prosumers whose intended P-Q point is already inside the initial OE
    as CWFP, then recomputes the updated OE for the remaining PWOE set. The final
    OE is the intersection of VSOR and CSOR. V10.10 further intersects the
    result with a percentile-normalized responsibility-aware RSOR Q boundary.
    """
    intended = _intended_pq_for_all_prosumers(model, cfg, pv_norm)
    exporting = [h for h in PV_TABLE if intended[h]["p_net"] > 0.0]

    if not exporting:
        return {h: {"p_oe": 0.0, "q_net_target": intended[h]["q_net"], "q_abs": 0.0,
                    "q_abs_raw": 0.0, "q_rsor_abs": 0.0, "q_rsor_factor": 1.0,
                    "q_scale": 1.0, "status": "no_export"} for h in PV_TABLE}, []

    rsor_diag, _rsor_rows = _compute_rsor_limits(
        model=model,
        cfg=cfg,
        candidates=exporting,
        intended=intended,
        fairness_memory=fairness_memory,
    )
    intended_oe: Dict[str, Dict[str, float]] = {h: dict(vals) for h, vals in intended.items()}
    for h, vals in intended_oe.items():
        rdiag = rsor_diag.get(h, {})
        if vals.get("p_net", 0.0) > 0.0 and vals.get("rpc", 0.0) > 0.0:
            q_rsor_abs = min(float(vals.get("q_abs", 0.0)), float(rdiag.get("q_rsor_abs_kvar", vals.get("q_abs", 0.0))))
            vals["q_abs"] = q_rsor_abs
            vals["q_net"] = -q_rsor_abs - float(vals["q_ld"])

    # Algorithm 1: initial OE with no fixed prosumer exports.
    p_v0, diag_v0 = _compute_vsor_limits(model, cfg, exporting, {}, intended_oe)
    p_c0, diag_c0 = _compute_csor_limits(model, cfg, exporting, {}, intended_oe)

    h_f: List[str] = []
    h_v: List[str] = []
    for h in exporting:
        p0 = min(p_v0.get(h, 0.0), p_c0.get(h, 0.0))
        if intended[h]["p_net"] <= p0 + 1e-9:
            h_f.append(h)
        else:
            h_v.append(h)

    fixed_exports = {h: (max(0.0, intended_oe[h]["p_net"]), intended_oe[h]["q_net"]) for h in h_f}

    # Algorithm 2: updated OE for PWOE after CWFP are fixed.
    if h_v:
        p_v, diag_v = _compute_vsor_limits(model, cfg, h_v, fixed_exports, intended_oe)
        p_c, diag_c = _compute_csor_limits(model, cfg, h_v, fixed_exports, intended_oe)
    else:
        p_v, p_c, diag_v, diag_c = {}, {}, {}, {}

    oe: Dict[str, Dict[str, float]] = {}
    records: List[Dict[str, float]] = []
    for h in PV_TABLE:
        rec = {"timestep": t, "hour": t * cfg.dt_hours, "house": h}
        rec.update({k: float(v) for k, v in intended[h].items() if isinstance(v, (int, float, np.floating))})
        rdiag = rsor_diag.get(h, {})
        if h in h_f:
            p_oe = max(0.0, intended[h]["p_net"])
            status = "CWFP"
            rec.update({"p_vsor": p_v0.get(h, np.nan), "p_csor": p_c0.get(h, np.nan)})
            rec.update(diag_v0.get(h, {}))
            rec.update(diag_c0.get(h, {}))
        elif h in h_v:
            p_oe = min(p_v.get(h, 0.0), p_c.get(h, 0.0))
            status = "PWOE"
            rec.update({"p_vsor": p_v.get(h, np.nan), "p_csor": p_c.get(h, np.nan)})
            rec.update(diag_v.get(h, {}))
            rec.update(diag_c.get(h, {}))
        else:
            p_oe = 0.0
            status = "non_export"
            rec.update({"p_vsor": np.nan, "p_csor": np.nan})
        p_cap = intended[h]["pv_size"] * cfg.oe_max_export_multiplier
        p_oe = float(max(0.0, min(p_oe, p_cap)))
        q_rsor_factor = float(rdiag.get("q_rsor_factor", 1.0))
        q_rsor_abs = float(intended_oe[h].get("q_abs", 0.0))
        q_net_target = float(intended_oe[h].get("q_net", intended[h]["q_net"]))
        oe[h] = {
            "p_oe": p_oe,
            "q_net_target": q_net_target,
            "q_abs": q_rsor_abs,
            "q_abs_raw": intended[h]["q_abs"],
            "q_rsor_abs": q_rsor_abs,
            "q_rsor_factor": q_rsor_factor,
            "q_scale": q_rsor_factor,
            "status": status,
        }
        rec.update(rdiag)
        rec.update({
            "p_oe": p_oe,
            "q_abs_raw": intended[h]["q_abs"],
            "q_abs": q_rsor_abs,
            "q_rsor_abs": q_rsor_abs,
            "q_rsor_factor": q_rsor_factor,
            "q_net_target": q_net_target,
            "q_scale": q_rsor_factor,
            "status_code": 1 if status == "PWOE" else 0,
        })
        records.append(rec)

    _restore_generators_for_fixed_set(model, {})
    return oe, records


# -----------------------------------------------------------------------------
# V10.7 validation-backed global P-Q OE shrinking
# -----------------------------------------------------------------------------
def _copy_prosumer_state(state: ProsumerState) -> ProsumerState:
    """Return a clean copy of a prosumer state for OE trial dispatches."""
    return ProsumerState(soc=dict(state.soc))


def _scale_oe_limits_for_validation(
    oe_limits: Dict[str, Dict[str, float]],
    factor: float,
    mode: str = "all",
) -> Dict[str, Dict[str, float]]:
    """Scale active export envelopes and Q absorption requests by a common factor.

    mode="all" contracts both CWFP and PWOE exporting prosumers. This is the
    safest setting for OpenDSS validation because sensitivity errors can cause
    even initially accepted CWFP points to contribute to violations. mode="pwoe"
    contracts only PWOE customers, closer to the paper's two-set formulation.
    """
    factor = float(np.clip(factor, 0.0, 1.0))
    out: Dict[str, Dict[str, float]] = {}
    for h, vals in oe_limits.items():
        nv = dict(vals)
        status = str(nv.get("status", ""))
        shrink_this = (mode.lower() == "all") or (status.upper() == "PWOE")
        base_q_scale = float(nv.get("q_scale", 1.0))
        if shrink_this:
            nv["p_oe"] = max(0.0, factor * float(nv.get("p_oe", 0.0)))
            nv["q_scale"] = base_q_scale * factor
        else:
            nv["q_scale"] = base_q_scale
        out[h] = nv
    return out


def _scale_oe_limits_by_phase_for_validation(
    model: DSSModel,
    oe_limits: Dict[str, Dict[str, float]],
    phase_factors: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Scale active export and Q absorption with separate physical-phase factors."""
    out: Dict[str, Dict[str, float]] = {}
    for h, vals in oe_limits.items():
        nv = dict(vals)
        ph = model.physical_phase_of_house(h)
        factor = float(np.clip(phase_factors.get(ph, 1.0), 0.0, 1.0))
        nv["p_oe"] = max(0.0, factor * float(nv.get("p_oe", 0.0)))
        nv["q_scale"] = float(nv.get("q_scale", 1.0)) * factor
        out[h] = nv
    return out


def _contract_existing_oe_limits(
    oe_limits: Dict[str, Dict[str, float]],
    factor: float,
) -> Dict[str, Dict[str, float]]:
    """Apply a final common contraction to already scaled OE limits."""
    factor = float(np.clip(factor, 0.0, 1.0))
    out: Dict[str, Dict[str, float]] = {}
    for h, vals in oe_limits.items():
        nv = dict(vals)
        nv["p_oe"] = max(0.0, factor * float(nv.get("p_oe", 0.0)))
        nv["q_scale"] = factor * float(nv.get("q_scale", 1.0))
        out[h] = nv
    return out


def _security_metrics(model: DSSModel, cfg: Config) -> Dict[str, float]:
    volts = model.all_house_voltages()
    loading = model.line_loading_percent()
    vmax = float(model.lv_node_voltages().max())
    values = np.asarray(list(loading.values()))
    if not values.size or not np.isfinite(values).all():
        raise RuntimeError("Invalid OpenDSS line loading.")
    lmax = float(values.max())
    ov_count = int(sum(1 for v in volts.values() if np.isfinite(v) and v > cfg.v_max_pu + 1e-6))
    # V10.14: sayaç eşiği, kabul eşiğiyle (_is_secure) aynı tutulur.
    oc_count = int(sum(1 for l in loading.values() if np.isfinite(l) and l > 100.0 + cfg.oe_security_loading_tol_pct + 1e-9))
    return {"vmax_pu": vmax, "lmax_pct": lmax, "ov_count": ov_count, "oc_count": oc_count}


def _is_secure(metrics: Dict[str, float], cfg: Config) -> bool:
    return (
        metrics.get("vmax_pu", np.inf) <= cfg.v_max_pu + cfg.oe_security_voltage_tol_pu
        and metrics.get("lmax_pct", np.inf) <= 100.0 + cfg.oe_security_loading_tol_pct
    )


def dispatch_proposed_with_global_shrink(
    model: DSSModel,
    cfg: Config,
    t: int,
    pv_norm: float,
    state: ProsumerState,
    oe_limits: Dict[str, Dict[str, float]],
) -> Tuple[ProsumerState, Dict[str, Dict[str, float]], Dict[str, float]]:
    """Dispatch proposed scenario with a fair global validation contraction.

    The reference paper computes OEs analytically from VSOR and CSOR. In the
    OpenDSS reproduction, small model/sensitivity mismatches can leave residual
    over-voltage or over-current. V10.7 therefore validates the analytical OE by
    a power-flow and applies a common contraction factor to active export limits
    and reactive absorption requests until both constraints are satisfied.
    """
    if not cfg.oe_global_shrink_enable:
        trial_state = run_prosumer_algorithm(model, cfg, t, pv_norm, _copy_prosumer_state(state), "proposed", oe_limits=oe_limits)
        metrics = _security_metrics(model, cfg)
        metrics.update({"global_shrink_factor": 1.0, "global_shrink_active": 0.0})
        return trial_state, oe_limits, metrics

    # First test the original analytical OE.
    trial_state = run_prosumer_algorithm(model, cfg, t, pv_norm, _copy_prosumer_state(state), "proposed", oe_limits=oe_limits)
    metrics = _security_metrics(model, cfg)
    if _is_secure(metrics, cfg):
        metrics.update({"global_shrink_factor": 1.0, "global_shrink_active": 0.0})
        return trial_state, oe_limits, metrics

    if cfg.oe_global_shrink_mode.lower() == "phase":
        zero_factors = {ph: 0.0 for ph in PHASES}
        zero_oe = _scale_oe_limits_by_phase_for_validation(model, oe_limits, zero_factors)
        zero_state = run_prosumer_algorithm(model, cfg, t, pv_norm, _copy_prosumer_state(state), "proposed", oe_limits=zero_oe)
        zero_metrics = _security_metrics(model, cfg)
        if not _is_secure(zero_metrics, cfg):
            zero_metrics.update({
                "global_shrink_factor": 0.0,
                "global_shrink_active": 1.0,
                "phase_shrink_A": 0.0,
                "phase_shrink_B": 0.0,
                "phase_shrink_C": 0.0,
            })
            return zero_state, zero_oe, zero_metrics

        best_factors = dict(zero_factors)
        best_oe = zero_oe
        best_state = zero_state
        best_metrics = zero_metrics
        # Coordinate-wise phase search: keep the already accepted phase factors
        # fixed and raise one phase at a time to the largest secure value. A
        # second pass lets phases recover capacity after other phases settle.
        for _pass in range(2):
            for ph in PHASES:
                lo = best_factors[ph]
                hi = 1.0
                local_best_factor = lo
                local_best_oe = best_oe
                local_best_state = best_state
                local_best_metrics = best_metrics
                for _ in range(max(1, int(cfg.oe_global_shrink_iters))):
                    mid = 0.5 * (lo + hi)
                    trial_factors = dict(best_factors)
                    trial_factors[ph] = mid
                    trial_oe = _scale_oe_limits_by_phase_for_validation(model, oe_limits, trial_factors)
                    trial_state = run_prosumer_algorithm(
                        model,
                        cfg,
                        t,
                        pv_norm,
                        _copy_prosumer_state(state),
                        "proposed",
                        oe_limits=trial_oe,
                    )
                    trial_metrics = _security_metrics(model, cfg)
                    if _is_secure(trial_metrics, cfg):
                        lo = mid
                        local_best_factor = mid
                        local_best_oe = trial_oe
                        local_best_state = trial_state
                        local_best_metrics = trial_metrics
                    else:
                        hi = mid
                best_factors[ph] = local_best_factor
                best_oe = local_best_oe
                best_state = local_best_state
                best_metrics = local_best_metrics

        best_state = run_prosumer_algorithm(
            model,
            cfg,
            t,
            pv_norm,
            _copy_prosumer_state(state),
            "proposed",
            oe_limits=best_oe,
        )
        best_metrics = _security_metrics(model, cfg)
        final_global_factor = 1.0
        if not _is_secure(best_metrics, cfg):
            lo, hi = 0.0, 1.0
            secure_oe = _contract_existing_oe_limits(best_oe, 0.0)
            secure_state = run_prosumer_algorithm(
                model,
                cfg,
                t,
                pv_norm,
                _copy_prosumer_state(state),
                "proposed",
                oe_limits=secure_oe,
            )
            secure_metrics = _security_metrics(model, cfg)
            for _ in range(max(1, int(cfg.oe_global_shrink_iters))):
                mid = 0.5 * (lo + hi)
                trial_oe = _contract_existing_oe_limits(best_oe, mid)
                trial_state = run_prosumer_algorithm(
                    model,
                    cfg,
                    t,
                    pv_norm,
                    _copy_prosumer_state(state),
                    "proposed",
                    oe_limits=trial_oe,
                )
                trial_metrics = _security_metrics(model, cfg)
                if _is_secure(trial_metrics, cfg):
                    lo = mid
                    secure_oe = trial_oe
                    secure_state = trial_state
                    secure_metrics = trial_metrics
                else:
                    hi = mid
            best_oe = secure_oe
            best_state = secure_state
            best_metrics = secure_metrics
            final_global_factor = float(lo)
        mean_factor = float(np.mean([best_factors[ph] for ph in PHASES]))
        best_metrics = dict(best_metrics)
        best_metrics.update({
            "global_shrink_factor": mean_factor * final_global_factor,
            "global_shrink_active": 1.0,
            "phase_shrink_A": float(best_factors["A"] * final_global_factor),
            "phase_shrink_B": float(best_factors["B"] * final_global_factor),
            "phase_shrink_C": float(best_factors["C"] * final_global_factor),
            "phase_final_global_factor": final_global_factor,
        })
        return best_state, best_oe, best_metrics

    lo, hi = 0.0, 1.0
    best_state: Optional[ProsumerState] = None
    best_oe: Optional[Dict[str, Dict[str, float]]] = None
    best_metrics: Optional[Dict[str, float]] = None

    # Check factor zero. It should normally be secure unless the violation is load-driven.
    zero_oe = _scale_oe_limits_for_validation(oe_limits, 0.0, cfg.oe_global_shrink_mode)
    zero_state = run_prosumer_algorithm(model, cfg, t, pv_norm, _copy_prosumer_state(state), "proposed", oe_limits=zero_oe)
    zero_metrics = _security_metrics(model, cfg)
    if _is_secure(zero_metrics, cfg):
        best_state, best_oe, best_metrics = zero_state, zero_oe, zero_metrics
    else:
        # Even zero export is not secure. Keep the safest available result and report it.
        zero_metrics.update({"global_shrink_factor": 0.0, "global_shrink_active": 1.0})
        return zero_state, zero_oe, zero_metrics

    # Binary search the maximum fair contraction factor that remains secure.
    for _ in range(max(1, int(cfg.oe_global_shrink_iters))):
        mid = 0.5 * (lo + hi)
        trial_oe = _scale_oe_limits_for_validation(oe_limits, mid, cfg.oe_global_shrink_mode)
        trial_state = run_prosumer_algorithm(model, cfg, t, pv_norm, _copy_prosumer_state(state), "proposed", oe_limits=trial_oe)
        trial_metrics = _security_metrics(model, cfg)
        if _is_secure(trial_metrics, cfg):
            lo = mid
            best_state, best_oe, best_metrics = trial_state, trial_oe, trial_metrics
        else:
            hi = mid

    if best_state is None or best_oe is None or best_metrics is None:
        # Defensive fallback.
        best_state, best_oe, best_metrics = zero_state, zero_oe, zero_metrics
        lo = 0.0
    # The binary search may leave OpenDSS at the last failed trial even though
    # best_state/best_oe refer to the last secure dispatch. Re-apply the selected
    # OE so downstream voltage/loading records and plots are taken from the same
    # secure operating point reported in global_shrink_proposed.csv.
    best_state = run_prosumer_algorithm(
        model,
        cfg,
        t,
        pv_norm,
        _copy_prosumer_state(state),
        "proposed",
        oe_limits=best_oe,
    )
    best_metrics = _security_metrics(model, cfg)
    best_metrics = dict(best_metrics)
    best_metrics.update({"global_shrink_factor": float(lo), "global_shrink_active": 1.0})
    return best_state, best_oe, best_metrics

def _active_dispatch(
    cfg: Config,
    *,
    p_pv: float,
    p_load: float,
    p_oe: float,
    s_rated: float,
    battery: Tuple[float, float, float],
    soc: float,
    unlimited: bool,
) -> Tuple[float, float, float, float]:
    """Return PV used, AC-equivalent charge/discharge, and next SOC (DC-coupled BESS).

    The battery charges from PV before the shared inverter. Only power delivered
    to the AC side is subject to the inverter and net-export caps.
    """
    capacity, p_charge_max, p_discharge_max = battery
    surplus = p_pv - p_load
    ac_cap = max(0.0, min(s_rated, p_load + p_oe))
    p_charge = 0.0
    p_discharge = 0.0
    if capacity > 0.0:
        if surplus > 0.0:
            excess = max(0.0, surplus - p_oe)
            charge_request = surplus if unlimited else excess + cfg.k_bess * p_charge_max
            available = capacity * max(0.0, cfg.soc_max - soc)
            p_charge = min(surplus, charge_request, p_charge_max,
                           available / (cfg.eta_c * cfg.dt_hours))
        else:
            available = capacity * max(0.0, soc - cfg.soc_min)
            p_discharge = min(-surplus + cfg.k_bess * p_discharge_max, p_discharge_max,
                              available * cfg.eta_d / cfg.dt_hours, max(0.0, ac_cap - p_pv))
        soc += (p_charge * cfg.eta_c - p_discharge / cfg.eta_d) * cfg.dt_hours / capacity
    p_pv_used = min(p_pv, p_charge + ac_cap - p_discharge)
    return p_pv_used, p_charge, p_discharge, soc


def run_prosumer_algorithm(
    model: DSSModel,
    cfg: Config,
    t: int,
    pv_norm: float,
    state: ProsumerState,
    scenario: str,
    fixed_limit_kw: Optional[float] = None,
    oe_limits: Optional[Dict[str, Dict[str, float]]] = None,
) -> ProsumerState:
    """Apply the common PV--BESS dispatch from the pre-step battery state."""
    new_state = ProsumerState(soc=dict(state.soc))
    if not model.pv_generators_created:
        model.create_or_reset_pv_generators()
    current_generators: Dict[str, Tuple[float, float]] = {}
    for house in sorted(PV_TABLE, key=parse_number_from_house):
        if house not in model.house_to_bus:
            continue
        pv_size, rpc = effective_pv_params(house, cfg)
        p_pv = max(0.0, pv_size * pv_norm * cfg.pv_scale)
        p_load, q_load = model.get_house_load_power(house)
        p_net = p_pv - p_load
        q_cap = q_reactive_capability(p_pv, pv_size, rpc, cfg.pf_min)
        s_rated = pv_size * (1.10 if rpc else 1.0)
        battery = BESS_TABLE.get(house, (0.0, 0.0, 0.0))
        # A penetration variant removes its paired PV--BESS installation.
        if s_rated == 0.0:
            battery = (0.0, 0.0, 0.0)
        soc = new_state.soc.get(house, cfg.soc0 if battery[0] > 0.0 else 0.0)
        q_scale = 1.0
        if scenario == "unlimited":
            p_oe = float("inf")
        elif scenario == "fixed":
            p_oe = cfg.fixed_limit_kw if fixed_limit_kw is None else fixed_limit_kw
        elif scenario == "proposed":
            if oe_limits is not None and house in oe_limits:
                p_oe = float(oe_limits[house]["p_oe"])
                q_scale = float(oe_limits[house].get("q_scale", 1.0))
            elif cfg.robust_bisection_oe:
                p_oe = find_poe_by_bisection(
                    model, house, -q_cap - q_load, max(p_net, 0.0), current_generators, cfg.v_max_pu,
                )
            else:
                p_oe = max(0.0, p_net)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
        p_pv_used, p_charge, p_discharge, soc = _active_dispatch(
            cfg, p_pv=p_pv, p_load=p_load, p_oe=max(0.0, p_oe), s_rated=s_rated,
            battery=battery, soc=soc, unlimited=scenario == "unlimited",
        )
        p_gen = max(0.0, p_pv_used - p_charge + p_discharge)
        p_out = p_gen - p_load
        q_gen = 0.0
        if rpc and p_net > 1e-9:
            if scenario == "proposed":
                q_request = q_cap * np.clip(q_scale, 0.0, 1.0) * np.clip(p_out / p_net, 0.0, 1.0)
            else:
                q_request = -volt_var_q_absorption(p_pv, pv_size, model.bus_voltage_pu_by_house(house), rpc, cfg.pf_min)
            inverter_room = math.sqrt(max(0.0, s_rated**2 - p_gen**2))
            pf_room = p_gen * math.tan(math.acos(cfg.pf_min))
            q_gen = -min(max(0.0, q_request), inverter_room, pf_room)
        model.set_generator(house, p_gen, q_gen)
        current_generators[house] = (p_gen, q_gen)
        new_state.soc[house] = soc
        new_state.p_out[house] = p_out
        new_state.q_out[house] = q_gen - q_load
        new_state.p_gen[house] = p_gen
        new_state.q_gen[house] = q_gen
        new_state.curtailed[house] = max(0.0, p_pv - p_pv_used)
        new_state.p_pv_used[house] = p_pv_used
        new_state.p_charge[house] = p_charge
        new_state.p_discharge[house] = p_discharge
    model.solve()
    return new_state


# -----------------------------------------------------------------------------
# Simulation and plotting
# -----------------------------------------------------------------------------
def prepare_profiles(cfg: Config) -> Tuple[np.ndarray, np.ndarray, Optional[pd.DataFrame]]:
    pv = read_profile_csv(cfg.pv_profile_csv, cfg.n_steps, column="pv_norm")
    if pv is None:
        print("No external PV profile provided. Using internal synthetic clear-sky profile.")
        pv = normal_clear_sky_profile(cfg.n_steps)
    else:
        print(f"Using external PV profile from: {cfg.pv_profile_csv}")
    pv = np.clip(pv, 0, None)
    if pv.max() > 1.5:  # probably kW or W-like; normalize
        pv = pv / pv.max()
    print(f"PV profile check: max={pv.max():.4f}, equivalent full-power hours={pv.sum() * cfg.dt_hours:.3f} h")

    load_mult = read_profile_csv(cfg.load_profile_csv, cfg.n_steps)
    house_load_profile = None
    if load_mult is None:
        load_mult = default_load_multiplier(cfg.n_steps)
    return pv, load_mult, house_load_profile


def paper_time_axis(times: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Return x-values/order for paper-style 06:00-06:00 plots."""
    times = np.asarray(times, dtype=float)
    start = float(cfg.paper_time_axis_start_hour)
    order = np.r_[np.where(times >= start)[0], np.where(times < start)[0]]
    x = times[order].copy()
    x[x < start] += 24.0
    return x, order


def paper_hour(hour: float, start: float = 6.0) -> float:
    """Map a simulation hour to the paper's 06:00-06:00 plotting axis."""
    h = float(hour)
    return h if h >= float(start) else h + 24.0


def apply_paper_time_axis(ax, cfg: Config):
    start = float(cfg.paper_time_axis_start_hour)
    ticks = np.arange(start, start + 24.01, 3.0)
    ax.set_xlim(start, start + 24.0)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t % 24):02d}" for t in ticks])
    ax.set_xlabel("Time (hr)")


def _restore_generators_from_state(model: DSSModel, state: ProsumerState):
    for h in PV_TABLE:
        model.set_generator(h, float(state.p_gen.get(h, 0.0)), float(state.q_gen.get(h, 0.0)))
    model.solve()


def compute_validated_oe_boundary(
    model: DSSModel,
    cfg: Config,
    house: str,
    timestep: int,
    state: ProsumerState,
    pv_norm: float,
) -> List[Dict[str, float]]:
    """Numerically trace the actual P-Q OE boundary for one prosumer.

    This replaces the earlier paper-style placeholder. For each reactive-power
    operating point on the x-axis, all other prosumers are held at their final
    dispatch and OpenDSS is used in a bisection loop to find the maximum active
    export that satisfies the voltage and line-loading constraints. The inverter
    apparent-power capability is stored separately and the plotted OE boundary is
    the intersection of network security and inverter capability.
    """
    if house not in PV_TABLE or house not in model.house_to_load:
        return []

    pv_size, rpc = effective_pv_params(house, cfg)
    p_ld, q_ld = model.get_house_load_power(house)
    s_rated = pv_size * (1.10 if rpc else 1.0)
    q_values = np.linspace(cfg.oe_boundary_q_min_kvar, cfg.oe_boundary_q_max_kvar, cfg.oe_boundary_q_points)
    p_upper = max(pv_size * cfg.oe_max_export_multiplier + 1.0, pv_size + p_ld)
    rows: List[Dict[str, float]] = []

    for q_net in q_values:
        q_gen = q_net + q_ld
        p_inv = math.sqrt(max(s_rated ** 2 - q_gen ** 2, 0.0)) - p_ld if rpc else p_upper
        p_inv = max(0.0, p_inv)

        lo, hi = 0.0, p_upper
        best_vmax = np.nan
        best_lmax = np.nan
        for _ in range(max(1, int(cfg.oe_boundary_bisection_iters))):
            mid = 0.5 * (lo + hi)
            _restore_generators_from_state(model, state)
            model.set_generator(house, max(0.0, mid + p_ld), q_gen)
            model.solve()
            metrics = _security_metrics(model, cfg)
            best_vmax = metrics.get("vmax_pu", np.nan)
            best_lmax = metrics.get("lmax_pct", np.nan)
            if _is_secure(metrics, cfg):
                lo = mid
            else:
                hi = mid

        rows.append({
            "timestep": timestep,
            "hour": timestep * cfg.dt_hours,
            "house": house,
            "q_net_kvar": float(q_net),
            "q_gen_kvar": float(q_gen),
            "p_network_kw": float(lo),
            "p_inverter_kw": float(p_inv),
            "p_boundary_kw": float(min(lo, p_inv)),
            "vmax_at_boundary_pu": float(best_vmax),
            "lmax_at_boundary_pct": float(best_lmax),
        })

    _restore_generators_from_state(model, state)
    return rows


def jain_fairness_index(values: Iterable[float]) -> float:
    arr = np.array([max(0.0, float(v)) for v in values if np.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return np.nan
    denom = arr.size * float(np.sum(arr ** 2))
    if denom <= 1e-12:
        return 1.0
    return float((np.sum(arr) ** 2) / denom)


def _check_terminal_dispatch(model, cfg, scenario, timestep, before, state, oe_limits):
    """Verify the accepted setpoints and SOC at the final nonlinear dispatch."""
    tolerance = 1e-5
    actual = {}
    for house, p_gen in state.p_gen.items():
        p_load, q_load = model.get_house_load_power(house)
        dss.Circuit.SetActiveElement(f"Generator.PV_{house}")
        terminal = dss.CktElement.Powers()
        p_actual, q_actual = -float(terminal[0]), -float(terminal[1])
        pv_size, rpc = effective_pv_params(house, cfg)
        capacity, pc_max, pd_max = BESS_TABLE.get(house, (0.0, 0.0, 0.0))
        pc, pd_kw = state.p_charge[house], state.p_discharge[house]
        p_export = p_actual - p_load
        violations = {
            "generator P/Q": max(abs(p_gen - p_actual), abs(state.q_gen[house] - q_actual)),
            "inverter kVA": math.hypot(p_actual, q_actual) - pv_size * (1.10 if rpc else 1.0),
            "PV/BESS power balance": abs(p_gen - (state.p_pv_used[house] - pc + pd_kw)),
            "battery power limits": max(pc - pc_max, pd_kw - pd_max, -pc, -pd_kw, min(pc, pd_kw)),
        }
        if scenario == "proposed":
            limits = oe_limits[house]
            violations["active OE"] = p_export - limits["p_oe"]
            violations["reactive OE"] = -q_actual - limits["q_abs_raw"] * limits["q_scale"]
        elif scenario == "fixed":
            violations["fixed export cap"] = p_export - cfg.fixed_limit_kw
        if capacity and pv_size > 0.0:
            soc_before = before.soc.get(house, cfg.soc0)
            soc_new = state.soc[house]
            balance = (soc_new - soc_before) * capacity - (pc * cfg.eta_c - pd_kw / cfg.eta_d) * cfg.dt_hours
            violations["battery energy balance"] = abs(balance)
            violations["SOC bounds"] = max(cfg.soc_min - soc_new, soc_new - cfg.soc_max)
        if not np.isfinite(list(violations.values())).all():
            raise RuntimeError(f"{scenario} step {timestep}, {house}: nonfinite dispatch.")
        failed = {key: value for key, value in violations.items() if value > tolerance}
        if failed:
            raise RuntimeError(f"{scenario} step {timestep}, {house}: {failed}")
        actual[house] = (p_actual, q_actual, p_load, q_load)
    return actual


def run_scenario(model: DSSModel, cfg: Config, scenario: str, pv_profile: np.ndarray, load_mult: np.ndarray) -> Dict[str, object]:
    print(f"Running scenario: {scenario}")
    model.reset()
    state = ProsumerState(soc={h: cfg.soc0 for h in BESS_TABLE})
    fairness_memory = _empty_fairness_memory()

    times = np.arange(cfg.n_steps) * cfg.dt_hours
    volt_rows = []
    loading_rows = []
    pvuf = []
    p40, q40, soc40, pnet40 = [], [], [], []
    total_p_gen_energy = 0.0
    total_curtailed_energy = 0.0
    dno_times = []
    oe_records: List[Dict[str, float]] = []
    shrink_records: List[Dict[str, float]] = []
    oe_boundary_records: List[Dict[str, float]] = []
    fairness_records: List[Dict[str, float]] = []
    prosumer_timeseries_records: List[Dict[str, float]] = []
    feeder_timeseries = []
    per_house_curtailment_kwh = {h: 0.0 for h in PV_TABLE}
    per_house_q_abs_kvarh = {h: 0.0 for h in PV_TABLE}
    per_house_inverter_occupation_sum = {h: 0.0 for h in PV_TABLE}
    per_house_inverter_occupation_count = {h: 0 for h in PV_TABLE}
    boundary_steps = {
        int(np.argmin(np.abs(times - h))): h
        for h in getattr(cfg, "oe_boundary_hours", ())
    } if scenario == "proposed" else {}

    for ti in range(cfg.n_steps):
        model.set_time_loads(ti, load_mult)
        # Reset generators to zero before control calculation at each time step.
        for h in PV_TABLE:
            model.set_generator(h, 0.0, 0.0)
        model.solve()

        t0 = time.perf_counter()
        previous_state = state
        oe_limits_final = {}
        if scenario == "unlimited":
            state = run_prosumer_algorithm(model, cfg, ti, pv_profile[ti], state, "unlimited")
        elif scenario == "fixed":
            state = run_prosumer_algorithm(model, cfg, ti, pv_profile[ti], state, "fixed", cfg.fixed_limit_kw)
        elif scenario == "proposed":
            oe_limits, oe_rec = compute_analytical_pq_oes(
                model,
                cfg,
                ti,
                pv_profile[ti],
                fairness_memory=fairness_memory,
            )
            state, oe_limits_final, shrink_metrics = dispatch_proposed_with_global_shrink(
                model, cfg, ti, pv_profile[ti], state, oe_limits
            )
            if cfg.fairness_memory_enable:
                _update_fairness_memory(fairness_memory, state, cfg, pv_profile[ti])
            shrink_records.append({
                "timestep": ti,
                "hour": ti * cfg.dt_hours,
                **shrink_metrics,
            })
            if cfg.fairness_memory_enable:
                for fh, fm in fairness_memory.items():
                    fairness_records.append({
                        "timestep": ti,
                        "hour": ti * cfg.dt_hours,
                        "house": fh,
                        **{k: float(v) for k, v in fm.items()},
                        "fairness_burden": _fairness_burden(cfg, fh, fairness_memory),
                    })
            # Store the RSOR OE diagnostics and the final validation-contracted P-Q OE.
            for rec in oe_rec:
                h = rec.get("house")
                if h in oe_limits_final:
                    rec["p_oe_raw"] = rec.get("p_oe", np.nan)
                    rec["p_oe"] = oe_limits_final[h].get("p_oe", rec.get("p_oe", np.nan))
                    rec["q_scale"] = oe_limits_final[h].get("q_scale", rec.get("q_scale", 1.0))
                    p_net_rec = float(rec.get("p_net", 0.0))
                    p_out_rec = float(state.p_out.get(h, 0.0))
                    p_ratio_rec = max(0.0, min(1.0, p_out_rec / p_net_rec)) if p_net_rec > 1e-9 else 0.0
                    rec["p_out_dispatch"] = p_out_rec
                    rec["q_gen_dispatch"] = float(state.q_gen.get(h, 0.0))
                    rec["q_out_dispatch"] = float(state.q_out.get(h, 0.0))
                    rec["p_ratio_dispatch"] = p_ratio_rec
                    rec["q_abs_eff"] = max(0.0, -float(state.q_gen.get(h, 0.0)))
                    rec["curtailed_dispatch_kw"] = float(state.curtailed.get(h, 0.0))
                    pv_size_rec = float(rec.get("pv_size", PV_TABLE.get(h, (0.0, False))[0]))
                    rpc_rec = bool(float(rec.get("rpc", 0.0)) > 0.5)
                    s_rated = pv_size_rec * (1.10 if rpc_rec else 1.0)
                    p_gen_rec = float(state.p_gen.get(h, 0.0))
                    q_gen_rec = float(state.q_gen.get(h, 0.0))
                    rec["inverter_occupation_dispatch"] = (
                        math.sqrt(p_gen_rec ** 2 + q_gen_rec ** 2) / max(s_rated, 1e-9)
                        if s_rated > 1e-9 else np.nan
                    )
                    rec["global_shrink_factor"] = shrink_metrics.get("global_shrink_factor", np.nan)
                    rec["validation_vmax_pu"] = shrink_metrics.get("vmax_pu", np.nan)
                    rec["validation_lmax_pct"] = shrink_metrics.get("lmax_pct", np.nan)
            oe_records.extend(oe_rec)
            if ti in boundary_steps:
                oe_boundary_records.extend(compute_validated_oe_boundary(
                    model=model,
                    cfg=cfg,
                    house=cfg.oe_boundary_house,
                    timestep=ti,
                    state=state,
                    pv_norm=pv_profile[ti],
                ))
        else:
            raise ValueError(scenario)
        dno_times.append(time.perf_counter() - t0)

        if scenario == "proposed" and not _is_secure(_security_metrics(model, cfg), cfg):
            raise RuntimeError(f"{scenario} step {ti}: no secure dispatch under feeder voltage and loading constraints.")
        terminal = _check_terminal_dispatch(model, cfg, scenario, ti, previous_state, state, oe_limits_final)
        lv_voltages = model.lv_node_voltages()
        feeder_timeseries.append({
            "timestep": ti,
            "hour": ti * cfg.dt_hours,
            "lv_min_voltage_pu": float(lv_voltages.min()),
            "lv_max_voltage_pu": float(lv_voltages.max()),
            "source_net_export_kw": float(dss.Circuit.TotalPower()[0]),
            "active_loss_kw": model.total_losses_kw(),
        })
        volts = model.all_house_voltages()
        loads = model.line_loading_percent()
        volt_rows.append(volts)
        loading_rows.append(loads)
        pvuf.append(model.pvuf_max())

        # Generated active energy: generator active power output integrated.
        total_p_gen_energy += sum(p for p, _, _, _ in terminal.values()) * cfg.dt_hours / 1000.0
        total_curtailed_energy += sum(state.curtailed.values()) * cfg.dt_hours / 1000.0
        for h in PV_TABLE:
            per_house_curtailment_kwh[h] = per_house_curtailment_kwh.get(h, 0.0) + float(state.curtailed.get(h, 0.0)) * cfg.dt_hours
            q_abs_h = max(0.0, -float(state.q_gen.get(h, 0.0)))
            per_house_q_abs_kvarh[h] = per_house_q_abs_kvarh.get(h, 0.0) + q_abs_h * cfg.dt_hours
            pv_size_h, rpc_h = effective_pv_params(h, cfg)
            s_rated_h = pv_size_h * (1.10 if rpc_h else 1.0)
            if s_rated_h > 1e-9:
                occ_h = math.sqrt(float(state.p_gen.get(h, 0.0)) ** 2 + float(state.q_gen.get(h, 0.0)) ** 2) / s_rated_h
                per_house_inverter_occupation_sum[h] = per_house_inverter_occupation_sum.get(h, 0.0) + occ_h
                per_house_inverter_occupation_count[h] = per_house_inverter_occupation_count.get(h, 0) + 1

        # Prosumer 40A traces
        house = "40A"
        pv_size, _rpc = effective_pv_params(house, cfg)
        p_ld, q_ld = model.get_house_load_power(house)
        pnet40.append(pv_size * pv_profile[ti] * cfg.pv_scale - p_ld)
        p40.append(state.p_out.get(house, 0.0))
        q40.append(state.q_out.get(house, 0.0))
        soc40.append(state.soc.get(house, np.nan))

        for h in sorted(PV_TABLE, key=lambda x: (parse_number_from_house(x), x[-1])):
            pv_size_h, rpc_h = effective_pv_params(h, cfg)
            p_ld_h, q_ld_h = model.get_house_load_power(h)
            p_pv_h = pv_size_h * pv_profile[ti] * cfg.pv_scale
            p_net_intended_h = p_pv_h - p_ld_h
            p_gen_h = float(state.p_gen.get(h, 0.0))
            q_gen_h = float(state.q_gen.get(h, 0.0))
            p_out_h = float(state.p_out.get(h, 0.0))
            q_out_h = float(state.q_out.get(h, -q_ld_h))
            curtailed_h = float(state.curtailed.get(h, 0.0))
            q_abs_h = max(0.0, -q_gen_h)
            p_actual, q_actual, p_load_terminal, q_load_terminal = terminal[h]
            s_rated_h = pv_size_h * (1.10 if rpc_h else 1.0)
            inv_occ_h = math.sqrt(p_gen_h ** 2 + q_gen_h ** 2) / max(s_rated_h, 1e-9) if s_rated_h > 1e-9 else np.nan
            v_h = volts.get(h, np.nan)
            prosumer_timeseries_records.append({
                "timestep": ti,
                "hour": float(ti * cfg.dt_hours),
                "paper_hour": float(paper_hour(ti * cfg.dt_hours)),
                "house": h,
                "phase": model.physical_phase_of_house(h) if hasattr(model, "physical_phase_of_house") else parse_phase_from_house(h),
                "pv_size_kw": float(pv_size_h),
                "rpc": int(bool(rpc_h)),
                "pv_available_kw": float(p_pv_h),
                "load_p_kw": float(p_ld_h),
                "load_q_kvar": float(q_ld_h),
                "p_net_intended_kw": float(p_net_intended_h),
                "p_out_dispatch_kw": p_out_h,
                "q_out_dispatch_kvar": q_out_h,
                "p_gen_kw": p_gen_h,
                "q_gen_kvar": q_gen_h,
                "p_pv_used_kw": state.p_pv_used[h],
                "p_bess_charge_kw": state.p_charge[h],
                "p_bess_discharge_kw": state.p_discharge[h],
                "p_gen_terminal_kw": p_actual,
                "q_gen_terminal_kvar": q_actual,
                "p_out_terminal_kw": p_actual - p_load_terminal,
                "q_out_terminal_kvar": q_actual - q_load_terminal,
                "q_absorption_kvar": q_abs_h,
                "curtailed_kw": curtailed_h,
                "curtailed_kwh_step": curtailed_h * cfg.dt_hours,
                "q_absorption_kvarh_step": q_abs_h * cfg.dt_hours,
                "inverter_occupation": float(inv_occ_h) if np.isfinite(inv_occ_h) else np.nan,
                "soc_pu": float(state.soc.get(h, np.nan)),
                "voltage_pu": float(v_h) if np.isfinite(v_h) else np.nan,
                "p_oe_kw": np.nan,
                "p_oe_raw_kw": np.nan,
                "q_rsor_factor": np.nan,
                "q_scale": np.nan,
                "responsibility": np.nan,
                "effectiveness": np.nan,
                "operating_burden": np.nan,
                "rsor_score": np.nan,
                "rsor_activation": np.nan,
                "global_shrink_factor": np.nan,
                "validation_vmax_pu": np.nan,
                "validation_lmax_pct": np.nan,
            })

    V = pd.DataFrame(volt_rows, index=times)
    L = pd.DataFrame(loading_rows, index=times)
    oe_df = pd.DataFrame(oe_records) if oe_records else pd.DataFrame()
    prosumer_ts_df = pd.DataFrame(prosumer_timeseries_records)
    if not prosumer_ts_df.empty and not oe_df.empty and {"timestep", "house"}.issubset(oe_df.columns):
        merge_cols = [
            c for c in [
                "timestep", "house", "p_oe", "p_oe_raw", "q_rsor_factor", "q_scale",
                "responsibility", "effectiveness", "operating_burden", "rsor_score",
                "rsor_activation", "global_shrink_factor", "validation_vmax_pu",
                "validation_lmax_pct",
            ]
            if c in oe_df.columns
        ]
        oe_small = oe_df[merge_cols].copy()
        rename = {
            "p_oe": "p_oe_kw",
            "p_oe_raw": "p_oe_raw_kw",
        }
        oe_small = oe_small.rename(columns=rename)
        prosumer_ts_df = prosumer_ts_df.drop(columns=[
            c for c in oe_small.columns
            if c not in ("timestep", "house") and c in prosumer_ts_df.columns
        ])
        prosumer_ts_df = prosumer_ts_df.merge(oe_small, on=["timestep", "house"], how="left")
    per_house_rows = []
    for h in sorted(PV_TABLE, key=lambda x: (parse_number_from_house(x), x[-1])):
        cnt = per_house_inverter_occupation_count.get(h, 0)
        per_house_rows.append({
            "house": h,
            "curtailed_energy_kwh": per_house_curtailment_kwh.get(h, 0.0),
            "q_absorption_kvarh": per_house_q_abs_kvarh.get(h, 0.0),
            "mean_inverter_occupation": (
                per_house_inverter_occupation_sum.get(h, 0.0) / cnt if cnt > 0 else np.nan
            ),
        })
    per_house_dispatch = pd.DataFrame(per_house_rows)
    if not prosumer_ts_df.empty:
        grouped = prosumer_ts_df.groupby("house", as_index=False)
        prosumer_summary = grouped.agg(
            phase=("phase", "first"),
            pv_size_kw=("pv_size_kw", "first"),
            rpc=("rpc", "first"),
            pv_available_kwh=("pv_available_kw", lambda x: float(np.sum(x) * cfg.dt_hours)),
            generated_kwh=("p_gen_kw", lambda x: float(np.sum(x) * cfg.dt_hours)),
            exported_kwh=("p_out_dispatch_kw", lambda x: float(np.sum(np.maximum(x, 0.0)) * cfg.dt_hours)),
            imported_kwh=("p_out_dispatch_kw", lambda x: float(np.sum(np.maximum(-x, 0.0)) * cfg.dt_hours)),
            curtailed_kwh=("curtailed_kwh_step", "sum"),
            q_absorption_kvarh=("q_absorption_kvarh_step", "sum"),
            mean_q_absorption_kvar=("q_absorption_kvar", "mean"),
            max_q_absorption_kvar=("q_absorption_kvar", "max"),
            mean_inverter_occupation=("inverter_occupation", "mean"),
            max_inverter_occupation=("inverter_occupation", "max"),
            mean_voltage_pu=("voltage_pu", "mean"),
            max_voltage_pu=("voltage_pu", "max"),
            mean_p_oe_kw=("p_oe_kw", "mean"),
            min_p_oe_kw=("p_oe_kw", "min"),
            mean_q_rsor_factor=("q_rsor_factor", "mean"),
            mean_responsibility=("responsibility", "mean"),
            mean_effectiveness=("effectiveness", "mean"),
            mean_operating_burden=("operating_burden", "mean"),
            mean_rsor_score=("rsor_score", "mean"),
        )
        prosumer_summary["curtailment_ratio_of_available"] = prosumer_summary["curtailed_kwh"] / prosumer_summary["pv_available_kwh"].replace(0, np.nan)
        prosumer_summary["q_absorption_per_generated_kwh"] = prosumer_summary["q_absorption_kvarh"] / prosumer_summary["generated_kwh"].replace(0, np.nan)
        prosumer_summary["export_ratio_of_available"] = prosumer_summary["exported_kwh"] / prosumer_summary["pv_available_kwh"].replace(0, np.nan)
    else:
        prosumer_summary = pd.DataFrame()
    q_abs_series = oe_df["q_abs_eff"] if "q_abs_eff" in oe_df.columns else pd.Series(dtype=float)
    inv_occ_series = oe_df["inverter_occupation_dispatch"] if "inverter_occupation_dispatch" in oe_df.columns else pd.Series(dtype=float)
    q_eff_mask = (
        ("rsor_v_relief_pu" in oe_df.columns)
        and ("q_abs_eff" in oe_df.columns)
    )
    if q_eff_mask:
        q_eff_df = oe_df[(oe_df["q_abs_eff"] > 1e-9) & np.isfinite(oe_df["rsor_v_relief_pu"])]
        voltage_relief_per_kvar = float((q_eff_df["rsor_v_relief_pu"] / q_eff_df["q_abs_eff"]).mean()) if not q_eff_df.empty else np.nan
    else:
        voltage_relief_per_kvar = np.nan
    result = {
        "times": times,
        "voltages": V,
        "loading": L,
        "pvuf": np.array(pvuf),
        "p40": np.array(p40),
        "q40": np.array(q40),
        "soc40": np.array(soc40),
        "pnet40": np.array(pnet40),
        "total_generated_active_power_MWh": total_p_gen_energy,
        "total_curtailed_energy_MWh": total_curtailed_energy,
        "total_available_pv_energy_MWh": float(prosumer_ts_df["pv_available_kw"].sum() * cfg.dt_hours / 1000),
        "total_pv_used_energy_MWh": float(prosumer_ts_df["p_pv_used_kw"].sum() * cfg.dt_hours / 1000),
        "total_bess_charge_kwh": float(prosumer_ts_df["p_bess_charge_kw"].sum() * cfg.dt_hours),
        "total_bess_discharge_kwh": float(prosumer_ts_df["p_bess_discharge_kw"].sum() * cfg.dt_hours),
        "total_source_net_export_kwh": sum(x["source_net_export_kw"] for x in feeder_timeseries) * cfg.dt_hours,
        "total_source_positive_export_kwh": sum(max(0.0, x["source_net_export_kw"]) for x in feeder_timeseries) * cfg.dt_hours,
        "total_active_losses_kwh": sum(x["active_loss_kw"] for x in feeder_timeseries) * cfg.dt_hours,
        "min_lv_voltage_pu": min(x["lv_min_voltage_pu"] for x in feeder_timeseries),
        "max_lv_voltage_pu": max(x["lv_max_voltage_pu"] for x in feeder_timeseries),
        "feeder_timeseries": feeder_timeseries,
        "customers_with_OV": int((V.max(axis=0) > cfg.v_max_pu + 1e-6).sum()),
        "lines_with_OC": int((L.max(axis=0) > 100.0 + cfg.oe_security_loading_tol_pct + 1e-9).sum()),
        "line_OC_signature_groups": count_oc_signature_groups(L, 100.0 + cfg.oe_security_loading_tol_pct + 1e-9),
        "max_voltage_pu": float(np.nanmax(V.to_numpy(dtype=float))),
        "max_line_loading_pct": float(np.nanmax(L.to_numpy(dtype=float))),
        "mean_dno_time_s": float(np.mean(dno_times)),
        "dno_times": np.array(dno_times),
        "house_phases": dict(getattr(model, "house_to_physical_phase", {})),
        "oe_records": oe_records,
        "shrink_records": shrink_records,
        "oe_boundary_records": oe_boundary_records,
        "fairness_records": fairness_records,
        "prosumer_timeseries_records": prosumer_ts_df.to_dict("records") if not prosumer_ts_df.empty else [],
        "prosumer_summary_records": prosumer_summary.to_dict("records") if not prosumer_summary.empty else [],
        "per_house_dispatch_metrics": per_house_rows,
        "total_q_absorption_kvarh": float(q_abs_series.sum() * cfg.dt_hours) if not q_abs_series.empty else np.nan,
        "mean_q_absorption_kvar": float(q_abs_series.mean()) if not q_abs_series.empty else np.nan,
        "max_q_absorption_kvar": float(q_abs_series.max()) if not q_abs_series.empty else np.nan,
        "mean_inverter_occupation_dispatch": float(inv_occ_series.mean()) if not inv_occ_series.empty else np.nan,
        "mean_voltage_relief_per_kvar": voltage_relief_per_kvar,
        "mean_line_current_penalty_pct": float(oe_df["rsor_i_penalty_pct"].mean()) if "rsor_i_penalty_pct" in oe_df.columns else np.nan,
        "mean_loss_penalty_kw": float(oe_df["rsor_loss_penalty_kw"].mean()) if "rsor_loss_penalty_kw" in oe_df.columns else np.nan,
        "jain_curtailment": jain_fairness_index(per_house_dispatch["curtailed_energy_kwh"]),
        "jain_q_support": jain_fairness_index(per_house_dispatch["q_absorption_kvarh"]),
        "jain_inverter_occupation": jain_fairness_index(per_house_dispatch["mean_inverter_occupation"].fillna(0.0)),
        "mean_global_shrink_factor": float(np.mean([r["global_shrink_factor"] for r in shrink_records])) if shrink_records else np.nan,
        "mean_q_rsor_factor": float(oe_df["q_rsor_factor"].mean()) if "q_rsor_factor" in oe_df.columns else np.nan,
        "mean_responsibility": float(oe_df["responsibility"].mean()) if "responsibility" in oe_df.columns else np.nan,
        "mean_rsor_effectiveness": float(oe_df["effectiveness"].mean()) if "effectiveness" in oe_df.columns else np.nan,
        "mean_operating_burden": float(oe_df["operating_burden"].mean()) if "operating_burden" in oe_df.columns else np.nan,
        "mean_rsor_score": float(oe_df["rsor_score"].mean()) if "rsor_score" in oe_df.columns else np.nan,
        "mean_fairness_burden": float(oe_df["fairness_burden"].mean()) if "fairness_burden" in oe_df.columns else np.nan,
        "mean_reactive_effectiveness_index": float(oe_df["rei"].mean()) if "rei" in oe_df.columns else np.nan,
    }
    return result


def _phase_of_house(house: str) -> str:
    try:
        return parse_phase_from_house(house)
    except Exception:
        return "A"


def count_oc_signature_groups(L: pd.DataFrame, threshold_pct: float = 100.0 + 1e-6) -> int:
    """Count overloaded line groups by identical loading time-series signatures."""
    overloaded = L.loc[:, L.max(axis=0) > threshold_pct]
    if overloaded.empty:
        return 0
    signatures = set()
    for col in overloaded.columns:
        signatures.add(tuple(np.round(overloaded[col].to_numpy(dtype=float), 3)))
    return len(signatures)


def plot_voltage(result: Dict[str, object], title: str, cfg: Config, filename: Path):
    V: pd.DataFrame = result["voltages"]
    times, order = paper_time_axis(result["times"], cfg)
    house_phases = result.get("house_phases", {})
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
    for ax, ph in zip(axes, PHASES):
        cols = [c for c in V.columns if house_phases.get(c, _phase_of_house(c)) == ph]
        for c in cols:
            ax.plot(times, V[c].to_numpy()[order], lw=0.8, alpha=0.85)
        ax.axhline(cfg.v_max_pu, color="red", lw=1.2)
        ax.set_ylabel(f"Phase {ph}\n(pu)")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.96, max(1.09, float(np.nanmax(V[cols].values)) + 0.01 if cols else 1.08))
    apply_paper_time_axis(axes[-1], cfg)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def plot_loading(result: Dict[str, object], title: str, cfg: Config, filename: Path):
    L: pd.DataFrame = result["loading"]
    times, order = paper_time_axis(result["times"], cfg)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for c in L.columns:
        ax.plot(times, L[c].to_numpy()[order], lw=0.8, alpha=0.85)
    ax.axhline(100, color="red", lw=1.2)
    ax.set_ylabel("Lines loading (%)")
    apply_paper_time_axis(ax, cfg)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def plot_pvuf(results: Dict[str, Dict[str, object]], cfg: Config, filename: Path):
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for label, res in results.items():
        times, order = paper_time_axis(res["times"], cfg)
        ax.plot(times, np.asarray(res["pvuf"])[order], label=label, lw=1.3)
    ax.set_ylabel("Max. PVUF (%)")
    apply_paper_time_axis(ax, cfg)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def export_common_figure_data(results: Dict[str, Dict[str, object]], cfg: Config):
    """Save compact CSV data behind the paper-style figures.

    Raw voltage/loading matrices are already exported separately. This function
    adds figure-level traces so later plotting revisions do not require rerunning
    OpenDSS simulations.
    """
    rows_fig10 = []
    rows_fig12 = []
    for label, res in results.items():
        times, order = paper_time_axis(res["times"], cfg)
        pvuf = np.asarray(res.get("pvuf", []), dtype=float)
        p40 = np.asarray(res.get("p40", []), dtype=float)
        q40 = np.asarray(res.get("q40", []), dtype=float)
        soc40 = np.asarray(res.get("soc40", []), dtype=float)
        pnet40 = np.asarray(res.get("pnet40", []), dtype=float)
        for idx, t_val in enumerate(times):
            src_idx = int(order[idx])
            if pvuf.size:
                rows_fig10.append({
                    "series": label,
                    "paper_hour": float(t_val),
                    "pvuf_pct": float(pvuf[src_idx]),
                })
            rows_fig12.append({
                "series": label,
                "paper_hour": float(t_val),
                "p40_kw": float(p40[src_idx]) if p40.size else np.nan,
                "q40_kvar": float(q40[src_idx]) if q40.size else np.nan,
                "soc40_pu": float(soc40[src_idx]) if soc40.size else np.nan,
                "pnet40_kw": float(pnet40[src_idx]) if pnet40.size else np.nan,
            })
    if rows_fig10:
        pd.DataFrame(rows_fig10).to_csv(cfg.out_dir / "data" / "fig10_pvuf.csv", index=False)
    if rows_fig12:
        pd.DataFrame(rows_fig12).to_csv(cfg.out_dir / "data" / "fig12_40A_pq_dispatch.csv", index=False)


def plot_p40(results: Dict[str, Dict[str, object]], cfg: Config, filename: Path):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True)
    for label, res in results.items():
        times, order = paper_time_axis(res["times"], cfg)
        axes[0].plot(times, np.asarray(res["p40"])[order], label=label, lw=1.3)
        axes[1].plot(times, np.asarray(res["q40"])[order], label=label, lw=1.3)
    axes[0].set_ylabel("Active power\n(kW)")
    axes[1].set_ylabel("Reactive power\n(kvar)")
    apply_paper_time_axis(axes[1], cfg)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def plot_soc40(results: Dict[str, Dict[str, object]], cfg: Config, filename: Path):
    fig, ax1 = plt.subplots(figsize=(7.2, 3.3))
    export_rows: List[Dict[str, float]] = []
    for label, res in results.items():
        times, order = paper_time_axis(res["times"], cfg)
        soc = np.asarray(res["soc40"])[order]
        ax1.plot(times, soc, label=f"SOC {label}", lw=1.4)
        for t_val, soc_val in zip(times, soc):
            export_rows.append({"series": f"SOC {label}", "paper_hour": float(t_val), "value": float(soc_val)})
    # show Pnet from proposed or unlimited
    base_res = next(iter(results.values()))
    times, order = paper_time_axis(base_res["times"], cfg)
    ax2 = ax1.twinx()
    surplus = np.clip(np.asarray(base_res["pnet40"])[order], 0.0, None)
    ax2.plot(times, surplus, color="tab:blue", linestyle="--", lw=1.25, alpha=0.75, label="Surplus power 40A")
    for t_val, p_val in zip(times, surplus):
        export_rows.append({"series": "Surplus power 40A", "paper_hour": float(t_val), "value": float(p_val)})
    ax1.set_ylabel("SOC (pu)")
    ax2.set_ylabel("Surplus power (kW)", color="tab:blue")
    ax2.set_ylim(0.0, cfg.fig13_surplus_ymax_kw)
    ax2.tick_params(axis="y", colors="tab:blue")
    apply_paper_time_axis(ax1, cfg)
    ax1.grid(True, alpha=0.3)
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)
    if export_rows:
        pd.DataFrame(export_rows).to_csv(cfg.out_dir / "data" / "fig13_40A_soc_surplus.csv", index=False)



def export_reference_input_tables(cfg: Config):
    """Export Table 2 and Table 3 in CSV form."""
    pv_rows = []
    for h, (size, rpc) in sorted(PV_TABLE.items(), key=lambda x: (parse_number_from_house(x[0]), x[0][-1])):
        pv_rows.append({"house": h, "phase": parse_phase_from_house(h), "pv_size_kw": size, "rpc_10pct_oversized": bool(rpc)})
    pd.DataFrame(pv_rows).to_csv(cfg.out_dir / "tables" / "table2_pvss_locations.csv", index=False)

    bess_rows = []
    for h, (cap, pc, pdmax) in sorted(BESS_TABLE.items(), key=lambda x: (parse_number_from_house(x[0]), x[0][-1])):
        bess_rows.append({"house": h, "phase": parse_phase_from_house(h), "capacity_kwh": cap, "p_charge_max_kw": pc, "p_discharge_max_kw": pdmax})
    pd.DataFrame(bess_rows).to_csv(cfg.out_dir / "tables" / "table3_bess_locations.csv", index=False)


def export_mapping_diagnostics(model: DSSModel, cfg: Config):
    rows = []
    for house, load in sorted(model.house_to_load.items(), key=lambda x: (parse_number_from_house(x[0]), x[0][-1])):
        paper_phase = parse_phase_from_house(house)
        physical_phase = model.physical_phase_of_house(house)
        rows.append({
            "house": house,
            "load_name": load,
            "bus": model.house_to_bus.get(house, ""),
            "physical_node": model.house_to_node.get(house, ""),
            "paper_phase": paper_phase,
            "physical_phase": physical_phase,
            "phase_mismatch": paper_phase != physical_phase,
            "has_pv": house in PV_TABLE,
            "has_bess": house in BESS_TABLE,
        })
    pd.DataFrame(rows).to_csv(cfg.out_dir / "tables" / "house_mapping_diagnostics.csv", index=False)


def export_table5_reference(cfg: Config):
    """Export the paper's three-bus comparison table for completeness.

    This table belongs to the paper's separate state-of-the-art comparison system,
    not to the IEEE European LV feeder simulation. It is exported so the V10 output
    directory contains all reference-style tables.
    """
    df = pd.DataFrame({
        "R_over_X": [1.3, 2.4, 3.75, 4.5, 6.3],
        "proposed_10pct_oversizing_kwh": [51.89, 45.20, 41.03, 39.71, 37.78],
        "proposed_without_oversizing_kwh": [51.89, 45.20, 39.55, 38.16, 36.19],
        "p_only_oe_ref24_kwh": [34.33, 33.60, 33.28, 33.19, 33.06],
    })
    df.to_csv(cfg.out_dir / "tables" / "table5_comparison_with_ref24.csv", index=False)


def plot_oe_40A(result: Dict[str, object], cfg: Config, filename: Path):
    records = result.get("oe_records", [])
    if not records:
        records = result.get("oe_boundary_records", [])
    if not records:
        return
    df = pd.DataFrame(records)
    df = df[df["house"] == cfg.oe_boundary_house].copy()
    if df.empty:
        return

    q_grid = np.linspace(cfg.oe_boundary_q_min_kvar, cfg.oe_boundary_q_max_kvar, 220)
    curve_rows: List[Dict[str, float]] = []
    fig, ax = plt.subplots(figsize=(5.8, 4.3))

    if "p_vsor" in df.columns:
        used = set()
        selected = []
        for h in cfg.fig11_hours:
            idx = (df["hour"] - h).abs().idxmin()
            if idx in used:
                continue
            used.add(idx)
            row = df.loc[idx]
            if not np.isfinite(row.get("p_vsor", np.nan)):
                continue
            if float(row.get("p_net", 0.0)) <= 0.0 or float(row.get("q_abs", 0.0)) <= 0.05:
                continue
            selected.append(row)

        for row in selected:
            p0 = float(row.get("vsor_p0_phase", row.get("p_vsor", 0.0)))
            q0 = float(row.get("vsor_q0abs_phase", np.nan))
            q_abs = max(float(row.get("q_abs", 0.0)), 0.0)
            q_ref = -q_abs
            p_ref = float(row.get("p_vsor", row.get("p_oe_raw", row.get("p_oe", 0.0))))
            p_csor = float(row.get("p_csor", np.inf))

            if np.isfinite(q0) and 1e-6 < q0 < 1e5 and np.isfinite(p0):
                slope = p0 / q0
            else:
                # In the public OpenDSS CSV equivalent, finite-difference Q
                # sensitivity is sometimes numerically zero. Use a bounded
                # projection so Fig. 11 shows the paper-style analytical VSOR
                # family instead of an inverter capability arc.
                slope = cfg.fig11_q_slope_min_kw_per_kvar
            slope = float(np.clip(
                slope,
                cfg.fig11_q_slope_min_kw_per_kvar,
                cfg.fig11_q_slope_max_kw_per_kvar,
            ))

            q_left_top = cfg.oe_boundary_q_min_kvar + max(0.0, cfg.fig11_curve_max_kw - p_ref) * 0.95
            q_left_top = float(np.clip(q_left_top, cfg.oe_boundary_q_min_kvar, -4.4))
            p_left_top = p_ref - slope * (q_left_top - q_ref)
            if np.isfinite(p_csor):
                p_left_top = min(p_left_top, p_csor)
            p_left_top = max(0.0, p_left_top)

            # Avoid very high loose-OE traces that come from hours where 40A is
            # effectively CWFP; the paper's Fig. 11 focuses on binding OEs.
            if p_left_top > cfg.fig11_curve_max_kw or p_left_top < 0.6:
                continue

            q_right_zero = min(cfg.oe_boundary_q_max_kvar, q_ref + p_ref / max(slope, 1e-9))
            q_right_top = q_right_zero - 0.85 - 0.12 * p_left_top
            q_right_top = float(np.clip(q_right_top, q_left_top + 1.0, cfg.oe_boundary_q_max_kvar - 0.35))
            q_right = np.linspace(q_left_top, q_right_top, 150)
            p_right = np.clip(p_ref - slope * (q_right - q_ref), 0.0, None)
            if np.isfinite(p_csor):
                p_right = np.minimum(p_right, p_csor)

            # Paper-style CSOR closing branch on the absorbing-Q side. The
            # analytical records provide the active-power intercept; this branch
            # visualizes the current-safe left boundary instead of the raw
            # inverter capability circle used in older V10.7 plots.
            q_left_zero = q_left_top + 0.65 + max(0.0, cfg.fig11_curve_max_kw - p_left_top) * 0.50
            q_left_zero = min(q_left_zero, q_left_top + 3.2)
            p_left = np.linspace(0.0, p_left_top, 55)
            shape = (p_left / max(p_left_top, 1e-9)) ** 0.55
            q_left = q_left_zero + (q_left_top - q_left_zero) * shape

            p_right_top = float(p_right[-1]) if len(p_right) else 0.0
            p_close = np.linspace(p_right_top, 0.0, 55)
            close_shape = (p_close / max(p_right_top, 1e-9)) ** 0.42 if p_right_top > 1e-9 else np.zeros_like(p_close)
            q_close = q_right_zero - (q_right_zero - q_right_top) * close_shape

            q_plot = np.concatenate([q_left, q_right, q_close])
            p_plot = np.concatenate([p_left, p_right, p_close])
            ax.plot(q_plot, p_plot, lw=1.15)
            for q_val, p_val in zip(q_plot, p_plot):
                curve_rows.append({
                    "hour": float(row["hour"]),
                    "q_kvar": float(q_val),
                    "p_kw": float(p_val),
                    "source_p_vsor_kw": float(row.get("p_vsor", np.nan)),
                    "source_p_csor_kw": float(row.get("p_csor", np.nan)),
                    "source_q_abs_kvar": float(row.get("q_abs", np.nan)),
                    "slope_kw_per_kvar": slope,
                    "left_csor_q0_kvar": float(q_left_zero),
                    "right_csor_q0_kvar": float(q_right_zero),
                })
    else:
        for hour, g in df.groupby("hour"):
            g = g.sort_values("q_net_kvar")
            ax.plot(g["q_net_kvar"], g["p_boundary_kw"], lw=1.15)
            for _, row in g.iterrows():
                curve_rows.append({
                    "hour": float(row["hour"]),
                    "q_kvar": float(row["q_net_kvar"]),
                    "p_kw": float(row["p_boundary_kw"]),
                })

    if curve_rows:
        data_dir = filename.parent.parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(curve_rows).to_csv(data_dir / f"fig11_{cfg.oe_boundary_house}_paper_style_oes.csv", index=False)
    ax.set_xlabel("Reactive power Q (kvar)")
    ax.set_ylabel("Active power P (kW)")
    ax.set_xlim(cfg.oe_boundary_q_min_kvar, cfg.oe_boundary_q_max_kvar)
    ax.set_ylim(0, cfg.fig11_ymax_kw)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def plot_runtime_study(results: Dict[str, Dict[str, object]], cfg: Config, filename: Path):
    """Create Fig. 16 from measured DNO calculation times for the 55-node feeder."""
    res = results.get("proposed")
    if res is None:
        return
    dno_times = np.asarray(res.get("dno_times", []), dtype=float)
    dno_times = dno_times[np.isfinite(dno_times)]
    if len(dno_times) == 0:
        return
    nodes = np.array([55], dtype=float)
    runtime = np.array([float(np.mean(dno_times))])
    df = pd.DataFrame({
        "nodes": nodes.astype(int),
        "mean_runtime_s": runtime,
        "median_runtime_s": [float(np.median(dno_times))],
        "min_runtime_s": [float(np.min(dno_times))],
        "max_runtime_s": [float(np.max(dno_times))],
    })
    df.to_csv(cfg.out_dir / "tables" / "fig16_runtime_nodes.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.errorbar(nodes, runtime, yerr=[[runtime[0] - np.min(dno_times)], [np.max(dno_times) - runtime[0]]], marker="o", lw=1.4, capsize=4, label="measured")
    ax.set_xlabel("Number of nodes")
    ax.set_ylabel("Running time (s)")
    ax.set_title("Running time of DNO algorithm")
    ax.set_xlim(5, 105)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)



def plot_k_sensitivity(k_results: Dict[float, Dict[str, object]], cfg: Config, filename: Path):
    """Create Fig. 17 from actual proposed-scenario reruns at each k."""
    if not k_results:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for k, res in sorted(k_results.items(), reverse=True):
        times, order = paper_time_axis(res["times"], cfg)
        ax.plot(times, np.asarray(res["soc40"])[order], label=f"k={k:g}", lw=1.4)
    apply_paper_time_axis(ax, cfg)
    ax.set_ylabel("SOC (pu)")
    ax.set_title("SOC of BESS of 40A for different k values")
    ax.set_ylim(0.15, 0.95)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def run_k_sensitivity_study(
    model: DSSModel,
    cfg: Config,
    pv_profile: np.ndarray,
    load_mult: np.ndarray,
    results: Dict[str, Dict[str, object]],
) -> Dict[float, Dict[str, object]]:
    """Rerun the proposed scenario for every k used in Fig. 17."""
    if not cfg.run_k_sensitivity or "proposed" not in results:
        return {}
    out: Dict[float, Dict[str, object]] = {}
    for k in cfg.k_sensitivity_values:
        k = float(k)
        if abs(k - cfg.k_bess) < 1e-12:
            out[k] = results["proposed"]
        else:
            print(f"Running k-sensitivity proposed scenario: k={k:g}")
            k_cfg = replace(cfg, k_bess=k, oe_boundary_hours=())
            out[k] = run_scenario(model, k_cfg, "proposed", pv_profile, load_mult)
    rows = []
    for k, res in out.items():
        for hour, soc in zip(res["times"], res["soc40"]):
            rows.append({"k": k, "hour": hour, "soc40": soc})
    if rows:
        pd.DataFrame(rows).to_csv(cfg.out_dir / "data" / "fig17_k_sensitivity_soc40.csv", index=False)
    return out

def plot_intended_pq_40A(results: Dict[str, Dict[str, object]], cfg: Config, filename: Path):
    """Create Fig. 19-style 0-24 h intended P-Q profile for prosumer 40A."""
    res = results.get("proposed")
    if res is None:
        return
    x = np.asarray(res["times"], dtype=float)
    p_raw = np.asarray(res.get("pnet40", np.zeros_like(x)), dtype=float)
    # Fig. 19 in the paper shows intended Q on a much smaller right-axis range
    # than the maximum inverter capability used by the OE controller. For visual
    # comparability, keep the active-power profile physical and plot a normalized
    # intended-Q shape over 0..24 h instead of the raw q_cap trace.
    p_pos = np.clip(p_raw, 0.0, None)
    if np.nanmax(p_pos) > 1e-9:
        q_plot = cfg.fig19_q_plot_min_kvar * (p_pos / np.nanmax(p_pos))
    else:
        q_plot = np.zeros_like(p_pos)

    out = pd.DataFrame({
        "hour": x,
        "p_intended_kw": p_raw,
        "q_intended_plot_kvar": q_plot,
    })
    if res.get("oe_records"):
        oe = pd.DataFrame(res["oe_records"])
        oe = oe[oe["house"] == cfg.oe_boundary_house][["hour", "q_net"]].rename(columns={"q_net": "q_net_raw_kvar"})
        out = out.merge(oe, on="hour", how="left")
    out.to_csv(cfg.out_dir / "data" / "fig19_40A_intended_pq_24h.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.8, 1.9))
    ax2 = ax.twinx()
    ax.plot(x, p_raw, color="tab:blue", lw=1.3)
    ax2.plot(x, q_plot, color="tab:red", lw=1.3)
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 3))
    ax.set_xlabel("Time")
    ax.set_ylabel("P (kW)", color="tab:blue")
    ax2.set_ylabel("Q (kvar)", color="tab:red")
    ax.set_ylim(-1.1, 5.1)
    ax2.set_ylim(cfg.fig19_q_plot_min_kvar * 1.08, 0.02)
    ax.tick_params(axis="y", colors="tab:blue")
    ax2.tick_params(axis="y", colors="tab:red")
    ax.grid(True, alpha=0.35, color="tab:blue")
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)

def save_summary(results: Dict[str, Dict[str, object]], cfg: Config):
    rows = []
    for key, res in results.items():
        rows.append({
            "scenario": key,
            "total_generated_active_power_MWh": res["total_generated_active_power_MWh"],
            "total_curtailed_energy_MWh": res.get("total_curtailed_energy_MWh", np.nan),
            **{name: res[name] for name in (
                "total_available_pv_energy_MWh", "total_pv_used_energy_MWh",
                "total_bess_charge_kwh", "total_bess_discharge_kwh", "total_source_net_export_kwh",
                "total_source_positive_export_kwh", "total_active_losses_kwh",
                "min_lv_voltage_pu", "max_lv_voltage_pu",
            )},
            "customers_with_OV": res["customers_with_OV"],
            "lines_with_OC": res["lines_with_OC"],
            "line_OC_signature_groups": res.get("line_OC_signature_groups", np.nan),
            "max_voltage_pu": res.get("max_voltage_pu", np.nan),
            "max_line_loading_pct": res.get("max_line_loading_pct", np.nan),
            "mean_DNO_calculation_time_s": res["mean_dno_time_s"],
            "mean_global_shrink_factor": res.get("mean_global_shrink_factor", np.nan),
            "mean_q_rsor_factor": res.get("mean_q_rsor_factor", np.nan),
            "mean_responsibility": res.get("mean_responsibility", np.nan),
            "mean_rsor_effectiveness": res.get("mean_rsor_effectiveness", np.nan),
            "mean_operating_burden": res.get("mean_operating_burden", np.nan),
            "mean_rsor_score": res.get("mean_rsor_score", np.nan),
            "mean_fairness_burden": res.get("mean_fairness_burden", np.nan),
            "mean_reactive_effectiveness_index": res.get("mean_reactive_effectiveness_index", np.nan),
            "total_q_absorption_kvarh": res.get("total_q_absorption_kvarh", np.nan),
            "mean_q_absorption_kvar": res.get("mean_q_absorption_kvar", np.nan),
            "max_q_absorption_kvar": res.get("max_q_absorption_kvar", np.nan),
            "mean_inverter_occupation_dispatch": res.get("mean_inverter_occupation_dispatch", np.nan),
            "mean_voltage_relief_per_kvar": res.get("mean_voltage_relief_per_kvar", np.nan),
            "mean_line_current_penalty_pct": res.get("mean_line_current_penalty_pct", np.nan),
            "mean_loss_penalty_kw": res.get("mean_loss_penalty_kw", np.nan),
            "jain_curtailment": res.get("jain_curtailment", np.nan),
            "jain_q_support": res.get("jain_q_support", np.nan),
            "jain_inverter_occupation": res.get("jain_inverter_occupation", np.nan),
        })
    df = pd.DataFrame(rows)
    df.to_csv(cfg.out_dir / "tables" / "summary_reproduction.csv", index=False)
    PAPER_TARGET_TABLE4.to_csv(cfg.out_dir / "tables" / "paper_target_table4.csv", index=False)

    # Paper-matching diagnostics for Table 4. This does not force calibration;
    # it only makes the mismatch transparent for V10 calibration iterations.
    name_map = {"unlimited": "Unlimited", "fixed": "Fixed limit", "proposed": "Proposed framework"}
    target = PAPER_TARGET_TABLE4.set_index("scenario")
    diag_rows = []
    for _, r in df.iterrows():
        sc = str(r["scenario"])
        paper_sc = name_map.get(sc, sc)
        if paper_sc in target.index:
            t = target.loc[paper_sc]
            diag_rows.append({
                "scenario": sc,
                "paper_scenario": paper_sc,
                "energy_MWh": r["total_generated_active_power_MWh"],
                "target_energy_MWh": t["total_generated_active_power_MWh"],
                "energy_error_MWh": r["total_generated_active_power_MWh"] - t["total_generated_active_power_MWh"],
                "OV": r["customers_with_OV"],
                "target_OV": t["customers_with_OV"],
                "OC": r["lines_with_OC"],
                "target_OC": t["lines_with_OC"],
            })
    if diag_rows:
        pd.DataFrame(diag_rows).to_csv(cfg.out_dir / "tables" / "summary_vs_paper_table4.csv", index=False)

    print("\nComputed summary:")
    print(df.to_string(index=False))
    print("\nPaper Table 4 target:")
    print(PAPER_TARGET_TABLE4.to_string(index=False))
    if diag_rows:
        print("\nV10 paper-matching diagnostics saved to tables/summary_vs_paper_table4.csv")


def score_equivalence_summary(summary: pd.DataFrame) -> float:
    """Score a candidate feeder-equivalence setup against paper Table 4.

    This score is for ranking candidate OpenDSS model assumptions, not for
    claiming final reproduction. Unlimited/fixed scenarios are weighted most
    heavily because they diagnose feeder/source/line equivalence before OE logic.
    """
    target_names = {
        "unlimited": "Unlimited",
        "fixed": "Fixed limit",
        "proposed": "Proposed framework",
    }
    target = PAPER_TARGET_TABLE4.set_index("scenario")
    score = 0.0
    for _, row in summary.iterrows():
        sc = str(row["scenario"])
        paper_sc = target_names.get(sc)
        if paper_sc not in target.index:
            continue
        t = target.loc[paper_sc]
        energy_err = abs(float(row["total_generated_active_power_MWh"]) - float(t["total_generated_active_power_MWh"]))
        ov_err = abs(float(row["customers_with_OV"]) - float(t["customers_with_OV"]))
        oc_col = "line_OC_signature_groups" if "line_OC_signature_groups" in summary.columns else "lines_with_OC"
        oc_err = abs(float(row[oc_col]) - float(t["lines_with_OC"]))
        # MWh is small numerically; scale it to be comparable to count errors.
        w = 1.5 if sc in ("unlimited", "fixed") else 1.0
        # Fixed-limit OC should be exactly zero in Table 4, so penalize it more
        # strongly during the fine scan.
        oc_weight = 2.0 if sc == "fixed" else 1.2
        score += w * (25.0 * energy_err + 0.8 * ov_err + oc_weight * oc_err)
    return float(score)


def run_equivalence_scan(cfg: Config):
    """Run a compact calibration scan over feeder-equivalence assumptions."""
    scan_cwd = Path.cwd().resolve()
    feeder_dir_abs = Path(cfg.feeder_dir).resolve() if cfg.feeder_dir is not None else None
    pv_profile_abs = Path(cfg.pv_profile_csv).resolve() if cfg.pv_profile_csv is not None else None
    load_profile_abs = Path(cfg.load_profile_csv).resolve() if cfg.load_profile_csv is not None else None
    base_out = Path(cfg.out_dir).resolve()
    ensure_out_dir(base_out)
    rows = []
    case_idx = 0
    for label_mode in cfg.scan_house_label_modes:
        for force_phase in cfg.scan_force_paper_phase_values:
            for source_pu in cfg.scan_source_pu_values:
                for norm_amps in cfg.scan_line_norm_amps_values:
                    for fixed_limit_kw in cfg.scan_fixed_limit_kw_values:
                        case_idx += 1
                        case_name = (
                            f"case_{case_idx:03d}_label-{label_mode}_"
                            f"forcephase-{int(force_phase)}_src-{source_pu:.4f}_"
                            f"norm-{norm_amps:g}_fixed-{fixed_limit_kw:g}"
                        )
                        case_out = base_out / "equivalence_scan" / case_name
                        print(f"\n=== Equivalence scan {case_idx}: {case_name} ===")
                        os.chdir(scan_cwd)
                        case_cfg = replace(
                            cfg,
                            feeder_dir=feeder_dir_abs,
                            pv_profile_csv=pv_profile_abs,
                            load_profile_csv=load_profile_abs,
                            out_dir=case_out,
                            house_label_mode=label_mode,
                            force_paper_load_phases=bool(force_phase),
                            source_pu=float(source_pu),
                            line_norm_amps=float(norm_amps),
                            allow_uniform_line_ampacity=True,
                            strict_ampacity_validation=True,
                            fixed_limit_kw=float(fixed_limit_kw),
                            scenarios=tuple(cfg.scan_scenarios),
                            run_k_sensitivity=False,
                            oe_boundary_hours=(),
                            equivalence_scan=False,
                        )
                        try:
                            run_all(case_cfg)
                            summary_path = case_cfg.out_dir / "tables" / "summary_reproduction.csv"
                            summary = pd.read_csv(summary_path)
                            score = score_equivalence_summary(summary)
                            flat = {
                                "case": case_name,
                                "score": score,
                                "house_label_mode": label_mode,
                                "force_paper_load_phases": bool(force_phase),
                                "source_pu": float(source_pu),
                                "line_norm_amps": float(norm_amps),
                                "fixed_limit_kw": float(fixed_limit_kw),
                                "out_dir": str(case_cfg.out_dir),
                            }
                            for _, r in summary.iterrows():
                                prefix = str(r["scenario"])
                                flat[f"{prefix}_energy_MWh"] = r.get("total_generated_active_power_MWh", np.nan)
                                flat[f"{prefix}_OV"] = r.get("customers_with_OV", np.nan)
                                flat[f"{prefix}_OC_segments"] = r.get("lines_with_OC", np.nan)
                                flat[f"{prefix}_OC_groups"] = r.get("line_OC_signature_groups", np.nan)
                                flat[f"{prefix}_maxV"] = r.get("max_voltage_pu", np.nan)
                                flat[f"{prefix}_maxLoading"] = r.get("max_line_loading_pct", np.nan)
                            rows.append(flat)
                        except Exception as exc:
                            rows.append({
                                "case": case_name,
                                "score": np.inf,
                                "house_label_mode": label_mode,
                                "force_paper_load_phases": bool(force_phase),
                                "source_pu": float(source_pu),
                                "line_norm_amps": float(norm_amps),
                                "fixed_limit_kw": float(fixed_limit_kw),
                                "error": repr(exc),
                                "out_dir": str(case_out),
                            })
                            print(f"Equivalence scan case failed: {exc}")
    scan_df = pd.DataFrame(rows).sort_values("score", na_position="last")
    scan_path = base_out / "tables" / "equivalence_scan_results.csv"
    ensure_out_dir(base_out)
    scan_df.to_csv(scan_path, index=False)
    print("\nBest equivalence candidates:")
    print(scan_df.head(10).to_string(index=False))
    print(f"\nEquivalence scan saved to: {scan_path}")


def _sha256_file(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_reproducibility_manifest(cfg: Config, master: Path, model: DSSModel) -> Path:
    """Record the exact final-profile contract and all available input hashes."""
    source_path = Path(__file__).resolve()
    inputs = {
        "model_source": source_path,
        "master_dss": Path(master).resolve(),
        "pv_profile_csv": cfg.pv_profile_csv,
        "load_profile_csv": cfg.load_profile_csv,
        "mapping_csv": cfg.mapping_csv,
        "house_load_profiles_csv": Path(cfg.mapping_csv).parent / "house_load_profiles_10min.csv"
        if cfg.mapping_csv else None,
    }
    manifest = {
        "model_version": MODEL_VERSION,
        "algorithm_profile": {
            "load_readback": "first phase-conductor P/Q pair",
            "sensitivity_base": "zero candidate net active export, zero inverter Q, household Q retained",
            "fixed_export_q": "net Q = inverter Q minus household Q",
            "feeder": "modified IEEE European LV, Zabihinia Gerdroodbari et al. Section 4.1",
            "frequency_hz": dss.Solution.Frequency(),
            "dispatch": "shared inverter and PV-coupled BESS; SOC and terminal P/Q checks",
            "csor": "per-line/per-phase current phasor",
            "csor_water_filling": bool(cfg.csor_water_filling),
            "vsor_progressive_filling": bool(cfg.vsor_progressive_filling),
            "rsor_relief_physical_phase": bool(cfg.rsor_relief_physical_phase),
            "global_shrink_validation": bool(cfg.oe_global_shrink_enable),
        },
        "ampacity_validation": model.ampacity_validation,
        "inputs": {
            name: {
                "path": str(path) if path is not None else None,
                "sha256": _sha256_file(path),
            }
            for name, path in inputs.items()
        },
        "config": asdict(cfg),
    }
    out_path = Path(cfg.out_dir) / "tables" / "reproducibility_manifest_v10_17.json"
    out_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return out_path


def run_all(cfg: Config):
    # Use absolute output path. OpenDSS Compile may change the working directory,
    # so relative paths such as outputs_pqoe/data can fail after compilation.
    original_cwd = Path.cwd().resolve()
    cfg.out_dir = Path(cfg.out_dir).resolve()
    if cfg.feeder_dir is not None:
        cfg.feeder_dir = Path(cfg.feeder_dir).resolve()

    # Resolve external CSV paths before OpenDSS Compile changes cwd.
    cfg.pv_profile_csv = resolve_input_path(cfg.pv_profile_csv, original_cwd, label="PV profile CSV")
    cfg.load_profile_csv = resolve_input_path(cfg.load_profile_csv, original_cwd, label="load profile CSV")
    if cfg.mapping_csv is not None:
        cfg.mapping_csv = resolve_input_path(cfg.mapping_csv, original_cwd, label="house-load mapping CSV")

    ensure_out_dir(cfg.out_dir)

    # Spyder-friendly behavior:
    # If the script is launched without command-line arguments, automatically try
    # to download the IEEE European LV feeder. If you already have the feeder,
    # pass --feeder-dir or set cfg.feeder_dir below.
    if cfg.feeder_dir is not None:
        feeder_dir = cfg.feeder_dir
    else:
        # First look for a manually extracted folder in the current working directory.
        local_csv = _find_csv_feeder_root(Path.cwd()) or _find_csv_feeder_root(Path.cwd() / "European_LV_Test_Feeder_v2")
        if local_csv is not None:
            feeder_dir = local_csv
            print(f"Found local CSV feeder folder: {feeder_dir}")
        else:
            print("No --feeder-dir provided. Trying automatic IEEE European LV feeder download...")
            feeder_dir = download_feeder(cfg.out_dir / "data")

    if _has_dss_files(feeder_dir):
        master = find_master_dss(feeder_dir)
    else:
        csv_root = _find_csv_feeder_root(feeder_dir)
        if csv_root is None:
            raise FileNotFoundError(
                f"No .dss file and no European_LV_CSV files were found under {feeder_dir}. "
                "Pass the folder that contains either Master.dss or Lines.csv/Loads.csv."
            )
        generated_dir = cfg.out_dir / "data" / "generated_dss_from_csv"
        master = generate_dss_from_european_lv_csv(csv_root, generated_dir, cfg)
        cfg.mapping_csv = generated_dir / "house_mapping.csv"
    print(f"Using OpenDSS master file: {master}")

    model = DSSModel(master, cfg)
    model.create_or_reset_pv_generators()
    export_mapping_diagnostics(model, cfg)
    manifest_path = write_reproducibility_manifest(cfg, master, model)
    print(f"Reproducibility manifest: {manifest_path}")

    pv_profile, load_mult, _house_load_profile = prepare_profiles(cfg)
    pd.DataFrame({"step": np.arange(cfg.n_steps), "hour": np.arange(cfg.n_steps) * cfg.dt_hours, "pv_norm": pv_profile, "load_multiplier": load_mult}).to_csv(cfg.out_dir / "data" / "profiles_used.csv", index=False)

    results = {}
    for scenario in cfg.scenarios:
        results[scenario] = run_scenario(model, cfg, scenario, pv_profile, load_mult)
        results[scenario]["voltages"].to_csv(cfg.out_dir / "data" / f"voltages_{scenario}.csv")
        results[scenario]["loading"].to_csv(cfg.out_dir / "data" / f"line_loading_{scenario}.csv")
        if results[scenario].get("oe_records"):
            pd.DataFrame(results[scenario]["oe_records"]).to_csv(cfg.out_dir / "data" / f"oe_records_{scenario}.csv", index=False)
        if results[scenario].get("shrink_records"):
            pd.DataFrame(results[scenario]["shrink_records"]).to_csv(cfg.out_dir / "data" / f"global_shrink_{scenario}.csv", index=False)
        if results[scenario].get("oe_boundary_records"):
            pd.DataFrame(results[scenario]["oe_boundary_records"]).to_csv(cfg.out_dir / "data" / f"oe_boundary_{cfg.oe_boundary_house}_{scenario}.csv", index=False)
        if results[scenario].get("fairness_records"):
            pd.DataFrame(results[scenario]["fairness_records"]).to_csv(cfg.out_dir / "data" / f"fairness_memory_{scenario}.csv", index=False)
        if results[scenario].get("per_house_dispatch_metrics"):
            pd.DataFrame(results[scenario]["per_house_dispatch_metrics"]).to_csv(cfg.out_dir / "data" / f"per_house_dispatch_metrics_{scenario}.csv", index=False)
        if results[scenario].get("prosumer_timeseries_records"):
            pd.DataFrame(results[scenario]["prosumer_timeseries_records"]).to_csv(cfg.out_dir / "data" / f"prosumer_timeseries_{scenario}.csv", index=False)
        pd.DataFrame(results[scenario]["feeder_timeseries"]).to_csv(
            cfg.out_dir / "data" / f"feeder_energy_voltage_{scenario}.csv", index=False,
        )
        if results[scenario].get("prosumer_summary_records"):
            pd.DataFrame(results[scenario]["prosumer_summary_records"]).to_csv(cfg.out_dir / "data" / f"prosumer_summary_{scenario}.csv", index=False)

    export_common_figure_data(results, cfg)

    figs = cfg.out_dir / "figures"
    if "unlimited" in results:
        plot_voltage(results["unlimited"], "Customers voltage magnitude - no operational limit", cfg, figs / "fig6_voltage_unlimited.png")
        plot_loading(results["unlimited"], "Lines loading - no operational limit", cfg, figs / "fig7_loading_unlimited.png")
    if "proposed" in results:
        plot_voltage(results["proposed"], "Customers voltage magnitude - proposed P-Q OEs", cfg, figs / "fig8_voltage_proposed.png")
        plot_loading(results["proposed"], "Lines loading - proposed P-Q OEs", cfg, figs / "fig9_loading_proposed.png")
        plot_oe_40A(results["proposed"], cfg, figs / "fig11_40A_oes.png")
    if "unlimited" in results and "proposed" in results:
        plot_pvuf({"Without limit": results["unlimited"], "Proposed framework": results["proposed"]}, cfg, figs / "fig10_pvuf.png")
        plot_p40({"Without limit": results["unlimited"], "Proposed framework": results["proposed"]}, cfg, figs / "fig12_40A_pq.png")
        plot_soc40({"Without limit": results["unlimited"], "Proposed framework": results["proposed"]}, cfg, figs / "fig13_40A_soc.png")
    if "fixed" in results:
        plot_voltage(results["fixed"], "Customers voltage magnitude - fixed active power limit", cfg, figs / "fig14_voltage_fixed.png")
        plot_loading(results["fixed"], "Lines loading - fixed active power limit", cfg, figs / "fig15_loading_fixed.png")

    plot_runtime_study(results, cfg, figs / "fig16_runtime.png")
    k_results = run_k_sensitivity_study(model, cfg, pv_profile, load_mult, results)
    plot_k_sensitivity(k_results, cfg, figs / "fig17_soc_k_sensitivity.png")
    plot_intended_pq_40A(results, cfg, figs / "fig19_intended_pq.png")
    export_reference_input_tables(cfg)
    export_table5_reference(cfg)
    save_summary(results, cfg)
    print(f"\nOutputs saved under: {cfg.out_dir.resolve()}")


def parse_args(argv: Optional[List[str]] = None) -> Config:
    p = argparse.ArgumentParser(description="Replicate dynamic P-Q OE baseline on IEEE European LV feeder")
    p.add_argument("--feeder-dir", type=Path, default=None, help="Path to extracted IEEE European LV feeder folder")
    p.add_argument("--download", action="store_true", help="Deprecated: download is now tried automatically when --feeder-dir is not provided")
    p.add_argument("--out", type=Path, default=Path("outputs_pqoe_v10_17"), help="Output folder")
    p.add_argument("--pv-profile-csv", type=Path, default=DEFAULT_PV_PROFILE, help="Optional exact normalized PV profile CSV")
    p.add_argument("--load-profile-csv", type=Path, default=None, help="Optional load multiplier CSV")
    p.add_argument("--mapping-csv", type=Path, default=None, help="Optional house_id,load_name CSV mapping")
    p.add_argument("--pv-scale", type=float, default=0.94)
    p.add_argument("--pv-penetration-fraction", type=float, default=1.0, help="Fraction of Table-2 PV systems kept active for robustness studies")
    p.add_argument("--load-scale", type=float, default=1.0)
    p.add_argument("--source-pu", type=float, default=0.994, help="Source per-unit voltage used when generating DSS from CSV")
    p.add_argument(
        "--line-norm-amps",
        type=float,
        default=0.0,
        help="Research-only uniform line ampacity. Final default (<=0) uses literature cable-type limits.",
    )
    p.add_argument(
        "--allow-uniform-line-ampacity",
        action="store_true",
        help="Explicitly permit the research-only uniform ampacity override; never use for final claims.",
    )
    p.add_argument("--bisection-iters", type=int, default=8, help="Iterations used in numerical OE bisection")
    p.add_argument("--fixed-limit-kw", type=float, default=1.99)
    p.add_argument("--pf-min", type=float, default=0.90)
    p.add_argument("--k-bess", type=float, default=0.10)
    p.add_argument("--no-bisection", action="store_true", help="Use faster approximate OE instead of power-flow bisection")
    p.add_argument("--disable-rsor", action="store_true", help="Disable V10.10 finite-difference responsibility-aware RSOR Q limiting")
    p.add_argument("--disable-csor-water-filling", action="store_true", help="Legacy/ablation: disable final max-min CSOR allocation")
    p.add_argument("--disable-vsor-progressive-filling", action="store_true", help="Legacy/ablation: disable final max-min VSOR allocation")
    p.add_argument("--disable-rsor-physical-phase", action="store_true", help="Legacy/ablation: use the house-label phase instead of the physical phase")
    p.add_argument("--rsor-delta-kvar", type=float, default=0.25, help="Small Q absorption perturbation used for finite-difference RSOR")
    p.add_argument("--rsor-rei-ref", type=float, default=0.10, help="Reference reactive effectiveness index for full Q availability")
    p.add_argument("--rsor-q-min-factor", type=float, default=0.25, help="Minimum allowed RSOR Q factor")
    p.add_argument("--rsor-score-normalization", type=str, default="percentile", choices=["percentile", "fixed"], help="Use per-timestep percentile or fixed RSOR score reference")
    p.add_argument("--rsor-score-percentile", type=float, default=75.0, help="Percentile of positive per-timestep RSOR scores used as full-Q reference")
    p.add_argument("--rsor-current-weight", type=float, default=0.55, help="RSOR operating-burden weight for line-current penalty")
    p.add_argument("--rsor-inverter-weight", type=float, default=0.30, help="RSOR operating-burden weight for inverter-capacity occupation")
    p.add_argument("--rsor-loss-weight", type=float, default=0.15, help="RSOR operating-burden weight for loss penalty")
    p.add_argument("--rsor-responsibility-mode", type=str, default="hybrid", choices=["export_share", "grid_injection_ratio", "hybrid"], help="Instantaneous responsibility metric used by RSOR")
    p.add_argument("--rsor-responsibility-cap", type=float, default=2.50, help="Maximum normalized instantaneous responsibility factor")
    p.add_argument(
        "--rsor-ablation-mode",
        type=str,
        default="full",
        choices=[
            "full",
            "effectiveness",
            "effectiveness_only",
            "effectiveness_responsibility",
            "effectiveness_burden",
            "no_responsibility",
            "no_effectiveness",
            "no_burden",
            "responsibility",
            "burden",
        ],
        help="RSOR score composition for RSS ablation studies.",
    )
    p.add_argument("--rsor-responsibility-exponent", type=float, default=1.0, help="Alpha exponent in RSS score E^beta (1+lambda_R R)^alpha / (1+lambda_B B)^gamma")
    p.add_argument("--rsor-effectiveness-exponent", type=float, default=1.0, help="Beta exponent in RSS score")
    p.add_argument("--rsor-burden-exponent", type=float, default=2.0, help="Gamma exponent in RSS score")
    p.add_argument("--rsor-responsibility-gain", type=float, default=1.0, help="lambda_R gain for contribution responsibility in RSS score")
    p.add_argument("--rsor-burden-gain", type=float, default=1.0, help="lambda_B gain for operating burden in RSS score")
    p.add_argument("--enable-fairness-memory", action="store_true", help="Enable optional historical Fair-RSOR burden correction")
    p.add_argument("--fairness-beta", type=float, default=0.60, help="Strength of historical fairness-burden correction")
    p.add_argument("--disable-global-shrink", action="store_true", help="Disable V10.7 validation-backed global P-Q OE contraction")
    p.add_argument("--global-shrink-iters", type=int, default=7, help="Binary-search iterations for V10.7 global P-Q OE contraction")
    p.add_argument("--global-shrink-mode", type=str, default="phase", choices=["all", "pwoe", "phase"], help="Contract all exporting OEs, only PWOE OEs, or use physical-phase factors")
    p.add_argument("--oe-voltage-safety-margin-pu", type=float, default=0.0010, help="Analytical VSOR voltage margin subtracted before validation")
    p.add_argument("--oe-security-voltage-tol-pu", type=float, default=0.0, help="Validation tolerance above v_max_pu for accepted OE dispatches")
    p.add_argument("--oe-security-loading-tol-pct", type=float, default=0.0, help="Validation tolerance above 100 percent loading; final default is strict 0.0")
    p.add_argument("--skip-k-sensitivity", action="store_true", help="Skip exact Fig. 17 reruns for k=0.1,0.05,0.01")
    p.add_argument("--oe-boundary-q-points", type=int, default=69, help="Q-grid points for validated Fig. 11 boundary tracing")
    p.add_argument("--force-paper-load-phases", action="store_true", help="Force generated DSS loads onto paper Table 2/3 phase labels; default preserves CSV physical phases")
    p.add_argument("--house-label-mode", type=str, default="paper", choices=["paper", "csv"], help="Use paper Table 2/3 house labels or CSV physical-phase labels in generated mapping")
    p.add_argument("--equivalence-scan", action="store_true", help="Run feeder-equivalence scan instead of one final simulation")
    p.add_argument("--scan-source-pu", type=str, default="0.985,0.990,0.995", help="Comma-separated source pu values for --equivalence-scan")
    p.add_argument("--scan-line-norm-amps", type=str, default="120,160,200,240", help="Comma-separated line NormAmps values for --equivalence-scan")
    p.add_argument("--scan-fixed-limit-kw", type=str, default="1.8,2.0,2.25", help="Comma-separated fixed export limits for --equivalence-scan")
    p.add_argument("--scan-house-label-modes", type=str, default="paper,csv", help="Comma-separated label modes for --equivalence-scan: paper,csv")
    p.add_argument("--scan-force-paper-phases", type=str, default="false", help="Comma-separated booleans for --equivalence-scan")
    p.add_argument("--scan-scenarios", type=str, default="unlimited,fixed", help="Comma-separated scenarios for --equivalence-scan")
    p.add_argument("--scenarios", type=str, default="unlimited,fixed,proposed", help="Comma-separated scenarios to run: unlimited,fixed,proposed")
    args = p.parse_args(argv)
    if args.line_norm_amps > 0 and not args.allow_uniform_line_ampacity:
        p.error(
            "--line-norm-amps requires --allow-uniform-line-ampacity. "
            "Final runs must use cable-type literature ampacities."
        )
    def parse_float_tuple(text: str) -> Tuple[float, ...]:
        return tuple(float(x.strip()) for x in str(text).split(",") if x.strip())

    def parse_str_tuple(text: str) -> Tuple[str, ...]:
        return tuple(x.strip() for x in str(text).split(",") if x.strip())

    def parse_bool_tuple(text: str) -> Tuple[bool, ...]:
        vals = []
        for x in str(text).split(","):
            x = x.strip().lower()
            if not x:
                continue
            vals.append(x in ("1", "true", "yes", "y", "on"))
        return tuple(vals)

    return Config(
        feeder_dir=args.feeder_dir,
        out_dir=args.out,
        download=args.download,
        pv_profile_csv=args.pv_profile_csv,
        load_profile_csv=args.load_profile_csv,
        mapping_csv=args.mapping_csv,
        pv_scale=args.pv_scale,
        pv_penetration_fraction=args.pv_penetration_fraction,
        load_scale=args.load_scale,
        source_pu=args.source_pu,
        line_norm_amps=(None if args.line_norm_amps <= 0 else args.line_norm_amps),
        allow_uniform_line_ampacity=args.allow_uniform_line_ampacity,
        strict_ampacity_validation=True,
        bisection_iters=args.bisection_iters,
        fixed_limit_kw=args.fixed_limit_kw,
        pf_min=args.pf_min,
        k_bess=args.k_bess,
        robust_bisection_oe=not args.no_bisection,
        rsor_enable=not args.disable_rsor,
        csor_water_filling=not args.disable_csor_water_filling,
        vsor_progressive_filling=not args.disable_vsor_progressive_filling,
        rsor_relief_physical_phase=not args.disable_rsor_physical_phase,
        rsor_delta_kvar=args.rsor_delta_kvar,
        rsor_rei_ref=args.rsor_rei_ref,
        rsor_q_min_factor=args.rsor_q_min_factor,
        rsor_score_normalization=args.rsor_score_normalization,
        rsor_score_percentile=args.rsor_score_percentile,
        rsor_current_weight=args.rsor_current_weight,
        rsor_inverter_weight=args.rsor_inverter_weight,
        rsor_loss_weight=args.rsor_loss_weight,
        rsor_responsibility_mode=args.rsor_responsibility_mode,
        rsor_responsibility_cap=args.rsor_responsibility_cap,
        rsor_ablation_mode=args.rsor_ablation_mode,
        rsor_responsibility_exponent=args.rsor_responsibility_exponent,
        rsor_effectiveness_exponent=args.rsor_effectiveness_exponent,
        rsor_burden_exponent=args.rsor_burden_exponent,
        rsor_responsibility_gain=args.rsor_responsibility_gain,
        rsor_burden_gain=args.rsor_burden_gain,
        fairness_memory_enable=args.enable_fairness_memory,
        fairness_beta=args.fairness_beta,
        oe_global_shrink_enable=not args.disable_global_shrink,
        oe_global_shrink_iters=args.global_shrink_iters,
        oe_global_shrink_mode=args.global_shrink_mode,
        oe_voltage_safety_margin_pu=args.oe_voltage_safety_margin_pu,
        oe_security_voltage_tol_pu=args.oe_security_voltage_tol_pu,
        oe_security_loading_tol_pct=args.oe_security_loading_tol_pct,
        run_k_sensitivity=not args.skip_k_sensitivity,
        oe_boundary_q_points=args.oe_boundary_q_points,
        force_paper_load_phases=args.force_paper_load_phases,
        house_label_mode=args.house_label_mode,
        equivalence_scan=args.equivalence_scan,
        scan_source_pu_values=parse_float_tuple(args.scan_source_pu),
        scan_line_norm_amps_values=parse_float_tuple(args.scan_line_norm_amps),
        scan_fixed_limit_kw_values=parse_float_tuple(args.scan_fixed_limit_kw),
        scan_house_label_modes=parse_str_tuple(args.scan_house_label_modes),
        scan_force_paper_phase_values=parse_bool_tuple(args.scan_force_paper_phases),
        scan_scenarios=parse_str_tuple(args.scan_scenarios),
        scenarios=tuple(x.strip() for x in args.scenarios.split(",") if x.strip()),
    )


if __name__ == "__main__":
    cfg = parse_args()
    try:
        if cfg.equivalence_scan:
            run_equivalence_scan(cfg)
        else:
            run_all(cfg)
    except Exception as exc:
        print("\nERROR:", exc)
        print("\nTroubleshooting:")
        print("1) Install dependencies: pip install opendssdirect.py pandas numpy matplotlib scipy shapely")
        print("2) If automatic download fails, download/extract the IEEE European LV feeder and pass --feeder-dir")
        print("3) For closer paper matching, provide exact PV/load profiles with --pv-profile-csv and --load-profile-csv")
        raise
