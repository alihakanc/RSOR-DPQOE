"""Optional independent integration of 200 archived or freshly simulated household and feeder histories."""

import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd


def integrate(open_file):
    folder = "outputs_pqoe_v10_17_full_monte_carlo"
    samples = pd.read_csv(
        open_file(f"{folder}/suite_tables/monte_carlo_full_samples.csv")
    )
    pairs = []
    for s in samples.itertuples():
        row = {
            "sample_id": s.sample_id,
            "pv_factor": s.pv_factor,
            "load_factor": s.load_factor,
        }
        for method, sub in [("base", "base_samples"), ("rsor", "samples")]:
            case = f"{folder}/{sub}/{s.sample_id}/data"
            pv = pd.read_csv(
                open_file(f"{case}/prosumer_timeseries_proposed.csv"),
                usecols=[
                    "timestep",
                    "house",
                    "p_pv_used_kw",
                    "p_gen_kw",
                    "q_gen_terminal_kvar",
                ],
            )
            feeder = pd.read_csv(
                open_file(f"{case}/feeder_energy_voltage_proposed.csv")
            )
            lines = pd.read_csv(
                open_file(f"{case}/line_loading_proposed.csv"), index_col=0
            )
            if (
                len(pv) != 7200
                or pv.groupby("timestep").house.nunique().min() != 50
                or len(feeder) != 144
                or lines.shape != (144, 905)
            ):
                raise ValueError(f"Incomplete 144-step daily records: {case}")
            values = {
                "pv_used_mwh": pv.p_pv_used_kw.sum() / 6000,
                "pv_bess_ac_mwh": pv.p_gen_kw.sum() / 6000,
                "q_absorption_kvarh": -pv.q_gen_terminal_kvar.clip(upper=0).sum() / 6,
                "net_export_kwh": feeder.source_net_export_kw.sum() / 6,
                "active_losses_kwh": feeder.active_loss_kw.sum() / 6,
                "peak_loading_pct": lines.max().max(),
            }
            row.update({method + "_" + k: v for k, v in values.items()})
        pairs.append(row)
    return pd.DataFrame(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Original v10.17 ZIP or a directory containing outputs_pqoe_v10_17_full_monte_carlo",
    )
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.source.is_file():
        with zipfile.ZipFile(a.source) as archive:
            df = integrate(lambda name: archive.open("v10.17_Makale_Arsivi/" + name))
    else:
        df = integrate(lambda name: a.source / name)
    df.to_csv(a.output, index=False)
