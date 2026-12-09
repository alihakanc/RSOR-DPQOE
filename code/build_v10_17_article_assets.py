"""Build every v10.17 result asset used by the article.

Inputs are restricted to v10.17 deterministic, experiment-suite, and
Monte Carlo outputs.  The builder never falls back to v10.13 data.  It creates
eight article figures (including two corrected conceptual figures), seven
result tables, supporting/reference tables, LaTeX fragments, numeric-claim
macros, and an auditable source manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
DEFAULT_DETERMINISTIC = ROOT.parent / "outputs_pqoe_v10_17"
DEFAULT_SUITE = ROOT.parent / "outputs_pqoe_v10_17_article_suite"
DEFAULT_MC = ROOT.parent / "outputs_pqoe_v10_17_full_monte_carlo"
DEFAULT_OUT = ROOT.parent / "outputs_pqoe_v10_17_article_assets"
MODEL_VERSION = "10.17"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path


def _read_csv(path: Path, description: str) -> pd.DataFrame:
    _require(path, description)
    frame = pd.read_csv(path, dtype={"model_version": "string"})
    if frame.empty:
        raise RuntimeError(f"{description} is empty: {path}")
    return frame


def _proposed_summary(root: Path, method: str) -> pd.Series:
    frame = _read_csv(
        root / method / "tables" / "summary_reproduction.csv",
        f"deterministic {method} summary",
    )
    selected = frame[frame["scenario"] == "proposed"]
    if selected.empty:
        raise RuntimeError(f"Proposed scenario is missing from deterministic {method} summary")
    return selected.iloc[0]


def _validate_model_manifest(path: Path, label: str) -> Dict[str, object]:
    _require(path, label)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("model_version") != MODEL_VERSION:
        raise RuntimeError(f"{label} is not a {MODEL_VERSION} result: {path}")
    return data


def _safe_pct(new: float, reference: float) -> float:
    if not np.isfinite(reference) or abs(reference) <= 1e-12:
        return np.nan
    return 100.0 * (new - reference) / reference


def _style(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _latex_escape(text: object) -> str:
    value = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in value)


def _format_cell(value: object) -> str:
    if pd.isna(value):
        return "--"
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if abs(number) >= 100:
            return f"{number:.2f}"
        if abs(number) >= 1:
            return f"{number:.3f}"
        return f"{number:.4f}"
    return _latex_escape(value)


def _write_table(
    frame: pd.DataFrame,
    stem: str,
    caption: str,
    label: str,
    tables_dir: Path,
) -> tuple[Path, Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / f"{stem}.csv"
    tex_path = tables_dir / f"{stem}.tex"
    frame.to_csv(csv_path, index=False)
    alignment = "".join(
        "r" if index > 0 and pd.api.types.is_numeric_dtype(frame[column]) else "l"
        for index, column in enumerate(frame.columns)
    )
    header = " & ".join(_latex_escape(column) for column in frame.columns) + r" \\"
    body_lines = []
    for _, row in frame.iterrows():
        body_lines.append(" & ".join(_format_cell(value) for value in row.tolist()) + r" \\")
    latex = "\n".join(
        [
            "% Auto-generated from v10.17 outputs; do not edit numeric values manually.",
            r"\begin{table}[!t]",
            r"\centering",
            f"\\caption{{{_latex_escape(caption)}}}",
            f"\\label{{{label.removesuffix('_v17')}}}",
            r"\scriptsize",
            r"\begin{adjustbox}{width=\linewidth}",
            f"\\begin{{tabular}}{{{alignment}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\end{table}",
            "",
        ]
    )
    tex_path.write_text(latex, encoding="utf-8")
    return csv_path, tex_path


def deterministic_assets(
    deterministic: Path,
    figures: Path,
    tables: Path,
) -> tuple[pd.Series, pd.Series, Dict[str, float], List[Path]]:
    base = _proposed_summary(deterministic, "base")
    rsor = _proposed_summary(deterministic, "rsor")
    specifications = [
        ("Generated energy", "MWh", "total_generated_active_power_MWh"),
        ("Curtailed energy", "MWh", "total_curtailed_energy_MWh"),
        ("Q absorption", "kvarh", "total_q_absorption_kvarh"),
        ("Maximum voltage", "pu", "max_voltage_pu"),
        ("Maximum loading", "%", "max_line_loading_pct"),
        ("Average Q factor", "-", "mean_q_rsor_factor"),
        ("Jain Q-support index", "-", "jain_q_support"),
        ("DSO calculation time", "s", "mean_DNO_calculation_time_s"),
        ("OV customer count", "count", "customers_with_OV"),
        ("OC line count", "count", "lines_with_OC"),
    ]
    rows = []
    for metric, unit, column in specifications:
        base_value = float(base[column])
        rsor_value = float(rsor[column])
        rows.append(
            {
                "Metric": metric,
                "Unit": unit,
                "Base-DPQOE": base_value,
                "RSOR-DPQOE": rsor_value,
                "Difference": rsor_value - base_value,
                "Difference (%)": _safe_pct(rsor_value, base_value),
            }
        )
    table = pd.DataFrame(rows)
    table_paths = list(
        _write_table(
            table,
            "table_deterministic_comparison_v17",
            "Deterministic comparison between Base-DPQOE and v10.17 RSOR-DPQOE.",
            "tab:deterministic_comparison_v17",
            tables,
        )
    )

    plotted = [
        ("Generated energy", "higher"),
        ("Curtailed energy", "lower"),
        ("Q absorption", "lower"),
        ("Maximum loading", "lower"),
        ("DSO calculation time", "lower"),
    ]
    values = []
    labels = []
    for name, direction in plotted:
        value = float(table.loc[table["Metric"] == name, "Difference (%)"].iloc[0])
        if direction == "lower":
            value = -value
        values.append(value)
        labels.append(name)
    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    bars = ax.bar(labels, values, color=["#2ca02c" if value >= 0 else "#d62728" for value in values])
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_ylabel("Favorable change relative to Base-DPQOE (%)")
    ax.set_title("v10.17 deterministic performance changes", fontweight="bold")
    ax.tick_params(axis="x", labelrotation=18)
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:+.1f}%",
            (bar.get_x() + bar.get_width() / 2.0, value),
            xytext=(0, 4 if value >= 0 else -12),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    _style(ax)
    fig.tight_layout()
    figure_path = figures / "fig_deterministic_base_dpqoe_vs_rsor_dpqoe_improvement_v17.png"
    _save_figure(fig, figure_path)

    claims = {
        "base_energy_MWh": float(base["total_generated_active_power_MWh"]),
        "rsor_energy_MWh": float(rsor["total_generated_active_power_MWh"]),
        "energy_change_pct": _safe_pct(
            float(rsor["total_generated_active_power_MWh"]),
            float(base["total_generated_active_power_MWh"]),
        ),
        "base_curtailment_MWh": float(base["total_curtailed_energy_MWh"]),
        "rsor_curtailment_MWh": float(rsor["total_curtailed_energy_MWh"]),
        "curtailment_change_pct": _safe_pct(
            float(rsor["total_curtailed_energy_MWh"]),
            float(base["total_curtailed_energy_MWh"]),
        ),
        "base_q_absorption_kvarh": float(base["total_q_absorption_kvarh"]),
        "rsor_q_absorption_kvarh": float(rsor["total_q_absorption_kvarh"]),
        "q_absorption_change_pct": _safe_pct(
            float(rsor["total_q_absorption_kvarh"]),
            float(base["total_q_absorption_kvarh"]),
        ),
        "base_max_loading_pct": float(base["max_line_loading_pct"]),
        "rsor_max_loading_pct": float(rsor["max_line_loading_pct"]),
        "base_max_voltage_pu": float(base["max_voltage_pu"]),
        "rsor_max_voltage_pu": float(rsor["max_voltage_pu"]),
        "base_ov_count": int(base["customers_with_OV"]),
        "rsor_ov_count": int(rsor["customers_with_OV"]),
        "base_oc_count": int(base["lines_with_OC"]),
        "rsor_oc_count": int(rsor["lines_with_OC"]),
    }
    return base, rsor, claims, [figure_path, *table_paths]


def _suite_group(suite: Path, group: str) -> pd.DataFrame:
    return _read_csv(suite / "suite_tables" / f"{group}_results.csv", f"{group} suite results")


def _validate_article_results(suite, mc_root, suite_manifest, mc_manifest, base_manifest, rsor_manifest):
    if (
        suite_manifest.get("steps") != 144
        or mc_manifest.get("steps") != 144
        or any(item["config"]["n_steps"] != 144 for item in (base_manifest, rsor_manifest))
    ):
        raise RuntimeError("Publication assets require 144-step results throughout.")
    metrics = [
        "total_generated_active_power_MWh", "total_curtailed_energy_MWh",
        "total_q_absorption_kvarh", "max_voltage_pu", "max_line_loading_pct",
        "customers_with_OV", "lines_with_OC",
    ]
    expected_counts = {
        "ablation": 5, "pareto_sweep": 9,
        "sensitivity_qmin": 3, "sensitivity_percentile": 3,
        "sensitivity_weights": 3, "sensitivity_burden_exponent": 3,
        "sensitivity_responsibility_gain": 3, "sensitivity_burden_gain": 3,
        "scenario_robustness": 6, "scenario_base": 6, "reference_replication": 3,
    }
    if suite_manifest.get("preset") == "full":
        expected_counts.update(pareto_sweep=25, scenario_robustness=9, scenario_base=9, sensitivity_weights=5)
    for group, expected in expected_counts.items():
        frame = _suite_group(suite, group)
        if len(frame) != expected or frame.duplicated(["experiment_name", "scenario"]).any():
            raise RuntimeError(f"Incomplete or duplicate {group} results: expected {expected} rows.")
        if not (frame["n_steps"] == 144).all():
            raise RuntimeError(f"Non-publication step count in {group}.")
        required = [metric for metric in metrics if group != "reference_replication" or metric != "total_q_absorption_kvarh"]
        if not np.isfinite(frame[required].to_numpy(dtype=float)).all():
            raise RuntimeError(f"Missing or invalid measurements in {group}.")
    mc = _read_csv(mc_root / "suite_tables" / "monte_carlo_full_results.csv", "Monte Carlo results")
    if mc_manifest.get("samples") != 100 or sorted(mc["sample_id"]) != [f"mc_{i:04d}" for i in range(1, 101)]:
        raise RuntimeError("Publication assets require all 100 distinct Monte Carlo samples.")
    if not ((mc["model_version"] == MODEL_VERSION) & (mc["n_steps"] == 144)).all():
        raise RuntimeError("Monte Carlo results contain a different version or step count.")
    if not np.isfinite(mc[metrics].to_numpy(dtype=float)).all():
        raise RuntimeError("Missing or invalid Monte Carlo measurements.")
    if mc_manifest.get("methods") != ["base", "rsor"] or not np.isfinite(
        mc[[f"base_{key}" for key in metrics]].to_numpy(dtype=float)
    ).all():
        raise RuntimeError("Publication assets require paired Base and RSOR measurements.")


def ablation_assets(
    suite: Path,
    base: pd.Series,
    figures: Path,
    tables: Path,
) -> List[Path]:
    frame = _suite_group(suite, "ablation")
    expected = [
        "00_vsor_csor_reference",
        "01_rsor_effectiveness_E",
        "02_rsor_effectiveness_responsibility_ER",
        "03_rsor_effectiveness_burden_EB",
        "04_rsor_full_ERB",
    ]
    legacy_aliases = {
        "01_rss_effectiveness_E": "01_rsor_effectiveness_E",
        "02_rss_effectiveness_responsibility_ER": "02_rsor_effectiveness_responsibility_ER",
        "03_rss_effectiveness_burden_EB": "03_rsor_effectiveness_burden_EB",
        "04_rss_full_ERB": "04_rsor_full_ERB",
    }
    frame["experiment_name"] = frame["experiment_name"].replace(legacy_aliases)
    missing = set(expected) - set(frame["experiment_name"])
    if missing:
        raise RuntimeError("Incomplete v10.17 ablation results: " + ", ".join(sorted(missing)))
    frame = frame.set_index("experiment_name").loc[expected].reset_index()
    labels = ["Base-DPQOE", "RSOR-E", "RSOR-E+R", "RSOR-E+B", "RSOR-DPQOE"]
    ref_energy = float(base["total_generated_active_power_MWh"])
    ref_q = float(base["total_q_absorption_kvarh"])
    frame["Method"] = labels
    energy_values = pd.to_numeric(frame["total_generated_active_power_MWh"], errors="coerce").fillna(0.0)
    q_values = pd.to_numeric(frame["total_q_absorption_kvarh"], errors="coerce").fillna(0.0)
    frame["Energy retained (%)"] = (
        100.0 * energy_values / ref_energy
        if abs(ref_energy) > 1e-12
        else np.where(np.abs(energy_values) <= 1e-12, 100.0, np.nan)
    )
    frame["Energy change (%)"] = frame["Energy retained (%)"] - 100.0
    frame["Q reduction (%)"] = (
        100.0 * (ref_q - q_values) / ref_q
        if abs(ref_q) > 1e-12
        else np.where(np.abs(q_values) <= 1e-12, 0.0, np.nan)
    )
    table = frame[
        [
            "Method",
            "total_generated_active_power_MWh",
            "Energy retained (%)",
            "total_q_absorption_kvarh",
            "Q reduction (%)",
            "total_curtailed_energy_MWh",
            "max_line_loading_pct",
            "customers_with_OV",
            "lines_with_OC",
        ]
    ].copy()
    table.columns = [
        "Method",
        "Energy (MWh)",
        "Energy retained (%)",
        "Q absorption (kvarh)",
        "Q reduction (%)",
        "Curtailment (MWh)",
        "Max loading (%)",
        "OV count",
        "OC count",
    ]
    table_paths = list(
        _write_table(
            table,
            "table_ablation_summary_v17",
            "Ablation summary of the v10.17 RSOR components.",
            "tab:ablation_summary_v17",
            tables,
        )
    )

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    scatter = ax.scatter(
        frame["Energy change (%)"],
        frame["Q reduction (%)"],
        c=frame["max_line_loading_pct"],
        cmap="viridis_r",
        s=110,
        edgecolor="black",
        linewidth=0.7,
    )
    for _, row in frame.iterrows():
        ax.annotate(str(row["Method"]), (row["Energy change (%)"], row["Q reduction (%)"]), xytext=(5, 7), textcoords="offset points", fontsize=8)
    ax.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9)
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Active-energy change vs Base-DPQOE (%)")
    ax.set_ylabel("Q absorption reduction vs Base-DPQOE (%)")
    ax.set_title("v10.17 ablation: energy and Q-burden trade-off", fontweight="bold")
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Maximum line loading (%)")
    _style(ax)
    figure_path = figures / "fig_ablation_energy_change_vs_q_reduction_v17.png"
    _save_figure(fig, figure_path)
    return [figure_path, *table_paths]


def _pareto_secure(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
        (pd.to_numeric(frame["customers_with_OV"], errors="coerce") == 0)
        & (pd.to_numeric(frame["lines_with_OC"], errors="coerce") == 0)
        & (pd.to_numeric(frame["max_line_loading_pct"], errors="coerce") <= 100.0 + 1e-9)
    ].copy()


def pareto_assets(
    suite: Path,
    base: pd.Series,
    figures: Path,
    tables: Path,
) -> List[Path]:
    frame = _suite_group(suite, "pareto_sweep")
    frame = _pareto_secure(frame)
    if frame.empty:
        raise RuntimeError("No secure v10.17 Pareto candidate is available")
    ref_energy = float(base["total_generated_active_power_MWh"])
    ref_q = float(base["total_q_absorption_kvarh"])
    ref_curtail = float(base["total_curtailed_energy_MWh"])
    energy_values = pd.to_numeric(frame["total_generated_active_power_MWh"], errors="coerce").fillna(0.0)
    q_values = pd.to_numeric(frame["total_q_absorption_kvarh"], errors="coerce").fillna(0.0)
    curtailment_values = pd.to_numeric(frame["total_curtailed_energy_MWh"], errors="coerce").fillna(0.0)
    frame["Energy change (%)"] = (
        100.0 * (energy_values - ref_energy) / ref_energy
        if abs(ref_energy) > 1e-12
        else np.where(np.abs(energy_values) <= 1e-12, 0.0, np.nan)
    )
    frame["Energy retained (%)"] = 100.0 + frame["Energy change (%)"]
    frame["Q reduction (%)"] = (
        100.0 * (ref_q - q_values) / ref_q
        if abs(ref_q) > 1e-12
        else np.where(np.abs(q_values) <= 1e-12, 0.0, np.nan)
    )
    frame["Q burden (%)"] = 100.0 - frame["Q reduction (%)"]
    frame["Curtailment (%)"] = (
        100.0 * curtailment_values / ref_curtail
        if abs(ref_curtail) > 1e-12
        else np.where(np.abs(curtailment_values) <= 1e-12, 100.0, np.nan)
    )
    objectives = np.column_stack((-energy_values, q_values, curtailment_values, frame["max_line_loading_pct"]))
    no_worse = (objectives[:, None, :] <= objectives[None, :, :] + 1e-9).all(axis=2)
    strictly_better = (objectives[:, None, :] < objectives[None, :, :] - 1e-9).any(axis=2)
    frame["pareto_energy_q_curtail_loading"] = ~(no_worse & strictly_better).any(axis=0)

    q_selection = pd.to_numeric(frame["total_q_absorption_kvarh"], errors="coerce")
    q_minimum = frame.loc[q_selection.idxmin()] if q_selection.notna().any() else frame.iloc[0]
    nominal_hits = frame[
        np.isclose(frame["rsor_q_min_factor"], 0.25)
        & np.isclose(frame["rsor_score_percentile"], 75.0)
    ]
    nominal = nominal_hits.iloc[0] if not nominal_hits.empty else frame.iloc[0]
    energy_selection = pd.to_numeric(frame["total_generated_active_power_MWh"], errors="coerce").fillna(0.0)
    q_selection = q_selection.fillna(0.0)
    energy_oriented = frame.loc[energy_selection.idxmax()]
    energy_norm = energy_selection.max() - energy_selection
    q_norm = q_selection - q_selection.min()
    energy_span = max(float(energy_norm.max()), 1e-12)
    q_span = max(float(q_norm.max()), 1e-12)
    distance = np.sqrt((energy_norm / energy_span) ** 2 + (q_norm / q_span) ** 2)
    balanced = frame.loc[distance.idxmin()]
    selections = [
        ("Q-min", q_minimum),
        ("Nominal", nominal),
        ("Balanced", balanced),
        ("Energy-oriented", energy_oriented),
    ]
    rows = [
        {
            "Mode": "Base-DPQOE",
            "q_min": np.nan,
            "Percentile": np.nan,
            "Energy retained (%)": 100.0,
            "Q burden (%)": 100.0,
            "Curtailment (%)": 100.0,
            "Max loading (%)": float(base["max_line_loading_pct"]),
        }
    ]
    for mode, row in selections:
        rows.append(
            {
                "Mode": mode,
                "q_min": float(row["rsor_q_min_factor"]),
                "Percentile": float(row["rsor_score_percentile"]),
                "Energy retained (%)": float(row["Energy retained (%)"]),
                "Q burden (%)": float(row["Q burden (%)"]),
                "Curtailment (%)": float(row["Curtailment (%)"]),
                "Max loading (%)": float(row["max_line_loading_pct"]),
            }
        )
    table = pd.DataFrame(rows)
    table_paths = list(
        _write_table(
            table,
            "table_pareto_operating_modes_v17",
            "Representative secure v10.17 RSOR-DPQOE operating modes.",
            "tab:representative_modes_v17",
            tables,
        )
    )

    fig, ax = plt.subplots(figsize=(7.7, 5.0))
    sizes = 65.0 + 0.8 * np.maximum(frame["Curtailment (%)"], 0.0)
    scatter = ax.scatter(
        frame["Energy change (%)"],
        frame["Q reduction (%)"],
        c=frame["max_line_loading_pct"],
        s=sizes,
        cmap="plasma_r",
        edgecolor="black",
        linewidth=0.6,
    )
    front = frame[frame["pareto_energy_q_curtail_loading"]]
    ax.scatter(front["Energy change (%)"], front["Q reduction (%)"], s=110,
               marker="s", facecolors="none", edgecolors="#222222", label="4-metric nondominated")
    ax.scatter([0.0], [0.0], marker="*", s=230, color="#d62728", edgecolor="black", label="Base-DPQOE")
    for mode, row in selections:
        ax.annotate(mode, (row["Energy change (%)"], row["Q reduction (%)"]), xytext=(5, 6), textcoords="offset points", fontsize=8)
    ax.axvline(0.0, color="#555555", linestyle="--", linewidth=0.8)
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Active-energy change vs Base-DPQOE (%)")
    ax.set_ylabel("Q absorption reduction vs Base-DPQOE (%)")
    ax.set_title("v10.17 Pareto trade-off", fontweight="bold")
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Maximum line loading (%)")
    ax.legend(loc="best")
    _style(ax)
    figure_path = figures / "fig_pareto_energy_change_vs_q_reduction_v17.png"
    _save_figure(fig, figure_path)
    frame.to_csv(tables / "pareto_processed_candidates_v17.csv", index=False)
    return [figure_path, *table_paths, tables / "pareto_processed_candidates_v17.csv"]


def sensitivity_assets(suite: Path, figures: Path, tables: Path) -> List[Path]:
    definitions = [
        ("sensitivity_qmin", r"q_min", "rsor_q_min_factor"),
        ("sensitivity_percentile", "Percentile p", "rsor_score_percentile"),
        ("sensitivity_responsibility_gain", "lambda_R", "rsor_responsibility_gain"),
        ("sensitivity_burden_gain", "lambda_B", "rsor_burden_gain"),
        ("sensitivity_burden_exponent", "gamma_B", "rsor_burden_exponent"),
    ]
    rows = []
    combined = []
    for group, label, parameter_column in definitions:
        frame = _suite_group(suite, group)
        parameter = pd.to_numeric(frame[parameter_column], errors="coerce")
        energy = pd.to_numeric(frame["total_generated_active_power_MWh"], errors="coerce")
        qabs = pd.to_numeric(frame["total_q_absorption_kvarh"], errors="coerce")
        rows.append(
            {
                "Parameter": label,
                "Range": f"{parameter.min():.3g}--{parameter.max():.3g}",
                "Energy range (MWh)": f"{energy.min():.4f}--{energy.max():.4f}",
                "Q range (kvarh)": f"{qabs.min():.2f}--{qabs.max():.2f}",
                "Worst loading (%)": float(pd.to_numeric(frame["max_line_loading_pct"], errors="coerce").max()),
            }
        )
        local = frame.copy()
        local["Parameter family"] = label
        local["Parameter value"] = parameter
        combined.append(local)
    table = pd.DataFrame(rows)
    table_paths = list(
        _write_table(
            table,
            "table_sensitivity_ranges_v17",
            "Sensitivity ranges of the main v10.17 RSOR parameters.",
            "tab:sensitivity_ranges_v17",
            tables,
        )
    )

    plot_data = pd.concat(combined, ignore_index=True)
    families = list(dict.fromkeys(plot_data["Parameter family"].tolist()))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for family in families:
        subset = plot_data[plot_data["Parameter family"] == family].sort_values("Parameter value")
        axes[0].plot(subset["Parameter value"], subset["total_generated_active_power_MWh"], marker="o", label=family)
        axes[1].plot(subset["Parameter value"], subset["total_q_absorption_kvarh"], marker="o", label=family)
    axes[0].set_ylabel("Generated energy (MWh)")
    axes[1].set_ylabel("Q absorption (kvarh)")
    for ax in axes:
        ax.set_xlabel("Parameter value (family-specific)")
        _style(ax)
    axes[0].legend(fontsize=7)
    fig.suptitle("v10.17 parameter sensitivity", fontweight="bold")
    fig.tight_layout()
    figure_path = figures / "fig_sensitivity_parameter_response_v17.png"
    _save_figure(fig, figure_path)
    plot_data.to_csv(tables / "sensitivity_processed_data_v17.csv", index=False)
    return [figure_path, *table_paths, tables / "sensitivity_processed_data_v17.csv"]


def scenario_assets(suite: Path, figures: Path, tables: Path) -> List[Path]:
    frame = _suite_group(suite, "scenario_robustness")
    labels = {
        "low_pv_day": "Low PV",
        "base": "Base",
        "medium_pv_day": "Base",
        "high_pv_day": "High PV",
        "low_load": "Low load",
        "high_load": "High load",
        "lower_pv_penetration_70pct": "70% PV penetration",
        "very_high_pv_day": "Very high PV",
        "high_pv_low_load_stress": "High PV / low load",
        "lower_pv_penetration_50pct": "50% PV penetration",
    }
    frame["Scenario"] = frame["experiment_name"].map(labels).fillna(frame["experiment_name"])
    frame = frame.drop_duplicates(subset=["Scenario"], keep="first")
    table = frame[
        [
            "Scenario",
            "total_generated_active_power_MWh",
            "total_curtailed_energy_MWh",
            "total_q_absorption_kvarh",
            "max_line_loading_pct",
            "max_voltage_pu",
            "customers_with_OV",
            "lines_with_OC",
        ]
    ].copy()
    table.columns = [
        "Scenario",
        "Energy (MWh)",
        "Curtailment (MWh)",
        "Q absorption (kvarh)",
        "Max loading (%)",
        "Max voltage (pu)",
        "OV count",
        "OC count",
    ]
    table_paths = list(
        _write_table(
            table,
            "table_scenario_robustness_v17",
            "Scenario-robustness summary for v10.17 RSOR-DPQOE.",
            "tab:scenario_robustness_v17",
            tables,
        )
    )

    panels = [
        ("total_generated_active_power_MWh", "Energy (MWh)"),
        ("total_curtailed_energy_MWh", "Curtailment (MWh)"),
        ("total_q_absorption_kvarh", "Q absorption (kvarh)"),
        ("max_line_loading_pct", "Maximum loading (%)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8))
    x = np.arange(len(frame))
    for ax, (column, ylabel) in zip(axes.ravel(), panels):
        bars = ax.bar(x, pd.to_numeric(frame[column], errors="coerce"), color="#4c78a8")
        ax.set_xticks(x)
        ax.set_xticklabels(frame["Scenario"], rotation=28, ha="right", fontsize=7)
        ax.set_ylabel(ylabel)
        if column == "max_line_loading_pct":
            ax.axhline(100.0, color="#b22222", linestyle="--", linewidth=1.0)
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5, rotation=90)
        _style(ax)
    fig.suptitle("v10.17 scenario robustness", fontweight="bold")
    fig.tight_layout()
    figure_path = figures / "fig_scenario_robustness_system_metrics_v17.png"
    _save_figure(fig, figure_path)
    return [figure_path, *table_paths]


def prosumer_assets(
    deterministic: Path,
    figures: Path,
    tables: Path,
) -> tuple[Dict[str, float], List[Path]]:
    base = _read_csv(deterministic / "base" / "data" / "prosumer_summary_proposed.csv", "Base prosumer summary")
    rsor = _read_csv(deterministic / "rsor" / "data" / "prosumer_summary_proposed.csv", "RSOR prosumer summary")
    merged = base.merge(rsor, on="house", suffixes=("_base", "_rsor"), validate="one_to_one")
    merged["delta_generated_kWh"] = merged["generated_kwh_rsor"] - merged["generated_kwh_base"]
    merged["delta_curtailment_kWh"] = merged["curtailed_kwh_rsor"] - merged["curtailed_kwh_base"]
    merged["delta_q_kvarh"] = merged["q_absorption_kvarh_rsor"] - merged["q_absorption_kvarh_base"]
    merged["q_burden_avoided_kvarh"] = -merged["delta_q_kvarh"]
    tolerance = 1e-8

    def summarize(label: str, subset: pd.DataFrame) -> Dict[str, object]:
        return {
            "Group": label,
            "N": len(subset),
            "Q decreased": int((subset["delta_q_kvarh"] < -tolerance).sum()),
            "Q increased": int((subset["delta_q_kvarh"] > tolerance).sum()),
            "Curtailment increased": int((subset["delta_curtailment_kWh"] > tolerance).sum()),
            "Curtailment decreased": int((subset["delta_curtailment_kWh"] < -tolerance).sum()),
            "Delta Q (kvarh)": float(subset["delta_q_kvarh"].sum()),
            "Delta curtailment (kWh)": float(subset["delta_curtailment_kWh"].sum()),
            "Delta generated energy (kWh)": float(subset["delta_generated_kWh"].sum()),
        }

    rpc = merged[pd.to_numeric(merged["rpc_base"], errors="coerce") > 0]
    summary = pd.DataFrame([summarize("All PV prosumers", merged), summarize("RPC-capable prosumers", rpc)])
    table_paths = list(
        _write_table(
            summary,
            "table_prosumer_fairness_summary_v17",
            "Prosumer-level redistribution between Base-DPQOE and v10.17 RSOR-DPQOE.",
            "tab:prosumer_fairness_summary_v17",
            tables,
        )
    )
    merged.to_csv(tables / "prosumer_base_vs_rsor_deltas_v17.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    colors = np.where(pd.to_numeric(merged["rpc_base"], errors="coerce") > 0, "#1f77b4", "#aaaaaa")
    ax.scatter(merged["delta_generated_kWh"], merged["q_burden_avoided_kvarh"], c=colors, s=55, edgecolor="black", linewidth=0.4, alpha=0.9)
    ax.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9)
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
    priority = merged.assign(score=np.abs(merged["delta_generated_kWh"]) + np.abs(merged["q_burden_avoided_kvarh"])).nlargest(10, "score")
    for _, row in priority.iterrows():
        ax.annotate(str(row["house"]), (row["delta_generated_kWh"], row["q_burden_avoided_kvarh"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Change in generated active energy (kWh/day)")
    ax.set_ylabel("Q absorption burden avoided (kvarh/day)")
    ax.set_title("v10.17 prosumer-level redistribution", fontweight="bold")
    ax.scatter([], [], color="#1f77b4", edgecolor="black", label="RPC capable")
    ax.scatter([], [], color="#aaaaaa", edgecolor="black", label="Non-RPC")
    ax.legend(loc="best")
    _style(ax)
    figure_path = figures / "fig_prosumer_level_outcomes_under_rsor_vs_base_v17.png"
    _save_figure(fig, figure_path)
    claims = {
        "prosumer_count": int(len(merged)),
        "rpc_prosumer_count": int(len(rpc)),
        "rpc_q_decrease_count": int((rpc["delta_q_kvarh"] < -tolerance).sum()),
        "rpc_q_change_kvarh": float(rpc["delta_q_kvarh"].sum()),
        "rpc_curtailment_change_kWh": float(rpc["delta_curtailment_kWh"].sum()),
        "all_generated_energy_change_kWh": float(merged["delta_generated_kWh"].sum()),
    }
    return claims, [figure_path, *table_paths, tables / "prosumer_base_vs_rsor_deltas_v17.csv"]


def monte_carlo_assets(
    mc_root: Path,
    figures: Path,
    tables: Path,
    expected_samples: int,
    allow_incomplete: bool,
) -> tuple[Dict[str, float], List[Path]]:
    results = _read_csv(mc_root / "suite_tables" / "monte_carlo_full_results.csv", "full Monte Carlo results")
    if len(results) < expected_samples and not allow_incomplete:
        raise RuntimeError(f"Monte Carlo is incomplete: {len(results)}/{expected_samples} samples")
    metrics = [
        ("Generated energy (MWh)", "total_generated_active_power_MWh"),
        ("Curtailment (MWh)", "total_curtailed_energy_MWh"),
        ("Q absorption (kvarh)", "total_q_absorption_kvarh"),
        ("Max. line loading (%)", "max_line_loading_pct"),
        ("Max. voltage (pu)", "max_voltage_pu"),
    ]
    rows = []
    for label, column in metrics:
        values = pd.to_numeric(results[column], errors="coerce")
        rows.append(
            {
                "Metric": label,
                "Mean": float(values.mean()),
                "Std.": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "5th percentile": float(values.quantile(0.05)),
                "95th percentile": float(values.quantile(0.95)),
                "Maximum": float(values.max()),
            }
        )
    table = pd.DataFrame(rows)
    table_paths = list(
        _write_table(
            table,
            "table_full_monte_carlo_summary_v17",
            f"Monte Carlo summary statistics for v10.17 RSOR-DPQOE ({len(results)} samples).",
            "tab:full_mc_summary_v17",
            tables,
        )
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.1))
    scatter = ax.scatter(
        results["max_voltage_pu"],
        results["max_line_loading_pct"],
        c=results["total_generated_active_power_MWh"],
        cmap="viridis",
        s=55,
        edgecolor="black",
        linewidth=0.4,
        alpha=0.85,
    )
    ax.axvline(1.05, color="#b22222", linestyle="--", linewidth=1.1, label="Voltage limit")
    ax.axhline(100.0, color="#7f0000", linestyle=":", linewidth=1.1, label="Thermal limit")
    ax.set_xlabel("Maximum voltage (pu)")
    ax.set_ylabel("Maximum line loading (%)")
    ax.set_title(f"v10.17 Monte Carlo security cloud (n={len(results)})", fontweight="bold")
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Generated energy (MWh)")
    ax.legend(loc="best")
    _style(ax)
    figure_path = figures / "fig_full_mc_security_cloud_v17.png"
    _save_figure(fig, figure_path)

    ov = pd.to_numeric(results["customers_with_OV"], errors="coerce").fillna(0)
    oc = pd.to_numeric(results["lines_with_OC"], errors="coerce").fillna(0)
    claims = {
        "mc_samples": int(len(results)),
        "mc_ov_violation_count": int((ov > 0).sum()),
        "mc_oc_violation_count": int((oc > 0).sum()),
        "mc_max_voltage_pu": float(pd.to_numeric(results["max_voltage_pu"], errors="coerce").max()),
        "mc_max_loading_pct": float(pd.to_numeric(results["max_line_loading_pct"], errors="coerce").max()),
        "mc_mean_energy_MWh": float(pd.to_numeric(results["total_generated_active_power_MWh"], errors="coerce").mean()),
        "mc_mean_q_kvarh": float(pd.to_numeric(results["total_q_absorption_kvarh"], errors="coerce").mean()),
    }
    return claims, [figure_path, *table_paths]


def reference_assets(suite: Path, figures: Path, tables: Path) -> List[Path]:
    frame = _suite_group(suite, "reference_replication")
    required = {"unlimited", "fixed", "proposed"}
    if not required.issubset(set(frame["scenario"])):
        raise RuntimeError("Corrected reference replication is incomplete")
    frame = frame.set_index("scenario").loc[["unlimited", "fixed", "proposed"]].reset_index()
    frame["Case"] = frame["scenario"].map({"unlimited": "Unlimited", "fixed": "Fixed limit", "proposed": "Base-DPQOE"})
    table = frame[
        [
            "Case",
            "total_generated_active_power_MWh",
            "total_curtailed_energy_MWh",
            "max_voltage_pu",
            "max_line_loading_pct",
            "customers_with_OV",
            "lines_with_OC",
        ]
    ].copy()
    table.columns = ["Case", "Energy (MWh)", "Curtailment (MWh)", "Max voltage (pu)", "Max loading (%)", "OV count", "OC count"]
    table_paths = list(
        _write_table(
            table,
            "table_reference_replication_v17",
            "Corrected-model reference cases using v10.17 cable ampacities and sensitivities.",
            "tab:reference_replication_v17",
            tables,
        )
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.0))
    x = np.arange(len(frame))
    axes[0].bar(x, frame["max_voltage_pu"], color="#4c78a8")
    axes[0].axhline(1.05, color="#b22222", linestyle="--")
    axes[0].set_ylabel("Maximum voltage (pu)")
    axes[1].bar(x, frame["max_line_loading_pct"], color="#f58518")
    axes[1].axhline(100.0, color="#b22222", linestyle="--")
    axes[1].set_ylabel("Maximum line loading (%)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(frame["Case"], rotation=15)
        _style(ax)
    fig.suptitle("v10.17 corrected reference-case security", fontweight="bold")
    fig.tight_layout()
    figure_path = figures / "fig_reference_replication_security_summary_v17.png"
    _save_figure(fig, figure_path)
    return [figure_path, *table_paths]


def method_tables(manifest: Dict[str, object], tables: Path) -> List[Path]:
    """Create the two method tables that must change with the v10.17 algorithm."""

    workflow = pd.DataFrame(
        [
            (1, "Apply the time-step load state, PV availability, and BESS SOC; solve the base three-phase OpenDSS power flow."),
            (2, "Read the first phase-conductor load P/Q pair. The candidate base has zero net active export, zero inverter Q and retained household Q demand."),
            (3, "Evaluate physical-phase E, export responsibility R and current/loss/inverter burden B at intended export. Set Q access before active allocation."),
            (4, "Extract separate voltage and line-phase current-phasor sensitivities from the common candidate base."),
            (5, "Progressively allocate VSOR and CSOR headroom using the allowed Q. Recompute for candidates whose intended P exceeds the first limits."),
            (6, "Intersect the active limits and apply the battery headroom, export and shared inverter constraints in the reference dispatch."),
            (7, "Verify LV voltage and line loading, tighten P/Q if required and check terminal OE, inverter and battery energy constraints."),
            (8, "Publish the verified envelopes and record system-, prosumer-, fairness-, and reproducibility metrics."),
        ],
        columns=["Step", "Operation"],
    )
    workflow_paths = list(
        _write_table(
            workflow,
            "table_algorithmic_workflow_v17",
            "Algorithmic workflow of v10.17 RSOR-DPQOE for each time step.",
            "tab:algorithmic_workflow_v17",
            tables,
        )
    )

    cfg = manifest.get("config", {})
    nominal_rows = [
        ("V_max", f"{float(cfg.get('v_max_pu', 1.05)):.3f} pu", "Upper voltage security limit"),
        ("pf_min", f"{float(cfg.get('pf_min', 0.90)):.2f}", "Minimum power factor defining inverter Q capability"),
        ("Delta P", f"{float(cfg.get('oe_sensitivity_delta_kw', 0.25)):.2f} kW", "Finite-difference active-power perturbation"),
        ("Delta Q_abs", f"{float(cfg.get('rsor_delta_kvar', 0.25)):.2f} kvar", "Finite-difference Q-absorption perturbation"),
        ("epsilon_V", f"{float(cfg.get('oe_voltage_safety_margin_pu', 0.001)):.4f} pu", "Voltage margin in envelope construction"),
        ("q_min", f"{float(cfg.get('rsor_q_min_factor', 0.25)):.2f}", "Minimum RSOR Q-accessibility factor"),
        ("p", f"{float(cfg.get('rsor_score_percentile', 75.0)):.0f}th percentile", "Per-step RSOR score reference"),
        ("Delta V_critical", f"{float(cfg.get('rsor_near_critical_band_pu', 0.035)):.3f} pu", "Near-critical voltage band"),
        (
            "w_I, w_L, w_S",
            f"{float(cfg.get('rsor_current_weight', 0.55)):.2f}, {float(cfg.get('rsor_loss_weight', 0.15)):.2f}, {float(cfg.get('rsor_inverter_weight', 0.30)):.2f}",
            "Current, loss, and inverter-utilization burden weights",
        ),
        ("R_max", f"{float(cfg.get('rsor_responsibility_cap', 2.5)):.2f}", "Responsibility-factor upper bound"),
        (
            "alpha, beta, gamma",
            f"{float(cfg.get('rsor_responsibility_exponent', 1.0)):.0f}, {float(cfg.get('rsor_effectiveness_exponent', 1.0)):.0f}, {float(cfg.get('rsor_burden_exponent', 2.0)):.0f}",
            "Responsibility, effectiveness, and burden exponents",
        ),
        (
            "lambda_R, lambda_B",
            f"{float(cfg.get('rsor_responsibility_gain', 1.0)):.1f}, {float(cfg.get('rsor_burden_gain', 1.0)):.1f}",
            "Responsibility and burden gains",
        ),
        ("k_BESS", f"{float(cfg.get('k_bess', 0.10)):.2f}", "Heuristic BESS participation coefficient"),
        ("Line ampacity", "Cable-type specific", "Athanasiadis et al. Table-5 mapping; no uniform 220 A"),
        ("CSOR allocation", "Max-min water filling", "Per-line/per-phase current-phasor constraint"),
        ("VSOR allocation", "Progressive filling", "Physical-phase voltage-margin allocation"),
        ("Thermal tolerance", f"{float(cfg.get('oe_security_loading_tol_pct', 0.0)):.1f} percentage points", "Strict 100% reporting and acceptance threshold"),
    ]
    nominal = pd.DataFrame(nominal_rows, columns=["Parameter", "Nominal value", "Physical role"])
    nominal_paths = list(
        _write_table(
            nominal,
            "table_nominal_parameters_v17",
            "Nominal v10.17 RSOR-DPQOE parameters and locked physical-model settings.",
            "tab:nominal_params_v17",
            tables,
        )
    )
    return [*workflow_paths, *nominal_paths]


def conceptual_figures(figures: Path) -> List[Path]:
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.0, 6.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    boxes = [
        (0.25, 4.0, 2.25, 1.35, "Inputs", "Modified European LV feeder\nPV / load profiles and SOC\nCable-type ampacities", "#d9eaf7"),
        (3.10, 4.0, 2.25, 1.35, "Q access", "Base: full Q capability\nRSOR: E-R-B filtering\nat intended export", "#f7d9e8"),
        (5.95, 4.0, 2.25, 1.35, "Sensitivity base", "Zero net candidate P\nZero inverter Q\nHousehold Q retained", "#e8f4df"),
        (8.80, 4.0, 2.75, 1.35, "VSOR and CSOR", "Progressive allocation and\nsecond pass with fixed exports\nusing allowed Q", "#fff0cc"),
        (8.80, 1.35, 2.75, 1.35, "PV-BESS dispatch", "Intersect active limits\nShared inverter, SOC and\nnet export cap", "#e8e0f5"),
        (5.25, 1.35, 2.75, 1.35, "OpenDSS verification", "Solve, tighten P and Q if needed\nVerify network and terminal P/Q\nVerify battery energy balance", "#dceeea"),
        (1.70, 1.35, 2.75, 1.35, "Outputs", "Verified joint operating point\nEnvelope and dispatch records\nEnergy and security metrics", "#f1ead7"),
    ]
    for x, y, width, height, title, text, color in boxes:
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04", facecolor=color, edgecolor="#333333", linewidth=1.1)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height - 0.28, title, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + width / 2, y + 0.48, text, ha="center", va="center", fontsize=8)
    # Connect box edges so arrows never cross labels.
    top_edges = [(2.50, 4.675, 3.10, 4.675), (5.35, 4.675, 5.95, 4.675), (8.20, 4.675, 8.80, 4.675)]
    for x1, y1, x2, y2 in top_edges:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color="#444444"))
    ax.add_patch(FancyArrowPatch((10.175, 4.0), (10.175, 2.70), arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color="#444444"))
    ax.add_patch(FancyArrowPatch((8.80, 2.025), (8.00, 2.025), arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color="#444444"))
    ax.add_patch(FancyArrowPatch((5.25, 2.025), (4.45, 2.025), arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color="#444444"))
    ax.set_title("v10.17 RSOR-DPQOE calculation and verification framework", fontsize=14, fontweight="bold", pad=10)
    framework = figures / "framework_v17.png"
    _save_figure(fig, framework)

    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    q = np.linspace(-0.78, 0.0, 300)
    voltage = 0.50 - 0.52 * q
    current = (np.sqrt(0.90**2 - (0.10 - 0.80 * q)**2) - 0.15) / 0.82
    inverter = np.sqrt(0.98**2 - q**2)
    admissible = np.minimum.reduce((voltage, current, inverter))
    rsor_cap = -0.42
    ax.fill_betweenx(q, 0, admissible, where=q >= rsor_cap, interpolate=True,
                     color="#bde1d5", label="RSOR slice")
    ax.fill_betweenx(q, 0, admissible, where=q <= rsor_cap, interpolate=True,
                     facecolor="#f4f3ed", edgecolor="#999999", hatch="///",
                     linewidth=0.0, label="Excluded by RSOR cap")
    ax.plot(voltage, q, color="#225b89", label="Voltage boundary")
    ax.plot(current, q, color="#ac5728", label="Current boundary")
    ax.plot(inverter, q, color="#525968", linestyle=":", label="Inverter rating")
    ax.hlines(rsor_cap, 0, np.interp(rsor_cap, q, admissible),
              color="#74489b", linestyles="--", label="RSOR cap")
    ax.set_xlabel("Active export P (normalized)")
    ax.set_ylabel("Reactive power Q (normalized)")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.82, 0.04)
    ax.axhline(0, color="#555555", linewidth=0.7)
    ax.set_title("Illustrative P-Q slice with neighboring setpoints fixed", fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(1.0, 0.08), fontsize=8)
    _style(ax)
    region = figures / "rsor_dpqoe_region_v17.png"
    _save_figure(fig, region)
    return [framework, region]


def _write_claim_files(claims: Dict[str, float], out_dir: Path) -> List[Path]:
    json_path = out_dir / "manuscript_numeric_claims_v17.json"
    json_path.write_text(json.dumps(claims, ensure_ascii=False, indent=2), encoding="utf-8")
    macro_lines = ["% Auto-generated v10.17 manuscript values."]
    for key, value in sorted(claims.items()):
        command = "vSeventeen" + "".join(part.capitalize() for part in key.split("_"))
        if isinstance(value, int):
            rendered = str(value)
        elif np.isfinite(float(value)):
            rendered = f"{float(value):.6g}"
        else:
            rendered = "--"
        macro_lines.append(f"\\newcommand{{\\{command}}}{{{rendered}}}")
    macro_path = out_dir / "manuscript_numeric_macros_v17.tex"
    macro_path.write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    audit = pd.DataFrame([{"claim_key": key, "value": value, "model_version": MODEL_VERSION} for key, value in sorted(claims.items())])
    audit_path = out_dir / "manuscript_numeric_claim_audit_v17.csv"
    audit.to_csv(audit_path, index=False)
    return [json_path, macro_path, audit_path]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build all v10.17 Scientific Reports article assets")
    parser.add_argument("--deterministic", type=Path, default=DEFAULT_DETERMINISTIC)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--monte-carlo", type=Path, default=DEFAULT_MC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--expected-mc-samples", type=int, default=100)
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow smoke-test assets from fewer MC/suite cases")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    deterministic = args.deterministic.resolve()
    suite = args.suite.resolve()
    mc_root = args.monte_carlo.resolve()
    out_dir = args.out.resolve()
    figures = out_dir / "figures"
    tables = out_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    source_manifests = [
        deterministic / "base" / "tables" / "reproducibility_manifest_v10_17.json",
        deterministic / "rsor" / "tables" / "reproducibility_manifest_v10_17.json",
        suite / "suite_manifest_v10_17.json",
        mc_root / "suite_tables" / "monte_carlo_reproducibility_manifest_v10_17.json",
    ]
    validated_manifests = [
        _validate_model_manifest(path, f"v10.17 source manifest {index + 1}")
        for index, path in enumerate(source_manifests[:3])
    ]
    base_manifest = validated_manifests[0]
    mc_manifest = _validate_model_manifest(source_manifests[3], "v10.17 Monte Carlo manifest")
    if not args.allow_incomplete:
        _validate_article_results(suite, mc_root, validated_manifests[2], mc_manifest, *validated_manifests[:2])

    produced: List[Path] = []
    base, rsor, claims, paths = deterministic_assets(deterministic, figures, tables)
    produced.extend(paths)
    produced.extend(ablation_assets(suite, base, figures, tables))
    produced.extend(pareto_assets(suite, base, figures, tables))
    produced.extend(sensitivity_assets(suite, figures, tables))
    produced.extend(scenario_assets(suite, figures, tables))
    prosumer_claims, paths = prosumer_assets(deterministic, figures, tables)
    claims.update(prosumer_claims)
    produced.extend(paths)
    mc_claims, paths = monte_carlo_assets(
        mc_root,
        figures,
        tables,
        expected_samples=args.expected_mc_samples,
        allow_incomplete=args.allow_incomplete,
    )
    claims.update(mc_claims)
    produced.extend(paths)
    produced.extend(reference_assets(suite, figures, tables))
    produced.extend(method_tables(base_manifest, tables))
    produced.extend(conceptual_figures(figures))
    produced.extend(_write_claim_files(claims, out_dir))

    replacements = pd.DataFrame(
        [
            ("framework.png", "framework_v17.png", "conceptual figure"),
            ("rsor_dpqoe_region.png", "rsor_dpqoe_region_v17.png", "conceptual figure"),
            ("fig_deterministic_base_dpqoe_vs_rsor_dpqoe_improvement_v13.png", "fig_deterministic_base_dpqoe_vs_rsor_dpqoe_improvement_v17.png", "result figure"),
            ("fig_ablation_energy_loss_vs_q_reduction_v13.png", "fig_ablation_energy_change_vs_q_reduction_v17.png", "result figure"),
            ("fig_pareto_energy_loss_vs_q_reduction_v13.png", "fig_pareto_energy_change_vs_q_reduction_v17.png", "result figure"),
            ("fig_scenario_robustness_system_metrics_zoomed_v13.png", "fig_scenario_robustness_system_metrics_v17.png", "result figure"),
            ("fig_prosumer_level_outcomes_under_rsor_vs_base.png", "fig_prosumer_level_outcomes_under_rsor_vs_base_v17.png", "result figure"),
            ("fig_full_mc_security_cloud_v13.png", "fig_full_mc_security_cloud_v17.png", "result figure"),
        ],
        columns=["current_manuscript_asset", "v10_17_replacement", "asset_type"],
    )
    replacement_path = out_dir / "figure_replacement_map_v17.csv"
    replacements.to_csv(replacement_path, index=False)
    produced.append(replacement_path)

    manifest = {
        "model_version": MODEL_VERSION,
        "status": "smoke-test" if args.allow_incomplete else "complete",
        "source_roots": {
            "deterministic": str(deterministic),
            "article_suite": str(suite),
            "monte_carlo": str(mc_root),
        },
        "source_manifest_hashes": {str(path): _sha256(path) for path in source_manifests},
        "generated_files": [str(path) for path in produced],
        "generated_file_hashes": {str(path): _sha256(path) for path in produced if path.exists()},
        "policy": "No v10.13 result or fallback was used.",
    }
    manifest_path = out_dir / "article_assets_manifest_v10_17.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(produced)} v10.17 article assets under: {out_dir}")
    print(f"Asset manifest: {manifest_path}")


if __name__ == "__main__":
    main()
