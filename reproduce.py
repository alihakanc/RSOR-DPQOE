"""Build the revision figures, tables and numerical comparison in an empty output directory."""

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
for folder in ("publication", "code", "reviewer_v10_17"):
    sys.path.insert(0, str(ROOT / folder))
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
from run_v10_17_full_monte_carlo import make_samples, parse_args as mc_args
from tables import calculate, MC
from figures import draw
from check_mc_raw import integrate


def compare(tables):
    expected = {}
    for line in (ROOT / "publication/printed_values.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            number = int(line.strip("[]"))
            expected[number] = []
        else:
            expected[number].extend(line.split())
    records = []
    for num, frame in tables.items():
        cells = [(r, c, frame.loc[r, c]) for r in frame.index for c in frame]
        if len(cells) != len(expected[num]):
            raise ValueError(f"Table {num} shape differs")
        for (r, c, value), token in zip(cells, expected[num]):
            if token == "-":
                ok = pd.isna(value)
            elif num == 3 or (num in (4, 15) and "." not in token):
                ok = np.isclose(value, float(token), rtol=1e-12, atol=0)
            else:
                decimals = -Decimal(token).as_tuple().exponent
                ok = (
                    np.isfinite(value)
                    and abs(float(token) - value) <= 0.5 * 10 ** (-decimals) + 1e-12
                )
            records.append([num, r, c, token, value, bool(ok)])
    return pd.DataFrame(
        records, columns=["table", "row", "column", "printed", "calculated", "match"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--live-root",
        type=Path,
        help="Prefer complete records at this root; provenance is recorded per file.",
    )
    parser.add_argument(
        "--require-live",
        action="store_true",
        help="Require a fresh record for every table/figure input.",
    )
    parser.add_argument(
        "--strict-archive",
        action="store_true",
        help="Also require archived agreement within the original per-metric raw-check tolerances.",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a new or empty output directory.")
    out.mkdir(exist_ok=True, parents=True)
    live = args.live_root.resolve() if args.live_root else None
    provenance = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(ROOT / "archived_records.zip") as z:
            with (ROOT / "records_sha256.csv").open() as f:
                for row in csv.DictReader(f):
                    rel = Path(row["path"])
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(rel)
                    data = z.read(rel.as_posix())
                    if hashlib.sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError(rel)
                    path = tmp / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)

        def locate(rel):
            rel = Path(rel)
            if args.require_live and (not live or not (live / rel).is_file()):
                raise FileNotFoundError(f"Missing live record: {rel}")
            selected = (live / rel) if live and (live / rel).is_file() else tmp / rel
            provenance[rel.as_posix()] = (
                "live" if live and selected == live / rel else "archived"
            )
            return selected

        def read(rel, **kw):
            return pd.read_csv(locate(rel), **kw)

        sample = make_samples(mc_args([]))
        archived = read(MC / "suite_tables/monte_carlo_full_samples.csv")
        if not sample.sample_id.equals(archived.sample_id):
            raise ValueError("Sample design IDs differ.")
        np.testing.assert_allclose(
            sample.iloc[:, 1:], archived.iloc[:, 1:], rtol=0, atol=1e-14
        )
        sample.to_csv(out / "regenerated_mc_design.csv", index=False)
        tables, series = calculate(read, locate, ROOT / "inputs")
        for n, frame in tables.items():
            frame.to_csv(out / f"table_{n:02}.csv", index_label="item")
        for n in (1, 2):
            shutil.copyfile(
                ROOT / f"publication/editorial_table_{n:02}.txt",
                out / f"table_{n:02}.txt",
            )
        archived_raw = (
            pd.read_csv(ROOT / "publication/mc_raw_integrals.csv")
            .set_index("sample_id")
            .sort_index()
        )
        paired_path = Path(
            "outputs_pqoe_v10_17_reviewer/mc_audit/mc_paired_metrics_and_deltas.csv"
        )
        paired = read(paired_path).set_index("sample_id").sort_index()
        expected_ids = pd.Index(sample.sample_id).sort_values()
        if not paired.index.equals(expected_ids) or not archived_raw.index.equals(
            expected_ids
        ):
            raise ValueError("Monte Carlo sample identities differ.")
        raw = archived_raw
        raw_source = "packaged_archive"
        if live and (live / paired_path).is_file():
            summary_file = live / MC / "suite_tables/monte_carlo_full_results.csv"
            completed = (
                pd.read_csv(summary_file).sample_id
                if summary_file.is_file()
                else pd.Series(dtype=str)
            )
            if pd.Index(completed).sort_values().equals(expected_ids):
                # Reintegrate this simulation's power and current records before testing its summary.
                raw = (
                    integrate(lambda path: live / path)
                    .set_index("sample_id")
                    .sort_index()
                )
                raw_source = "live_time_series"
            elif args.require_live:
                raise ValueError(
                    "A full live Monte Carlo raw check requires all 100 daily pairs."
                )
        if not raw.index.equals(expected_ids):
            raise ValueError("Monte Carlo raw sample identities differ.")
        comparison = paired[raw.columns]
        for frame in (raw, archived_raw, comparison):
            if not np.isfinite(frame.to_numpy(dtype=float)).all():
                raise ValueError("Nonfinite Monte Carlo raw or paired value.")
        errors = (raw - comparison).abs().max()
        archive_check = (
            (archived_raw - comparison).abs().max().to_frame("max_abs_difference")
        )
        archive_check["tolerance"] = [
            1e-5 if "kvarh" in col else 1e-7 for col in archive_check.index
        ]
        archive_check["within_tolerance"] = (
            archive_check.max_abs_difference <= archive_check.tolerance
        )
        archive_check.to_csv(out / "mc_archive_comparison.csv")
        outside_archive = archive_check[~archive_check.within_tolerance]
        if not outside_archive.empty:
            print(
                "Archived and newly calculated daily records exceed the cross-run tolerance for:"
            )
            print(outside_archive.to_string())
        (out / "mc_raw_check_source.txt").write_text(
            raw_source + "\n", encoding="utf-8"
        )
        errors.rename("max_abs_difference").to_csv(out / "mc_raw_check.csv")
        for col, err in errors.items():
            limit = 1e-5 if "kvarh" in col else 1e-7
            if not np.isfinite(err) or err > limit:
                raise ValueError(f"Monte Carlo raw mismatch in {col}: {err}")
        audit = compare(tables)
        audit.to_csv(out / "table_cell_check.csv", index=False)
        draw(tables, series, read, locate, ROOT / "inputs", out)
        (out / "record_sources.json").write_text(json.dumps(provenance, indent=2))
        diff = audit[~audit.match]
        print(
            f"{len(tables)} numeric tables, 2 editorial tables, 12 figures. {len(diff)} differing cells of {len(audit)}."
        )
        if len(diff):
            print(diff.to_string(index=False))
        if len(diff) or (args.strict_archive and not outside_archive.empty):
            sys.exit(2)


if __name__ == "__main__":
    main()
