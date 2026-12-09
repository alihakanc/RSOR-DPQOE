# RSOR-DPQOE v10.17

Reproduction package for the 9 December 2026 revision of “Reactive-Support-Aware Dynamic P–Q Envelopes for PV-Rich Low-Voltage Networks”. The nominal comparison uses a common two-pass VSOR–CSOR envelope and coordinated dispatch. The daily result concerns inverter reactive **absorption** in kvarh. Utilized PV and PV–BESS AC output have different physical definitions.

## Reproduce the paper exhibits

For the figures as typeset in the manuscript, see [manuscript artwork](manuscript_assets/README.md). The commands below generate independent redraws and check the numerical tables.

Use Python 3.11 in the repository root. In a virtual environment run

```sh
python -m pip install -r requirements.txt
python reproduce.py --output results
```

The program uses the bundled model, coordinates and archived records. It regenerates the 100-sample design with NumPy seed 13013, builds 12 PNG/PDF figures, exports 13 numeric tables, copies the two editorial tables, and checks 331 entries against the displayed precision of the revision. A numerical mismatch gives exit code 2 and appears in `table_cell_check.csv`. A dash in the reference means an unreported or undefined entry. The selected-dispatch stress experiment uses seed 17417. The optional limited Monte Carlo suite uses 12012 and is a separate experiment.

`results/record_sources.json` identifies the source of each consumed experiment record. `mc_raw_check.csv` compares the paired results with a second integration of all 200 archived daily histories. `verified/` contains the figures, tables and comparison results obtained during the local verification. The schematics and quantitative redraws reproduce the content identified in the revision. Their typesetting and original vector artwork may differ. See REPRODUCTION_TR.md for each exhibit and the runs tested.

## Re-run the physical model

Run these commands in order for a new full simulation. Output directories should start empty for a new experiment. The archive runner supports resuming its own compatible runs. The compact preset is the paper's nine-point parameter grid; the full preset is a wider experiment.

```sh
python code/run_v10_17_article_pipeline.py --phase deterministic --preset compact
python code/run_v10_17_article_pipeline.py --phase suite --preset compact
python code/run_v10_17_article_pipeline.py --phase mc --samples 100
python reviewer_v10_17/run_reviewer_experiments.py --only all
python reviewer_v10_17/stress_independent_dispatch.py
python reviewer_v10_17/audit_paired_monte_carlo.py
python reproduce.py --live-root . --require-live --output results_full
```

The last command requires the new output files. Without `--require-live`, `--live-root` can also be used for a partial replay and will label any archived inputs in the provenance file. To run just the nominal models use `python code/run_v10_17.py --mode both --steps 144`. To verify 1,104 archived critical dispatches in OpenDSS without running the original 200 daily simulations use

```sh
python publication/replay_selected.py --output critical_replayed.csv
```

The original selection uses the daily voltage/loading extrema and the thresholds recorded in the archived Monte Carlo audit. The compact replay contains these selected generator commands and load conditions. To reintegrate all daily histories after a full run use `python publication/check_mc_raw.py . integrated.csv`.

## Files and provenance

- `inputs/` contains the modified feeder, the 55-house load series, the PV profile, the house mapping, and IEEE reference tables. `Buscoords.csv` comes from the IEEE European LV Test Feeder v2 distribution, European_LV_CSV/Buscoords.csv. It is used for drawing the feeder. Both the time series and the model use 144 ten-minute intervals per day.
- `code/` contains the v10.17 model and original runners. `reviewer_v10_17/` contains the reviewer-experiment scripts. The path to the coordinates in reviewer_figures.py has been made relative to the packaged inputs. The solver core is unchanged. The older article-asset builder remains part of the original code; the December exhibit entry point is reproduce.py.
- `archived_records.zip` contains the selected original CSV/JSON records, with their original relative names and SHA-256 checksums in records_sha256.csv. Historic paths recorded in the source manifests are provenance. The figure and table builder uses package-relative paths.
- `publication/` contains the December redraws, reference table values transcribed from the manuscript, and the compact Monte Carlo verification inputs. The expected table values serve only as comparison targets. Tables 1–2 are editorial text from the revision. Other tables are calculated from model records.
- `input_code_sha256.csv` records the identity of model inputs, scripts, and the two derived Monte Carlo verification data files. `verified/test_environment.json` identifies the environment actually used here. requirements.txt pins the archived computation and plotting stack. The local verification reused an existing Python environment with the same OpenDSS engine and different plotting/numerical library versions.


## Full Monte Carlo rerun

All 100 daily Base/RSOR pairs have now been simulated again in a clean directory. The physical model, inputs, random seed, experiment runners and scoring rules match the verified v10.17 package. See verified/mc100/Tam_MC_Karsilastirmasi.md and verified/mc100/Deney_Sonuclari.json for the measured differences at full precision. The one-pair check in the earlier audit was an intermediate verification.

When complete live Monte Carlo histories and the associated paired audit are provided, reproduce.py now checks the live summaries against an independent integration of the same live histories. The original tolerances are retained. This prevents cross-run floating-point variation in peak line loading from being mistaken for an internal raw-record mismatch. mc_raw_check_source.txt identifies the records used. mc_archive_comparison.csv reports a separate comparison with the original archive and displays entries outside the original tolerances. Add --strict-archive if your acceptance condition also requires that cross-run threshold. The archived-only reproduction uses the same archived raw check as before.

For this verification, the MC-related exhibits in verified/ were refreshed from the newly solved daily records and newly selected replays. Other exhibits retain their earlier checks. The original compressed records remain the archival comparison source.

## Original manuscript artwork

See manuscript_assets/figure_index.csv for the final LaTeX artwork, including inline TikZ for Figure 2. The original files and editorial plotting code are in manuscript_assets/. verified/ contains independent reproductions.

The December 9 editorial update uses the rerun data for Figures 11–12. The plotting scripts and all 19 Monte Carlo verification records are included in `manuscript_assets/`. The physical model uses 10-minute steps. All results in this repository concern the physical model.
