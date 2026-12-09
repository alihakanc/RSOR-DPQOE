# Manuscript artwork
These are the authors’ submission artwork and selected source data from the final editorial LaTeX package. The manuscript reads eleven PDFs directly. Figure 2 is an inline TikZ figure. Its complete figure environment is in figure_02_as_typeset.tex. The supplied region.pdf and PNG are standalone views. The two supplied TikZ files are also preserved. figure_index.csv maps all twelve figures to their source and filenames. source_sha256.csv records the byte identity of copied files.

The authors’ rebuild_final_figures.py uses figure_data/ to draw Figures 3 and 5–12. To exercise it, copy this directory to a temporary location and run python rebuild_final_figures.py from that copy. It writes to the local figures/ directory. Figure 4 is supplied as original artwork. The independent redraws and Monte Carlo verification outputs in ../verified/ use the physical-model reproduction workflow described in the main README. tables/mc.tex is the source for manuscript Table 13.

## December 9 manuscript update

Figures 11 and 12 use the independent rerun of the 100 paired scenarios. The source files are in `figure_data/mc_reproduction/`. The 19 records include 100 paired outcomes, 200 daily security observations, and 1,104 fixed-dispatch replays. Run `python rebuild_mc_figures.py` in a working copy to rebuild just these two figures. Both drawing scripts write files into `figures/`.

The current Figure 12(c) uses 22 bins with symmetric bounds set by the largest absolute replay difference plus 0.03 in plotted units. The editorial input and the previously verified rerun now use the same records. All 44 per-method bin counts agree. The comparison in `figure_12c_histogram_check.csv` checks data alignment. The earlier archived-run comparison in `../verified/mc100/` documents a different comparison and binning rule.
