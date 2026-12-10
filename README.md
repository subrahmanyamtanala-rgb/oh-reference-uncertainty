# Reference-label uncertainty in battery State-of-Health validation

Code, results, figures, and audit artifacts for:

> Subrahmanyam Tanala, *"Reference-label uncertainty in battery State-of-Health validation: label-anchored Gaussian processes and Monte Carlo sensitivity analysis"*, submitted to *Measurement* (Elsevier).

## Repository Contents

- `code/`:
  - `gpfull.py`: Gaussian process with full (within-cell correlated) label covariance and analytic gradients.
  - `gphier.py`: Hierarchical GP with a per-cell random offset.
  - `p3_pipeline.py`: Leave-one-battery-out (LOBO) validation, cross-cell variance recalibration (`optimize=True` nested default), scoring rules (CRPS, Interval Score, $z_{\mathrm{rms}}$), paired cell comparisons, Mahalanobis OOD detection, and Monte Carlo propagation.
  - `p4_pipeline.py`: Hierarchical LOBO/recalibration, synthetic label-noise and covariance-misspecification (`misspec`) stress tests, and Monte Carlo propagation with refitted hyperparameters.
  - `p4_ecm_sens.py`: History-aware 1RC ECM identification (`burn`, `nstep`) and raw NASA `.mat` reference discharge verification (`inspect_reference_discharges`).
  - `p4_run_all.py`: Driver script for hierarchical GP, nested recalibration, D3 metrological budget sensitivity, synthetic misspecification, refitted Monte Carlo, and ECM window sensitivity.
  - `p3_revision_notebook.ipynb`: Complete analysis notebook with saved cell outputs.
- `results/`: CSV tables for LOBO, per-cell metrics, paired comparisons, OOD diagnostics, outlier sensitivity, Monte Carlo summaries, and ECM feature variants.
- `audit_results/`: Supplementary verification CSVs including nested vs. frozen inner-loop recalibration (`d3_recal_comparison.csv`, `d3_inner_zrms.csv`), D3 Bio-Logic/Binder MK53 budget sensitivity (`d3_budget_sens.csv`), D2/D3 covariance-misspecification tests (`d2_synth_misspec.csv`, `d3_synth_misspec.csv`), and the 4-cell NASA RW9–RW12 expansion (`d2_4cell_lobo.csv`, `d2_4cell_percell.csv`, `d2_4cell_paired.csv`, `d2_4cell_window_sens.csv`).
- `figures/`: Manuscript figures (PNG, 400 dpi).

## Public Data Sources (Not Redistributed)

- **NASA Randomized Battery Usage Data Set (RW9–RW12)**: NASA Ames Prognostics Data Repository (`Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post.zip`). Raw `.mat` inspection confirms `1.000 A` reference discharges across RW9–RW12.
- **Oxford Battery Degradation Dataset 1**: University of Oxford Research Archive, `doi:10.5287/bodleian:KO2kdmYGg`.

## Reproducing Analyses

```bash
python -I code/p4_run_all.py <path-to-cached-features> <path-to-raw-mat-data> <output-dir>
```
