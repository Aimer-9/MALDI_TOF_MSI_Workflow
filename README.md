# MALDI-TOF MSI Workflow (`msi_workflow`)

An end-to-end Python workflow for Bruker flexImaging / rapifleX MALDI-TOF mass spectrometry imaging (MSI) data—from raw profile spectra and mass calibration through spatial domain segmentation, optical photo pairing, metabolite annotation, differential analysis, and pathway screening.

## Key Features

- **Dual Upstream Preprocessing Tracks ([Workflow Overview](docs/00_overview.md)):**
  - **Track A (Profile Common-Window):** Fast Bruker DAT profile reading, landmark-audited relative mass alignment (`preprocess --align-mass`), trial comparison (`compare-preprocessing`), peak alignment audit (`audit-peaks`), and within-group signal review (`review-ion-strength`).
  - **Track B (Centroid Adaptive Alignment):** Low-SNR binary centroid caching (`extract-centroids`), polarity-specific matrix-ion screening (`search-matrix-ions`), progressive SNR sweeps (`progressive-align`), and 4D Thin-Plate Spline `[m/z, x, y, log10(TIC)]` hybrid-anchor calibration with resolution-scaled KDE (`adaptive-align`), bridged to downstream stages via `adapt-matrix`.
- **Normalization & Drift Control (`normalize`):** Benchmarks `none`, `tic`, `median`, `rms`, and `rms_detrend` (within-section scan-order/`y` detrending) using interleaved spatial-tile dispersion and rank-agreement checks.
- **Multi-Paradigm Spatial Segmentation (`segment`):** Benchmarks up to **11 clustering engines across 4 paradigms** (`kmeans`, `bisecting_kmeans`, `gmm`, `sa_kmeans`, `ssc`, `hmrf`, `spatial_leiden`, `umap_hdbscan`, `spatial_gae`, `snn`, `snn_leiden`) across swept domain counts (`--domains`) and graph/density resolutions (`--resolutions`), supporting both leakage-free train/holdout validation and all-section joint fitting (`--fit-all`), Hungarian label alignment, consensus maps, and optional brightfield photo overlays (`--photo-pairing`).
- **Metabolite Annotation, Differential & Pathway Analysis (`annotate`, `differential-pathways`, `screen-pathways`):** Exact-mass and multi-adduct matching against KEGG reference tables, matrix-ion stripping (`--matrix-strip`), optional matrix-control drift adjustment (`--matrix-control-adjust`), specimen/acquisition-level permutation tests, and ambiguity-weighted mouse KEGG pathway screening.
- **Spatial Registration & Multi-Omics (`pair-photo`, `register-sections`, `integrate-multiomics`, `atlas-*`):** Same-section brightfield coordinate pairing, between-section metabolic registration, exploratory mouse brain atlas tools, and spatial transcriptomics grid handoff.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `msi_workflow/` | Core Python package (`preprocessing/`, `spatial/`, `annotation/`, `statistics/`) |
| `docs/` | Stage-by-stage technical guides ([00_overview.md](docs/00_overview.md) – [16_commands.md](docs/16_commands.md)) |
| `references/` | Polarity-specific MALDI matrix-ion reference catalogs (`1,5-DAN`, `DHB`, `CHCA`, `9-AA`, `NEDC`) |
| `tests/` | Unit and stage-contract tests (`test_stage_contracts.py`, `test_isotopic_anchors.py`) |
| `ARCHITECTURE.md` | Detailed module architecture and data handoff contracts |

## Requirements

- **Python 3.9+** with `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `Pillow`
- **Optional:**
  - `R` + `igraph` for `spatial_leiden` and `snn_leiden`
  - `umap-learn`, `hdbscan` for `umap_hdbscan`
  - `torch` for `spatial_gae`
  - `anndata` for H5AD export and `integrate-multiomics`

## Quick Start

Run from the repository root:

```bash
# List all available stages
python -m msi_workflow --help

# 1. Preprocess baseline and mass-aligned profile runs
python -m msi_workflow preprocess \
  --raw /path/to/raw_msi \
  --out runs/01_baseline \
  --holdout SAMPLE_A_HOLD SAMPLE_B_HOLD

python -m msi_workflow preprocess \
  --raw /path/to/raw_msi \
  --out runs/01_aligned \
  --holdout SAMPLE_A_HOLD SAMPLE_B_HOLD \
  --align-mass

# 2. Compare trials, audit peaks, and benchmark normalization
python -m msi_workflow compare-preprocessing \
  --baseline runs/01_baseline --aligned runs/01_aligned --out runs/02_trial_qc

python -m msi_workflow audit-peaks \
  --baseline runs/01_baseline --aligned runs/01_aligned --out runs/03_peak_audit

python -m msi_workflow normalize \
  --run runs/01_aligned --audit runs/03_peak_audit \
  --methods none tic median rms rms_detrend --out runs/05_normalization

# 3. Spatial domain segmentation (e.g., SNN, SNN-Leiden, and SSC)
python -m msi_workflow segment \
  --run runs/01_aligned \
  --audit runs/03_peak_audit \
  --shortlist runs/02_trial_qc/contrast_review.tsv \
  --norm-summary runs/05_normalization/summary.json \
  --methods snn snn_leiden ssc \
  --reference-method ssc \
  --domains 3 4 5 6 \
  --out runs/07_domains

# 4. Differential & pathway analysis
python -m msi_workflow differential-pathways \
  --run runs/01_aligned \
  --audit runs/03_peak_audit \
  --roi-masks runs/07_domains/roi_masks \
  --raw /path/to/raw_msi \
  --reference /path/to/kegg_reference \
  --out runs/09_differential
```

See [docs/16_commands.md](docs/16_commands.md) for the complete CLI reference.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
