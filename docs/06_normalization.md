# Pixel Intensity Normalization & Scaling Evaluation

[Workflow overview](00_overview.md) · [Preprocessing](01_preprocessing.md) · [Peak alignment](04_peak_alignment.md) · [Peak quality control](05_peak_quality_control.md) · [Code](../msi_workflow/preprocessing/normalization.py) · [CLI reference](16_commands.md)

## 1. Inputs & Scaling Rules

This stage evaluates pixel-wise intensity scaling within selected anatomical ROIs (`roi != "off_tissue"`). It runs automatically inside [Profile preprocessing](01_preprocessing.md) and can also be invoked standalone on either Track A profile runs or adapter-converted Track B ([Peak alignment](04_peak_alignment.md)) runs.

- **Input Run (`--run`):** Run directory containing `manifest.tsv`, `features.tsv`, and `matrix/<acquisition_id>.npz` (with raw `values`, Boolean `detected`, `x`, `y`, `roi`, `tic`, and `median`).
  - *Track B denominator rule:* When evaluating an adapter-converted adaptive alignment run, `tic` corresponds to the **post-matrix-stripping centroid intensity sum** (while `raw_tic` is preserved separately for provenance) so matrix spray gradients do not bias scaling.
- **Optional Peak Audit (`--audit`):** `peak_index.tsv` from [Peak quality control](05_peak_quality_control.md) to restrict technical agreement benchmarks to `qc_flag == "pass"` features.
- **Candidate Scaling Methods:**
  - `none`: Retains unscaled baseline-subtracted peak areas (`values`).
  - `tic`: Divides each pixel’s feature vector by its per-pixel `tic`.
  - `median`: Divides each pixel’s feature vector by its per-pixel `median` intensity.
  - `rms` *(optional)*: Divides each pixel’s feature vector by its root-mean-square intensity.
- **Zero-Denominator & Detection Guardrails:**
  - Exclude pixels where `tic <= 0` or the selected denominator `<= 0` (`valid_pixel = False`).
  - Keep `detected` strictly as a **separate Boolean observation**; intensity scaling never alters binary detection flags.
  - Preserve raw `values` in `matrix/<acquisition_id>.npz` non-destructively so downstream differential models can re-scale on the fly for sensitivity checks.

---

## 2. Evaluation Sequence & Selection Criteria

```mermaid
flowchart LR
    A["Matrix (.npz) + ROI masks"] --> B["1. 12×12 interleaved tile<br/>technical precision"]
    B --> C["2. Sentinel ion rank correlation<br/>& dominant-ion check"]
    C --> D["3. Train vs. Holdout<br/>normalization_qc.tsv"]
    D --> E["Selected method in summary.json<br/>-> Stages 09 & 12"]
```

1. **Local `12 × 12` Interleaved-Tile Technical Agreement**
   - Partition each acquisition’s native $x\text{–}y$ raster into contiguous `12 × 12` pixel tiles and restrict comparisons to **interleaved pixels (checkerboard parity A vs. B) sharing the same `roi`**.
   - Compute within-tile technical dispersion (relative MAD / CV across detected features) for each candidate method, recording the exact count of valid tiles (`n_valid_tiles`) and paired observations (`n_valid_obs`) so methods are compared on identical pixel support.
2. **Sentinel Ion Rank Correlation & Dominant-Ion Suppression Audit**
   - Compute Spearman rank correlations (`sentinel_spearman_r`) between scaled and raw spatial maps across conserved high-confidence sentinel ions.
   - Audit raw `tic` maps for strong scan-order gradients or localized hyper-abundant ions (`top1_ion_tic_share > 0.35`). If `tic` scaling severely distorts sentinel rank correlation (`sentinel_spearman_r < 0.85`) relative to `median`, flag TIC suppression (`tic_suppression_warn = True`) and favor `median`.
3. **Train / Holdout Review & Downstream Sensitivity Handoff**
   - Compare training and held-out dispersion metrics in `normalization_qc.tsv` and write the selected method (`selected_method`) to `summary.json`.
   - Downstream [Spatial segmentation](09_spatial_segmentation.md) and [Differential analysis](12_differential_analysis.md) read `selected_method` from `summary.json` to enforce uniform scaling across acquisitions; differential analysis additionally tests sensitivity against an alternative scaling method and fixed domain composition.

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow normalize \
  --run ALIGNED_RUN \
  --audit PEAK_AUDIT/peak_index.tsv \
  --methods none tic median \
  --out NORM_QC
```

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `normalization_qc.tsv` | TSV | Per-acquisition & split benchmark table: `acquisition_id`, `split` (`train`/`holdout`), `roi`, `method`, `n_valid_tiles`, `n_valid_obs`, `zero_denom_pixels`, `interleaved_rmad_median`, `interleaved_cv_median`, `sentinel_spearman_r`, `top1_ion_tic_share`, `tic_suppression_warn` (`bool`) |
| `summary.json` | JSON | Run-level decision record: `selected_method`, `fallback_method`, `train_rmad_improvement_pct`, `holdout_rmad_improvement_pct`, `sentinel_r_summary`, and `tic_suppression_acquisitions` |
| `normalization_diagnostics.png` | PNG | Multi-panel diagnostic comparing `12 × 12` interleaved dispersion across methods, sentinel map rank correlations, and raw TIC vs. top-ion spatial maps |

> **Provenance & Pilot Benchmarks:** Log run-specific scaling choices, TIC gradient warnings, and sensitivity overrides in [Results index](../results/README.md).