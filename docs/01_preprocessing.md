# Bruker Profile Preprocessing

[Workflow overview](00_overview.md) · [Code](../msi_workflow/preprocessing/pipeline.py) · [CLI reference](16_commands.md)

## 1. Inputs

- **Raw Bruker flexImaging files:** `<acquisition>.dat` alongside matching `_info.txt` and `_poslog.txt` files. The reader reconciles the `.dat` binary offset table with the exported raster grid and position log.
- **Train / Holdout acquisition split:** At least **1 held-out acquisition** (`--holdout`) and at least **3 training acquisitions**.
  - *Leakage guardrail:* If multiple cryosections originate from the same biological specimen (`specimen_id`), assign all sections from that specimen to the **same side** of the train/holdout split.
- **Optional design & spatial metadata:**
  - Verified design TSV (`--design`) containing `acquisition_id`, `specimen_id`, `condition`, and `batch`.
  - Native coordinate ROI table (`--roi`) containing `acquisition_id`, `x`, `y`, `roi`, and optional `is_on_tissue` (`bool`) masks for comparable region analysis and downstream Track B background screening.

---

## 2. Processing Steps & Quantitative QC Gates

1. **Stream Spectra & Scan-Order Diagnostics**
   - Stream raw profile spectra per pixel without loading entire datasets into memory, recording raw TIC, scan order, and acquisition mean profiles (`profiles/`).
   - **QC checks:** Flag acquisitions with missing/corrupted raster pixels (`> 2%`), dead/zero detector channels, or strong scan-order TIC drift (`|Spearman r(scan_index, TIC)| > 0.5`).
2. **Training Window Proposal & Holdout Mass Alignment (`--align-mass`)**
   - Propose shared common $m/z$ integration windows from the training set mean/skyline profiles.
   - When `--align-mass` is enabled, fit a global offset or affine mass correction per acquisition using training landmarks.
   - **Acceptance gate:** Accept the fitted transform **only if** (a) held-out landmark residuals strictly decrease (`holdout_rmse_after < holdout_rmse_before`), and (b) the calibrated $m/z$ axis stays within physical acquisition bounds (`[mz_min, mz_max]`). Otherwise, revert to the uncalibrated axis and record `alignment_accepted = False` in `mass_qc.tsv`.
3. **Local Baseline Subtraction & Flank-Noise Detection**
   - Estimate local spectral baselines and integrate baseline-subtracted peak areas across the proposed windows.
   - Compute binary detection flags (`detected`) using the **local flank-noise rule** ($\text{SNR}_{\text{local}} \ge \text{threshold}$) independently of raw peak abundance.
4. **Downstream Evaluation & Audit Handoff**
   - Evaluate scaling methods and window sensitivity in [Normalization](06_normalization.md), preserving held-out metrics alongside the run.
   - Audit competing peak apices, split windows, and mass residuals in [Peak quality control](05_peak_quality_control.md) before biological contrast testing.

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow preprocess \
  --raw RAW_DIR \
  --out PROFILE_RUN \
  --design metadata/design.tsv \
  --roi metadata/rois.tsv \
  --holdout ACQUISITION_A ACQUISITION_B \
  --align-mass
```

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Shape Contract |
| :--- | :--- | :--- |
| `manifest.tsv` | TSV | `acquisition_id`, `specimen_id`, `polarity`, `n_pixels`, `mz_min`, `mz_max`, `raw_tic_median`, `qc_status` (reused by Track B centroid extraction) |
| `acquisition_qc.tsv` | TSV | Per-acquisition missing pixel count, zero-channel count, scan-order TIC drift slope, and pass/warn flags |
| `mass_qc.tsv` | TSV | `acquisition_id`, `split` (`train`/`holdout`), `model_type`, `pre_rmse_ppm`, `post_rmse_ppm`, `alignment_accepted` |
| `features.tsv` | TSV | `feature_id`, `mz_center`, `mz_left`, `mz_right`, `window_width_ppm`, `train_detection_rate`, `holdout_detection_rate` |
| `matrix/<acquisition_id>.npz` | NumPy Archive | • `values`: `float32 (n_pixels, n_features)` — baseline-subtracted integrated areas<br>• `detected`: `bool (n_pixels, n_features)` — flank-noise binary detection mask<br>• `mz`: `float64 (n_features,)` — shared window centers<br>• `x`, `y`: `float32 (n_pixels,)` — native physical raster coordinates ($\mu\text{m}$)<br>• `roi`: `str (n_pixels,)` — anatomical region label (`"off_tissue"` if outside tissue)<br>• `tic`, `median`: `float32 (n_pixels,)` — pixel-level raw TIC and non-zero median intensity |
| `profiles/` & `maps/` | Binary / PNG | Mean/skyline spectra and spatial TIC / scan-order diagnostic maps |

> **Mass Accuracy & Track B Note:** Profile landmarks in this stage enforce *relative* cross-acquisition $m/z$ consistency without external chemical standards. If acquisitions exhibit non-linear spatial/space-charge drift or require absolute mass calibration via verified matrix ($M+0$/$M+1$) and endogenous isotopic anchors, run Track B ([Matrix-ion search](03_matrix_ion_search.md) $\rightarrow$ [Peak alignment](04_peak_alignment.md)) and bridge outputs via the schema adapter. Log run-specific anomalies and pilot QC summaries in [Results index](../results/README.md).