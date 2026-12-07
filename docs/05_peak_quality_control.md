# Peak Alignment & Signal Quality Review

[Workflow overview](00_overview.md) · [Preprocessing](01_preprocessing.md) · [Peak alignment](04_peak_alignment.md) · [Normalization](06_normalization.md) · [CLI reference](16_commands.md)

## 1. Inputs & Prerequisites

- **Baseline & Aligned Runs:**
  - `BASELINE_RUN`: Unaligned profile preprocessing directory from [Preprocessing](01_preprocessing.md).
  - `ALIGNED_RUN`: Either a mass-aligned profile run (`--align-mass` from [Preprocessing](01_preprocessing.md)) **or** an adapter-converted centroid alignment run (`progressive-align` / `adaptive-align` from [Peak alignment](04_peak_alignment.md)).
- **Verified Experimental Design (`--design`):** Design TSV mapping `acquisition_id` to `specimen_id`, `condition`, and `batch` (required for within-group strength distributions and specimen-grouped leave-one-out sensitivity checks).
- **Optional Centroid Cache (`--cache`):** When auditing an adapter-converted Track B run, supply `CENTROID_CACHE` from [Centroid extraction](02_centroid_extraction.md) so `audit-peaks` can overlay raw local profile/centroid apices around each aligned mode.

---

## 2. Three-Stage Audit Sequence & Flagging Criteria

```mermaid
flowchart LR
    A["Baseline vs. Aligned runs + design.tsv"] --> B["1. compare-preprocessing<br/>Feature matching & LOO stability"]
    B --> C["2. audit-peaks<br/>Local window apices & ppm residuals"]
    C --> D["3. review-ion-strength<br/>Within-group detection & quantiles"]
    D --> E["Qualified feature flags -> Stages 06, 09 & 12"]
```

1. **Compare Preprocessing Settings (`compare-preprocessing`)**
   - Match features between `BASELINE_RUN` and `ALIGNED_RUN` within a `±10 ppm` tolerance, comparing technical QC metrics, detection consistency, and preliminary contrast effect directions.
   - Perform **leave-one-acquisition-out (LOO)** (and specimen-grouped LOO when multiple sections share a `specimen_id`) sensitivity checks. Flag features whose contrast direction flips (`sign_flip = True`) or whose effect size shifts by `> 50%` upon removing a single acquisition.
2. **Audit Individual Peaks (`audit-peaks`)**
   - Overlay before- and after-alignment mean/skyline profiles across a shared local $m/z$ window (`±50 ppm` around each feature center).
   - Track signed/absolute mass residuals (`residual_ppm`), local flank SNR, peak-splitting events, and **competing apices** (secondary local maxima within the integration window reaching `> 40%` of the primary apex height).
3. **Review Within-Group Signal Distributions (`review-ion-strength`)**
   - Evaluate detection fraction (`detected` rate), intensity quantiles (`p10`, `p50`, `p90`), and mass residuals stratified by `condition`, `batch`, and `acquisition_id` across the contrast shortlist.
   - **Localized-ion protection:** An ion may exhibit low global detection in one section yet maintain tight $m/z$ consistency (`|residual_ppm| <= 5.0`) and strong regional signal where detected. Inspect both local spectral overlays (`peak_alignment_atlas.pdf`) and native $x\text{–}y$ spatial maps before excluding regionally concentrated ions.

---

## 3. Run Commands & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow compare-preprocessing \
  --baseline BASELINE_RUN \
  --aligned ALIGNED_RUN \
  --design metadata/design.tsv \
  --out TRIAL_QC

python -m msi_workflow audit-peaks \
  --baseline BASELINE_RUN \
  --aligned ALIGNED_RUN \
  --cache CENTROID_CACHE \
  --out PEAK_AUDIT

python -m msi_workflow review-ion-strength \
  --aligned ALIGNED_RUN \
  --audit PEAK_AUDIT \
  --shortlist TRIAL_QC/contrast_review.tsv \
  --design metadata/design.tsv \
  --out STRENGTH_QC
```

### Output Artifacts & Canonical Schema

| Step | Output Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- | :--- |
| **Compare preprocessing** | `contrast_review.tsv` | TSV | `feature_id`, `mz_baseline`, `mz_aligned`, `mz_shift_ppm`, `det_rate_diff`, `log2fc_baseline`, `log2fc_aligned`, `direction_consistent` (`bool`), `in_shortlist` (`bool`) |
| | `effect_sensitivity.tsv` | TSV | LOO stability metrics: `feature_id`, `full_effect`, `loo_min_effect`, `loo_max_effect`, `sign_flip` (`bool`), `driver_acquisition_id` |
| | `trial_comparison.png` | PNG | Summary diagnostic comparing technical QC, matched feature counts, and effect-size concordance |
| **Audit each peak** | `peak_index.tsv` | TSV | Master feature QC flag table consumed by Stages `06`, `09`, and `12`: `feature_id`, `mz_center`, `median_residual_ppm`, `iqr_residual_ppm`, `median_local_snr`, `competing_apex_rate`, `qc_flag` (`pass` / `warn_competing_apex` / `warn_drift` / `exclude`) |
| | `acquisition_peak_audit.tsv` | TSV | Per-acquisition breakdown: `acquisition_id`, `feature_id`, `obs_apex_mz`, `signed_residual_ppm`, `local_snr`, `n_local_apices`, `apex_shifted` (`bool`) |
| | `peak_alignment_atlas.pdf` | PDF | Multi-page local window spectral overlays (`baseline` vs. `aligned`) for audited and flagged features |
| **Review signal distribution** | `peak_group_review.tsv` | TSV | Within-group summary: `feature_id`, `condition`, `n_acquisitions`, `group_det_rate_median`, `group_intensity_p50`, `group_residual_iqr_ppm`, `spatial_concentration_flag` (`bool`) |
| | `acquisition_signal_distribution.tsv` | TSV | Per-acquisition intensity quantiles (`p10`, `p25`, `p50`, `p75`, `p90`), zero-fraction, and residual distributions |
| | `shortlist_group_strength.pdf` | PDF | Multi-page box/violin distributions and native $x\text{–}y$ spatial thumbnails for shortlist candidates |

> **Downstream Handoff:** Carry `peak_index.tsv` (`qc_flag`) forward into [Normalization](06_normalization.md), [Spatial segmentation](09_spatial_segmentation.md), and [Differential analysis](12_differential_analysis.md) to run primary vs. strict-QC sensitivity analyses. Archive project-specific atlas and group-strength runs in [Results index](../results/README.md).