# Differential Ion Analysis

[Workflow overview](00_overview.md) · [Peak quality control](05_peak_quality_control.md) · [Normalization](06_normalization.md) · [Spatial segmentation](09_spatial_segmentation.md) · [Pathway analysis](13_pathway_analysis.md) · [Code](../msi_workflow/statistics/) · [CLI reference](16_commands.md)

## 1. Inputs & Statistical Guardrails

- **Preprocessed & Normalized Run (`RUN_DIR`):** Either a [Profile preprocessing](01_preprocessing.md) directory or an adapter-converted Track B ([Peak alignment](04_peak_alignment.md)) directory containing `manifest.tsv`, `features.tsv`, and `matrix/<acquisition_id>.npz`.
- **Quality Control & Scaling Inputs:**
  - `PEAK_AUDIT/peak_index.tsv` (from [Peak quality control](05_peak_quality_control.md)): Filters the testable feature panel using `qc_flag` and detection rates.
  - `NORM_QC/summary.json` (from [Normalization](06_normalization.md)): Supplies the primary `selected_method` (`tic` or `median`), while retaining raw `.npz` values to evaluate alternative scaling sensitivity.
- **Native Metabolic Domain Masks (`ROI_MASKS`):** Per-acquisition `roi_masks/<acquisition_id>.tsv` (`x`, `y`, `roi`) from [Spatial segmentation](09_spatial_segmentation.md). Every analyzed domain must contain at least `--min-domain-pixels` (default `50`) valid pixels per acquisition.
- **Metadata & Reference (`RAW` / `DESIGN_TSV` & `KEGG_REFERENCE`):** Verified `design.tsv` (`acquisition_id`, `specimen_id`, `condition`, `batch`), original acquisition timestamps/laser settings (for technical confounder checks), and the KEGG reference directory for downstream [Pathway analysis](13_pathway_analysis.md) handoff.
- **Anti-Pseudoreplication Guardrail:** Individual pixels within a section are technical sub-observations of a single acquisition, **never** independent biological replicates. All hypothesis tests must aggregate intensities and detection rates to the `acquisition_id` or `specimen_id` level prior to inference.

---

## 2. Dual Inference Regimes & Sensitivity Checks

```mermaid
flowchart TD
    In["Normalized Matrix (.npz) + Native ROI masks + Peak QC + Design"] --> Agg["1. Aggregate per-acquisition & per-ROI<br/>mean intensity & detection fraction"]
    Agg --> Panel["2. Filter testable panel via<br/>detection & alignment QC flags"]
    Panel --> Branch{"Independent specimens<br/>≥ 3 per group?"}

    %% Regime A: Specimen-level
    Branch -->|Yes| Spec["Specimen-Level Inference (contrasts.py)<br/>Aggregate sections by specimen_id<br/>Batch-adjusted linear model + HC3 SEs"]

    %% Regime B: Acquisition-level
    Branch -->|No / Pilot| Acq["Acquisition-Level Inference (differential.py)<br/>Signed log2FC + exchangeability-aware<br/>conditional label permutations + BH FDR"]

    Spec & Acq --> Sens["3. Mandatory Sensitivity Suite<br/>• Alternative scaling (median vs. TIC)<br/>• Fixed domain-mixture composition<br/>• Leave-one-acquisition-out (LOO)<br/>• Scan-time & laser-power correlation"]
    Sens --> Out["differential_features.tsv & priority_features.tsv<br/>-> Stage 13 Pathway Analysis"]
```

### Regime A: Acquisition-Level Contrast & Sensitivity Workflow (`differential.py`)
Used when evaluating acquisition-level contrasts (such as pilot two-group designs with limited biological specimen replication):
1. **Within-ROI Aggregation & Composition Sensitivity:** Aggregate primary normalized intensity and binary detection fraction within each selected native `roi` per acquisition. Compare results against an alternative normalization (`median` vs. `tic`) and a **fixed domain-mixture composition** (weighting domains by cohort-average area fractions) to separate genuine metabolic shifts from regional area changes.
2. **Testable Panel & Technical Confounder Audit:** Restrict testing to features passing detection and alignment QC flags. Audit effect-direction stability under **leave-one-acquisition-out (LOO)** deletion (`loo_direction_stable`) and check correlations with acquisition order/timestamp and laser power (`tech_confounded`).
3. **Signed Effect & Exchangeability-Aware Permutations:** Compute the signed $\log_2$ fold change (`log2fc`) and evaluate empirical $p$-values via conditional label permutations with Benjamini–Hochberg (`BH`) adjustment. Respect `specimen_id` and `batch` structure when defining exchangeable permutation blocks (never splitting sections from the same specimen across opposite contrast arms), and interpret nominal significance strictly in light of specimen replication. Large allocation spaces use 10,000 reproducible rows including the observed labels.

### Regime B: Specimen-Level Inference (`contrasts.py`)
Used whenever the experimental design provides **at least 3 independent biological specimens (`specimen_id`) per condition** and an estimable batch design:
1. **Specimen Aggregation:** Collapse multiple technical acquisitions belonging to the same `specimen_id` and `--analysis-roi` into a single specimen-level summary observation.
2. **Batch-Adjusted Model with HC3 Standard Errors:** Fit an ordinary/weighted least-squares contrast model (`intensity ~ condition + batch`) using **HC3 heteroskedasticity-consistent standard errors** to guard against small-sample variance misspecification, reporting BH-adjusted FDR (`q_value`).

---

## 3. Run Commands & Output Data Contract

### CLI Execution

```bash
# 1. Acquisition-level differential & sensitivity workflow (with KEGG pathway handoff)
python -m msi_workflow differential-pathways \
  --run RUN_DIR \
  --audit PEAK_AUDIT/peak_index.tsv \
  --roi-masks DOMAIN_RUN/roi_masks \
  --raw RAW_DIR \
  --reference KEGG_REFERENCE \
  --min-domain-pixels 50 \
  --out DIFFERENTIAL_OUT

# 2. Specimen-level inference with batch adjustment and HC3 standard errors
python -m msi_workflow preprocess \
  --raw RAW_DIR \
  --out SPECIMEN_RUN \
  --design metadata/design.tsv \
  --roi-dir DOMAIN_RUN/roi_masks \
  --analysis-roi domain_1 \
  --holdout ACQUISITION_A ACQUISITION_B \
  --infer
```

### Output Artifacts & Canonical Schema

| Regime / Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `differential_features.tsv` *(Acquisition-level)* | TSV | Full testable ion contrast table consumed by [Pathway analysis](13_pathway_analysis.md):<br>• `feature_id` (`str`), `mz` (`float64`), `roi` (`str`), `qc_flag` (`str`)<br>• `mean_group_a`, `mean_group_b`, `det_rate_a`, `det_rate_b`, `log2fc` (`float64`)<br>• `perm_pvalue` (`float64`), `bh_fdr` (`float64`)<br>• `alt_norm_log2fc` (`float64`), `fixed_mixture_log2fc` (`float64`) — sensitivity effects<br>• `loo_direction_stable` (`bool`), `max_tech_confounder_r` (`float32`), `is_priority` (`bool`) |
| `priority_features.tsv` *(Acquisition-level)* | TSV | Subset of `differential_features.tsv` passing `bh_fdr` / effect thresholds, `loo_direction_stable == True`, and scaling/composition sensitivity checks |
| `acquisition_intensities.tsv` | TSV | Long/wide acquisition-by-ROI aggregated intensity and detection matrix (`acquisition_id`, `specimen_id`, `condition`, `batch`, `roi`, `n_valid_pixels`, `feature_id`, `norm_intensity`, `det_rate`) |
| `acquisition_design.tsv` | TSV | Verified analysis design table recording `acquisition_id`, `specimen_id`, `condition`, `batch`, `acquisition_timestamp`, `laser_power`, and per-domain pixel counts |
| `differential.tsv` *(Specimen-level)* | TSV | Specimen-aggregated contrast results: `feature_id`, `mz`, `analysis_roi`, `n_specimens_a`, `n_specimens_b`, `effect_log2fc`, `hc3_se`, `t_stat`, `pvalue`, `bh_fdr`, `estimable` (`bool`) |

> **Downstream Handoff:** Pass `differential_features.tsv` directly into [Pathway analysis](13_pathway_analysis.md) for ambiguity-weighted pathway scoring. Document cohort design limitations, exchangeability constraints, and pilot differential runs in [Results index](../results/README.md).