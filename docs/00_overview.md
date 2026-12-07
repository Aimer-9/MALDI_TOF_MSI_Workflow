# MALDI-TOF MSI Workflow Overview

[Introduction in English](00_introduction_en.md) · [简体中文入门](00_introduction_zh.md)

This workflow converts Bruker flexImaging profile spectra into reproducible, spatially resolved pixel-by-ion matrices and performs native-coordinate domain segmentation, differential testing, and pathway analysis. All stage guides adhere to the project’s [MSI standard](../../msi_agents.md).

- **Execution root:** `project_msi/` (using the dedicated MSI Python environment)
- **References:** [CLI Reference](16_commands.md) · [Code Architecture](../ARCHITECTURE.md) · [Results Index](../results/README.md)

---

## 1. End-to-End Pipeline Topology

The pipeline supports two upstream feature-extraction tracks that converge into a unified downstream spatial and statistical framework:
- **Track A (Profile Common-Window Track):** Fast quantification over shared $m/z$ windows (`P`).
- **Track B (Centroid Adaptive-Alignment Track):** Drift-corrected, matrix-stripped, decoy-FDR-controlled peak alignment (`C -> M -> A -> Alt`), bridged to downstream modules via a schema adapter.

```mermaid
flowchart TD
    Raw["Bruker profile spectra, x–y positions, and specimen metadata"]

    %% Upstream Track A: Profile Windows
    Raw --> P["01. Preprocess profiles & quantify common windows"]

    %% Upstream Track B: Centroid Extraction & Adaptive Alignment
    Raw --> C["02. Extract reusable low-baseline pixel centroids"]
    C --> M["03. Screen matrix ions (M0/M1) & saturation"]
    C --> A["04. Progressive / 4D-calibrated adaptive alignment"]
    M -->|Validated matrix anchors & strip list| A
    A -->|Passes residual & FDR gates| Alt["Centroid feature matrix (H5AD / sparse)"]

    %% Convergence & Downstream Analysis
    P --> Q["05. Trial comparison & peak QC audit"]
    P --> N["06. Intensity normalization & detection flags"]
    Alt -.->|Schema adapter| Q
    Alt -.->|Schema adapter| N

    P & Alt --> L["07. Exact-mass & adduct compound hypotheses"]
    M -.->|Exclude matrix ions| L

    P -.-> I["08. Optional same-section photo pairing"]
    Q & N --> D["09. Native x–y metabolic domain segmentation"]
    D --> R["10–11. Optional section or atlas registration"]
    I -. Overlay .-> D
    D & Q --> S["12. Acquisition / specimen differential contrasts"]
    S & L --> H["13. Weighted pathway screen"]
    D & S --> MO["14. Spatial multi-omics grid handoff"]
```

---

## 2. Stage Guides & Handoff Contracts

| Stage | Guide | Primary Handoff Artifacts |
| :--- | :--- | :--- |
| 01. Profile intake & preprocessing | [Preprocessing](01_preprocessing.md) | Acquisition manifest, observed raster, mean spectra, common-window `.npz` matrices, and detection flags |
| 02. Pixel centroid extraction | [Centroid extraction](02_centroid_extraction.md) | Single-pass low-SNR binary centroid cache with per-pixel Parquet metadata, SNR, $\log_{10}(\text{TIC})$, and nearest-neighbor $\Delta m/z$ |
| 03. Matrix background & reference search | [Matrix-ion search](03_matrix_ion_search.md) | Polarity-specific matrix anchor candidates ($M+0$/$M+1$), saturation thresholds, and stripping whitelist |
| 04. Mass calibration & binning | [Peak alignment](04_peak_alignment.md) | 4D drift residuals, SNR gradient curves, decoy-FDR diagnostics, and qualified centroid matrix |
| 05. Trial comparison & peak review | [Peak quality control](05_peak_quality_control.md) | Contrast shortlist, alignment stability flags, and spatial/intensity distributions |
| 06. Intensity scaling | [Normalization](06_normalization.md) | Normalized quantitative matrix (none / TIC / median / RMS) and technical scaling QC |
| 07. Compound hypotheses | [Metabolite annotation](07_metabolite_annotation.md) | Mass-matched candidates with adduct, mass error, and candidate ambiguity |
| 08. Optional same-section optical mapping | [Photo pairing](08_photo_pairing.md) | MSI raster-to-brightfield coordinate table with a reviewed affine photo transform |
| 09. Metabolic domains | [Spatial segmentation](09_spatial_segmentation.md) | Native $x\text{–}y$ domain masks (classical, spatial statistical, SNN and Leiden graph, and graph-autoencoder clustering) and discriminant ion loadings |
| 10. Between-section deformation | [Section registration](10_section_registration.md) | Cross-section warp fields and independent-ion spatial validation |
| 11. Anatomical reference mapping | [Atlas registration](11_atlas_registration.md) | Candidate atlas regions, visual overlays, and registration fit scores |
| 12. Ion-level contrasts | [Differential analysis](12_differential_analysis.md) | Specimen/ROI summary statistics, effect sizes ($\log_2\text{FC}$), BH-FDR, and sensitivity checks |
| 13. Compound-to-pathway interpretation | [Pathway analysis](13_pathway_analysis.md) | Ambiguity-weighted pathway scores and contributing ion lists |
| 14. Spatial multi-omics | [Multi-omics integration](14_spatial_multiomics.md) | Spot-resampled joint matrix (`Spots × [Genes + Metabolites]`) and bivariate spatial correlations |
| 15. Diagnostic & spatial visualization | [Visualization](15_visualization.md) | Standardized QC figures (anchor coverage, 4D residuals, FDR knee plots, RGB domain maps) |

---

## 3. Track Selection & Downstream Matrix Contract

### When to Use Each Upstream Track
- **Use Track A (`01_preprocessing.md`)** for single-batch acquisitions with stable mass accuracy ($\Delta m/z < 5\text{ ppm}$) or when running legacy downstream commands directly without format conversion.
- **Use Track B (`02` $\rightarrow$ `04`)** when combining multi-batch sections, correcting spatial/space-charge mass drift, suppressing matrix background, or objectively determining the SNR cutoff via Target-Decoy FDR.
- **Track B QC Gate:** Promote the centroid matrix to downstream analysis only when post-calibration anchor residual $\text{P90} \le 5.0\text{ ppm}$ and empirical decoy $\text{FDR} \le 0.05$; otherwise inspect `04` diagnostic plots before proceeding.

### Storage Formats & Canonical Schema
- **Profile format:** Shared $m/z$ vector plus one `matrix/<acquisition_id>.npz` per acquisition (consumed natively by peak audit, segmentation, photo pairing, and differential commands).
- **Centroid format:** Sparse matrix + feature/pixel tables (progressive alignment) or `aligned_feature_matrix.h5ad` (adaptive alignment). Must pass through the matrix adapter (`16_commands.md`) before entering stages `05`, `06`, `09`, or `12`.
- **Standalone annotation:** `07_metabolite_annotation.md` accepts any `.tsv` or `.parquet` table containing an `mz` column.

### Provenance & Metadata Guardrails
1. **Immutable Spatial Keys:** Retain `acquisition_id` and native physical coordinates (`x`, `y` in $\mu\text{m}$) across every matrix, table, and spatial mask.
2. **Biological vs. Technical Separation:** Drive biological contrasts strictly from verified `specimen_id`, `condition`, and `batch` metadata; log run-specific anomalies, excluded acquisitions, and threshold overrides in [results/README.md](../results/README.md).
