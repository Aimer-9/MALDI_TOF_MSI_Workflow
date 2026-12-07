# Spatial Multi-Omics Integration

[Workflow overview](00_overview.md) · [Photo pairing](08_photo_pairing.md) · [Spatial segmentation](09_spatial_segmentation.md) · [Section registration](10_section_registration.md) · [Metabolite annotation](07_metabolite_annotation.md) · [CLI reference](16_commands.md) · [Project MSI standard](../../msi_agents.md)

> **Implementation Status:** `[Single-section integration implemented]`  
> Upstream MSI matrices, native spatial coordinates, brightfield photo pairing ([Photo pairing](08_photo_pairing.md)), native metabolic domain masks ([Spatial segmentation](09_spatial_segmentation.md)), and section warp fields ([Section registration](10_section_registration.md)) are operational. The command supports independently validated affine transforms and spot-level aggregation. It reports spatial association on complete regular grids. Serial-section warp composition, cohort mixed models, and SpatialData export remain planned.

---

## 1. Inputs & Coordinate Provenance Contract

1. **Normalized MSI Quantitative Matrix & QC Flags:**
   - Normalized pixel-by-ion intensities and binary detection masks (`detected`) from Track A ([Preprocessing](01_preprocessing.md) + [Normalization](06_normalization.md)) or adapter-converted Track B ([Peak alignment](04_peak_alignment.md)).
   - Feature QC flags (`peak_index.tsv` from [Peak quality control](05_peak_quality_control.md)), MS1 annotation provenance (`CANDIDATES.tsv` from [Metabolite annotation](07_metabolite_annotation.md)), and native metabolic domain masks (`roi_masks/<acquisition_id>.tsv` from [Spatial segmentation](09_spatial_segmentation.md)).
2. **Spatial Transcriptomics (ST) / Proteomics Spot Table:**
   - Spot/bin expression matrix (`AnnData` `.h5ad` or `SpatialData` `.zarr`) with physical or image-space spot center coordinates (`spot_x`, `spot_y`), explicit coordinate units (`um` or `px`), image scale factor (`um_per_px`), and capture footprint geometry (`spot_shape`: `"circle"` or `"square"`, `spot_diameter_um` / `bin_size_um`).
3. **Cross-Modality Registration Inputs:**
   - **Same-section workflow:** Shared brightfield/H&E image bridge (`msi_to_bright_pixels.tsv.gz` and `PHOTO_REGISTRATION.json` from [Photo pairing](08_photo_pairing.md)) paired with the ST fiducial/image transform (`scalefactors_json.json` / affine transform).
   - **Adjacent serial-section workflow:** Regularized warp fields (`warp_fields/<acquisition_id>.npz` from [Section registration](10_section_registration.md)) plus paired histological landmarks.

---

## 2. Planned Integration Pipeline & Validation Gates

```mermaid
flowchart LR
    MSI["MSI Matrix + Native x–y +<br/>Domain masks & Annotations"] --> T["1. Validate cross-modality<br/>transform on held-out landmarks"]
    ST["ST Spot Matrix +<br/>Footprint geometry & scale"] --> T
    T --> I["2. Intersect MSI pixel support<br/>with ST spot footprints"]
    I --> A["3. Coverage-aware aggregation<br/>(preserve missing coverage as NaN)"]
    A --> J["4. Joint AnnData / SpatialData<br/>object (.h5ad / .zarr)"]
    J --> C["5. Spatially-aware gene–metabolite<br/>association & ROI stratification"]
```

1. **Cross-Modality Transform & Independent Landmark Gate**
   - Reconcile coordinate units (`um` vs. `px`), axis orientations (`y_axis_inverted`), and image scale factors before transforming MSI pixel centers into the ST coordinate frame.
   - Validate registration accuracy using **independent held-out histological or fiducial landmarks** (`landmark_rmse_um`), requiring `landmark_rmse_um` to remain strictly smaller than the ST spot pitch (`spot_pitch_um`).
2. **Footprint Intersection & Coverage-Aware Aggregation**
   - Intersect transformed MSI pixel positions (or pixel raster polygons) against each ST spot footprint (`circle` radius $r = d/2$ or `square` side $s$).
   - Record per-spot `msi_n_pixels`, `msi_footprint_coverage` (fraction of spot area covered by valid on-tissue MSI pixels), and the aggregation rule (`mean`, `median`, or `coverage_weighted_mean` for intensities; `any` or `fraction` for binary `detected` flags).
   - **Missing-coverage guardrail:** Spots below `--min-msi-coverage` (default `0.50` or `< 2` contributing pixels) must record `NaN` for MSI features and `msi_coverage_ok = False`—**never impute unmeasured edge gaps as zero abundance**.
3. **Joint Container Construction (`AnnData` / `SpatialData`)**
   - Assemble a unified joint object (`joint_multiomics.h5ad` or `joint_multiomics.zarr`) retaining modality prefixes (`rna:` vs. `msi:`), MS1 candidate annotations, QC flags, native MSI domain labels (`native_msi_roi`), and per-spot coverage diagnostics.
4. **Spatially Appropriate Gene–Metabolite Inference**
   - Evaluate gene–metabolite associations using **spatially constrained null models** (e.g., variogram-preserving spatial permutations / torus shifts within single sections, and linear mixed models with `specimen_id` random effects and native `roi` covariates across cohorts)—never naive pixel/spot-level Pearson tests that ignore spatial autocorrelation.
   - Document biological specimen replication (`n_specimens`), regional coverage, and local registration uncertainty alongside every reported pair.

---

## 3. Target CLI Blueprint & Output Data Contract

### Proposed CLI Signature *(Target Specification)*

```bash
# Register one acquisition using independent landmarks
python -m msi_workflow integrate-multiomics \
  --msi-run RUN_DIR \
  --msi-audit PEAK_AUDIT/peak_index.tsv \
  --msi-annotations CANDIDATES.tsv \
  --msi-domains DOMAIN_RUN/roi_masks \
  --photo-pairing PHOTO_PAIRING \
  --st-h5ad VISIUM_SAMPLE.h5ad \
  --acquisition ACQUISITION_ID \
  --coordinate-units um \
  --landmarks HELDOUT_LANDMARKS.tsv \
  --spot-shape circle \
  --spot-diameter-um 55.0 \
  --min-msi-coverage 0.50 \
  --out MULTIOMICS_OUT
```

The landmark TSV contains `msi_x`, `msi_y`, `spot_x_um`, `spot_y_um` and `split` (`train` or `holdout`). Use bright-slide pixels for the MSI landmarks when supplying `--photo-pairing`; otherwise use native physical coordinates.
### Target Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `joint_multiomics.h5ad` *(or `.zarr`)* | AnnData / SpatialData | Spot-indexed multimodal container (`n_spots × [n_genes + n_msi_features]`):<br>• `obs`: `spot_id`, `acquisition_id`, `specimen_id`, `condition`, `native_msi_roi`, `msi_n_pixels`, `msi_footprint_coverage`, `msi_coverage_ok` (`bool`)<br>• `obsm["spatial"]`: `float32 (n_spots, 2)` — canonical physical coordinates ($\mu\text{m}$)<br>• `var`: `modality` (`"transcriptomics"` / `"metabolomics"`), `feature_id`, `mz`, `qc_flag`, `kegg_ids`, `ambiguity_weight`<br>• `layers["msi_detected_frac"]`: per-spot fraction of contributing MSI pixels passing flank-noise detection<br>• `uns["spatial_multiomics"]`: unit/scale metadata, transform matrix, landmark RMSE, and aggregation parameters |
| `spot_msi_coverage.tsv.gz` | Gzipped TSV | Per-spot spatial intersection audit: `spot_id`, `spot_x_um`, `spot_y_um`, `msi_n_pixels`, `msi_footprint_coverage`, `dominant_native_roi`, `roi_purity`, `msi_coverage_ok` |
| `registration_qc.json` | JSON | Coordinate units, `um_per_px` scale factors, registration mode (`"same_section"` / `"serial_section"`), held-out landmark RMSE ($\mu\text{m}$), and spot coverage summary |
| `gene_metabolite_associations.tsv` | TSV | Spatially validated correlation table: `gene_symbol`, `msi_feature_id`, `mz`, `candidate_metabolites`, `scope` (`"whole_tissue"` / `roi`), `effect_r`, `spatial_null_pvalue`, `bh_fdr`, `n_valid_spots`, `n_specimens` |