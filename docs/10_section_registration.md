# Between-Section Metabolic Registration

[Workflow overview](00_overview.md) · [Peak quality control](05_peak_quality_control.md) · [Photo pairing](08_photo_pairing.md) · [Spatial segmentation](09_spatial_segmentation.md) · [Atlas registration](11_atlas_registration.md) · [Code](../msi_workflow/spatial/metabolic_registration.py) · [CLI reference](16_commands.md)

## 1. Inputs & Feature Partitioning Guardrails

- **Preprocessed & Normalized Run (`RUN_DIR`):** Either a [Profile preprocessing](01_preprocessing.md) directory or an adapter-converted Track B ([Peak alignment](04_peak_alignment.md)) directory containing `manifest.tsv`, `features.tsv`, and `matrix/<acquisition_id>.npz`.
- **Quality Control, Scaling & Anti-Circularity Inputs:**
  - `PEAK_AUDIT/peak_index.tsv` & `TRIAL_QC/contrast_review.tsv` (from [Peak quality control](05_peak_quality_control.md)): Excludes failed peaks (`qc_flag != "pass"`) and preliminary condition-differential shortlist ions (`in_shortlist == True`) from driving registration fits.
  - `NORM_QC/summary.json` (from [Normalization](06_normalization.md)): Supplies `selected_method` so multi-domain feature panels are scaled consistently across sections.
- **Optical Pairing & Metadata (`--photo-pairing` / `--raw`):** Verified `PHOTO_REGISTRATION.json` (and optional `msi_to_bright_pixels.tsv.gz` from [Photo pairing](08_photo_pairing.md)) plus optional Bruker `RAW` metadata to initialize common section orientation and scale.

---

## 2. Multi-Stage Registration & Quantitative QC Gates

```mermaid
flowchart LR
    A["Native tissue & 3/5-domain maps<br/>+ feature partition"] --> B["1. Outline & domain<br/>affine initialization"]
    B --> C["2. Regularized cubic<br/>B-spline candidates"]
    C --> D["3. Hard geometry gate<br/>(overlap, displacement, Jacobian)"]
    D --> E["4. Tuning & held-out<br/>independent ion validation"]
    E --> F["Warp fields (.npz) &<br/>native-slide overlays"]
```

1. **Common Section Frame & Stratified Feature Partitioning**
   - Establish a common reference frame across sections using brightfield-paired outlines (`PHOTO_REGISTRATION.json`) and fit independent **3-domain and 5-domain** metabolic descriptions from QC-passed, non-shortlist ions.
   - Partition qualified ions into three disjoint sets (`feature_partition.tsv`):
     - `fitting`: Core ions driving domain descriptions and warp optimization.
     - `tuning`: Reserved ions used to select B-spline regularization smoothness (`bending_energy` weight).
     - `validation`: Strictly held-out independent ions never seen during fitting or hyperparameter selection.
2. **Coarse-to-Fine Affine & Cubic B-Spline Candidate Fits**
   - Fit a global tissue-outline affine transform followed by a multi-domain affine refinement.
   - Generate candidate regularized **cubic B-spline** warp fields across a grid of control-point spacings and smoothness penalties.
3. **Hard Geometric Regularity Gate (Prior to Tuning)**
   - Audit every candidate warp field for physical plausibility **before** evaluating tuning ions:
     - **Topology preservation (no mesh folding):** Minimum Jacobian determinant `min_jacobian_det > 0.20` and `max_jacobian_det < 5.0` across all on-tissue pixels.
     - **Mask overlap:** Common supported tissue Dice similarity `tissue_dice >= 0.85`.
     - **Displacement bound:** 95th-percentile non-rigid residual displacement `disp_p95_um` within physical cryosection deformation limits.
   - Reject any candidate violating geometric gates regardless of intensity similarity.
4. **Independent Ion Validation & Native-Coordinate Guardrail**
   - Score geometrically valid candidates on `tuning` ions, then verify final generalization on `validation` ions across the **common supported tissue pixels** (`val_spatial_corr` and `val_nmi` improvement over affine-only alignment). If no non-rigid candidate improves held-out validation metrics, fall back to the affine transform (`selected_model = "affine"`).
   - **Native-coordinate guardrail:** Use warp fields strictly for cross-section spatial mapping, domain alignment, and anatomical overlay visualization. **Keep all quantitative group contrasts in [Differential analysis](12_differential_analysis.md) within each acquisition’s native `x–y` coordinates** to avoid interpolation artifacts on pixel intensity distributions.

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow register-sections \
  --run RUN_DIR \
  --audit PEAK_AUDIT/peak_index.tsv \
  --shortlist TRIAL_QC/contrast_review.tsv \
  --norm-summary NORM_QC/summary.json \
  --registration PHOTO_PAIRING/PHOTO_REGISTRATION.json \
  --raw RAW_DIR \
  --out SECTION_WARPS
```

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `warp_fields/<acquisition_id>.npz` | NumPy Archive | Dense displacement field and spatial grid metadata:<br>• `dx`, `dy`: `float32 (grid_h, grid_w)` — physical displacement vectors ($\mu\text{m}$) mapping native coordinates to the common section frame<br>• `inv_dx`, `inv_dy`: `float32 (grid_h, grid_w)` — inverse warp vectors for back-projecting common ROIs to native pixels<br>• `jacobian_det`: `float32 (grid_h, grid_w)` — local area scaling factor (`> 0` everywhere)<br>• `origin_x`, `origin_y`: `float64` — physical coordinate origin ($\mu\text{m}$)<br>• `grid_spacing_um`: `float64` — warp grid step size ($\mu\text{m}$)<br>• `native_x`, `native_y`, `warped_x`, `warped_y`: `float32 (n_pixels,)` — per-pixel native and warped coordinates |
| `feature_partition.tsv` | TSV | Disjoint feature role assignment: `feature_id`, `mz_center`, `partition` (`"fitting"` / `"tuning"` / `"validation"` / `"excluded"`), `exclusion_reason` |
| `candidate_metrics.tsv` | TSV | Registration trial & geometry audit table: `candidate_id`, `model_type` (`"outline_affine"` / `"domain_affine"` / `"bspline"`), `domain_k` (`3`/`5`), `grid_spacing_um`, `regularization_weight`, `tissue_dice`, `disp_p95_um`, `min_jacobian_det`, `max_jacobian_det`, `geometry_pass` (`bool`), `tuning_score`, `selected` (`bool`) |
| `independent_ion_metrics.tsv` | TSV | Held-out generalization audit on `validation` ions: `feature_id`, `mz_center`, `common_support_pixels`, `raw_spatial_r`, `affine_spatial_r`, `warped_spatial_r`, `delta_r_vs_affine` |
| `overlays/independent_ion_validation.png` | PNG | Multi-panel diagnostic comparing tissue overlap, Jacobian determinant maps, and held-out validation ion spatial concordance before vs. after warping |

> **Downstream Handoff:** Warp fields (`warp_fields/<acquisition_id>.npz`) feed directly into [Atlas registration](11_atlas_registration.md) and cross-section spatial visualizations, while biological contrasts in [Differential analysis](12_differential_analysis.md) remain anchored to native `x–y` rasters. Archive registration benchmarks in [Results index](../results/README.md).