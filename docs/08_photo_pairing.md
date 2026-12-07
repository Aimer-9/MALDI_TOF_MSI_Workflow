# Pair MSI Pixels with the Same-Section Photograph

[Workflow overview](00_overview.md) · [Preprocessing](01_preprocessing.md) · [Spatial segmentation](09_spatial_segmentation.md) · [Section registration](10_section_registration.md) · [Code](../msi_workflow/spatial/photo.py) · [CLI reference](16_commands.md)

This stage is optional. Native MSI domain clustering uses peak intensities and raster coordinates independently of photo pairing.

## 1. Inputs & Coordinate Chain

- **Preprocessed Run (`RUN_DIR`):** Either a [Profile preprocessing](01_preprocessing.md) directory or an adapter-converted Track B ([Peak alignment](04_peak_alignment.md)) directory containing `manifest.tsv` and per-acquisition native `x–y` coordinate arrays.
- **Bruker Raw Export (`RAW_DIR`):**
  - `<acquisition>.mis` XML metadata containing vendor teaching points (`TeachingPoints`) and the acquisition polygon (`Area`).
  - The matched acquisition photograph (typically `1_0002.jpg` or the filename declared in `.mis`) and the fixed whole-slide brightfield image (typically `1_0000.jpg`).
  - *Provenance guardrail:* The image filename and dimensions referenced inside each `.mis` file must strictly match the paired optical images.
- **Optional Reviewed Registration (`--registration`):** A pre-verified `PHOTO_REGISTRATION.json` storing reviewed affine transformation matrices between acquisition photos and the fixed bright slide.

```mermaid
flowchart LR
    A["Native MSI x–y raster"] --> B["Vendor .mis teaching points & polygon"]
    B --> C["Acquisition photo coordinates"]
    C --> D["Affine photo-to-photo fit<br/>(or reviewed JSON)"]
    D --> E["Bright-slide pixel coordinates<br/>(native x–y preserved)"]
```

---

## 2. Pairing Steps & Quantitative QC Gates

1. **Vendor `.mis` Teaching-Point & Polygon Projection**
   - Parse `.mis` teaching points and acquisition polygon vertices to map each acquisition’s native physical raster `(x, y)` onto its corresponding acquisition photograph coordinates `(acq_photo_x, acq_photo_y)`.
   - Verify **vertical axis orientation** (`y_axis_inverted`) between stage coordinates and image pixel coordinates, and check that `>= 95%` of the acquisition polygon falls within valid image bounds (`polygon_in_bounds_rate >= 0.95`).
2. **Photo-to-Photo Affine Registration (`--registration` optional)**
   - If `--registration` is provided, load and validate the reviewed affine matrix matching the acquisition’s referenced photo pair.
   - If `--registration` is omitted, estimate the 2D affine transform directly between the acquisition photo and the fixed bright slide (`1_0000.jpg`), holding out spatial image patches to measure out-of-sample registration error (`heldout_patch_rmse_px` and equivalent physical error in $\mu\text{m}$).
3. **Coordinate Projection & Native-Key Guardrail**
   - Project all MSI pixels into full-resolution bright-slide coordinates (`bright_x`, `bright_y`) and downsampled overlay preview coordinates (`preview_x`, `preview_y`).
   - **Immutable spatial key:** Retain `acquisition_id` and native physical coordinates `(x, y)` as the primary key for all downstream spatial statistics and domain masks; bright-slide coordinates serve visualization, histological ROI overlay, and cross-section registration initialization ([Section registration](10_section_registration.md)).

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
# Estimate affine pairing with withheld-patch validation
python -m msi_workflow pair-photo \
  --run RUN_DIR \
  --raw RAW_DIR \
  --out PHOTO_PAIRING

# Or apply a pre-reviewed affine registration JSON
python -m msi_workflow pair-photo \
  --run RUN_DIR \
  --raw RAW_DIR \
  --registration PHOTO_REGISTRATION.json \
  --out PHOTO_PAIRING
```

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `msi_to_bright_pixels.tsv.gz` | Gzipped TSV | Per-pixel coordinate bridge (`n_total_pixels` rows):<br>• `acquisition_id` (`str`), `pixel_idx` (`int32`), `x` (`float32`), `y` (`float32`) — immutable native keys<br>• `acq_photo_x` (`float32`), `acq_photo_y` (`float32`) — intermediate acquisition photo coordinates<br>• `bright_x` (`float32`), `bright_y` (`float32`) — full-resolution bright-slide pixel coordinates<br>• `preview_x` (`float32`), `preview_y` (`float32`) — scaled overlay preview coordinates<br>• `in_bright_bounds` (`bool`) — flags pixels falling inside the bright-slide canvas |
| `photo_pairing_qc.tsv` | TSV | Per-acquisition geometric QC table: `acquisition_id`, `acq_photo_file`, `bright_slide_file`, `n_teaching_points`, `y_axis_inverted` (`bool`), `polygon_in_bounds_rate`, `affine_source` (`"estimated"` / `"reviewed_json"`), `heldout_patch_rmse_px`, `heldout_patch_rmse_um`, `qc_status` |
| `PHOTO_REGISTRATION.json` | JSON | Exported/validated 2×3 affine transformation matrices, image dimensions, SHA-256 image checksums, and withheld-patch residual summaries |
| `summary.json` | JSON | Run-level pairing summary, aggregate withheld-patch error quantiles, and pass/warn acquisition counts |

> **Downstream Handoff:** Use `msi_to_bright_pixels.tsv.gz` for H&E/brightfield domain overlays in [Spatial segmentation](09_spatial_segmentation.md) and as initial landmarks for non-rigid [Section registration](10_section_registration.md). Log optical QC anomalies in [Results index](../results/README.md).