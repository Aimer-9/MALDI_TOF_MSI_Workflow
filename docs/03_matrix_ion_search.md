# Matrix-Ion Search & Reference Qualification

[Workflow overview](00_overview.md) · [Catalog and evidence](../references/README.md) · [Code](../msi_workflow/preprocessing/matrix_search.py) · [CLI reference](16_commands.md)

## 1. Inputs & Catalog Expansion

- **Centroid cache (`--cache`):** Validated `CENTROID_CACHE` produced by [Centroid extraction](02_centroid_extraction.md) (containing `.centroids`, `.pixels.parquet`, and `.meta.json`). Raw Bruker exports (`--raw`) are optional and only inspected if the cache lacks polarity or coordinate metadata.
- **Matrix & polarity selection:** Specify `--matrix-type` (`DHB`, `CHCA`, `9-AA`, `NEDC`, `DAN`, `Norharmane`, or custom catalog TSV) and `--polarity` (`positive`, `negative`, or `both` when acquisition metadata is inconclusive).
- **Optional guide alignment (`--guide-run`):** Supply a progressive or pilot alignment run to evaluate residuals on a guide-corrected $m/z$ axis alongside the raw $m/z$ axis.

---

## 2. Matching Algorithm & Qualification Rules

1. **Catalog Expansion & Isolation Filtering**
   - Load matching catalog rows for the target matrix and polarity, automatically expanding formula-exact **$M+1$ isotopic envelope centroids** (for saturation fallback) and **$^{37}\text{Cl}$ companion peaks** ($+1.9970\text{ Da}$, for chlorinated matrices such as `NEDC`, `9-AA`, and `Norharmane`).
   - Filter cached centroids for physical isolation: default $\text{SNR} \ge 5.0$ and within-pixel nearest-neighbor distance `nn_dist_ppm > 25.0`.
2. **Dual-Window Pixel Matching (`±20 ppm` & `±100 ppm`)**
   - Match isolated centroids against theoretical $m/z$ values using both a **tight window (`±20 ppm`)** and a **wide diagnostic window (`±100 ppm`)**.
   - Retain at most **one centroid per pixel and window**, prioritizing the highest `snr`. Track a separate high-confidence count at $\text{SNR} \ge 20.0$ inside the tight window.
3. **Cross-Section Support & Signed Drift Audit**
   - Count section-level support requiring at least **3 pixels** AND **$\ge 0.2\%$ of acquired pixels** per section.
   - Use signed mass errors (`signed_ppm_error`) and wide-window (`±100 ppm`) hit distributions to diagnose systematic mass drift, calibration offsets, or adjacent interfering peaks.
4. **Origin Verification, Saturation Ceiling & Isobar Screening**
   - Compare tight-window detection rates and signed $m/z$ distributions between verified **off-tissue / matrix-only pixels** (`is_on_tissue == False`) and **on-tissue pixels** (`is_on_tissue == True`):
     - **Matrix origin check:** Flag ions absent in off-tissue regions (`off_tissue_det_rate < 0.05`) as potential endogenous coincidences rather than true matrix references.
     - **Detector saturation ceiling:** Record the 98th-percentile intensity (`sat_ceiling_intensity`) per ion so [Peak alignment](04_peak_alignment.md) can reject clipped $M+0$ apices and fall back to linear-range $M+1$ anchors.
     - **On-tissue isobaric interference:** If $\vert{}\text{median}(\text{ppm}_{\text{on}}) - \text{median}(\text{ppm}_{\text{off}})\vert{} > 5.0\text{ ppm}$, mark `on_tissue_interfered = True` (restricting that ion to off-tissue calibration only).

```mermaid
flowchart LR
    A["Centroid cache & matrix catalog"] --> B["Expand M+1 & 37Cl + isolate (SNR≥5, >25ppm)"]
    B --> C["Dual-window match (±20 & ±100 ppm)"]
    C --> D["Section support & signed drift audit"]
    D --> E["On/Off-tissue QC & saturation thresholds"]
    E --> F["Qualified anchor & strip lists"]
```

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow search-matrix-ions \
  --cache CENTROID_CACHE \
  --out MATRIX_AUDIT \
  --matrix-type DAN \
  --polarity negative \
  --guide-run PROGRESSIVE_RUN
```

*(When `--polarity both` is specified, results are written into separate `MATRIX_AUDIT/positive/` and `MATRIX_AUDIT/negative/` subdirectories alongside a top-level `polarity_comparison.tsv` summary.)*

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `ion_summary.tsv` | TSV | Cross-section ranking table: `ion_id`, `ion_name`, `isotope_order` (`M0`/`M1`/`Cl37`), `theoretical_mz`, `n_sections_supported`, `tight_snr5_rate`, `tight_snr20_rate`, `wide_snr5_rate`, `median_signed_ppm`, `iqr_ppm`, `off_tissue_det_rate`, `on_vs_off_ppm_diff`, `sat_ceiling_intensity`, `anchor_grade` |
| `section_matches.tsv` | TSV | Per-section reproducibility: `acquisition_id`, `ion_id`, `n_pixels_tight`, `pct_pixels_tight`, `n_pixels_wide`, `median_signed_ppm_raw`, `median_signed_ppm_guide`, `section_supported` (`bool`) |
| `tight_pixel_matches.tsv` | TSV | Pixel-level spatial audit table: `acquisition_id`, `pixel_idx`, `x`, `y`, `is_on_tissue`, `ion_id`, `obs_mz`, `signed_ppm`, `intensity`, `snr`, `is_saturated` |
| `approved_matrix_anchors.tsv` | TSV | Direct machine-readable input for [Peak alignment](04_peak_alignment.md): qualified $M+0$ and $M+1$ calibration references with `theoretical_mz`, `sat_ceiling_intensity`, and `allow_on_tissue` flags |
| `matrix_strip_list.tsv` | TSV | Comprehensive post-calibration stripping whitelist (all primary clusters, $M+1$, and $^{37}\text{Cl}$ companion ions) to be purged prior to feature binning |
| `search_settings.json` | JSON | Provenance record: cache fingerprint hash, catalog version, SNR/ppm thresholds, guide-run path, and summary counts |

> **Handoff & Benchmark Reference:** Feed `approved_matrix_anchors.tsv` and `matrix_strip_list.tsv` directly into [Peak alignment](04_peak_alignment.md). See [Results index](../results/README.md) for logged multi-section matrix benchmarks.