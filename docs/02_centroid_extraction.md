# Pixel Centroid Extraction

[Workflow overview](00_overview.md) · [Code](../msi_workflow/preprocessing/centroids.py) · [CLI reference](16_commands.md)

## 1. Inputs

- **Validated raw Bruker profile export:** `<acquisition>.dat` alongside matching `_info.txt` and `_poslog.txt` files (reconciled via the same reader contract as [Preprocessing](01_preprocessing.md)).
- **Optional manifest & spatial ROI metadata:**
  - `manifest.tsv` from [Preprocessing](01_preprocessing.md) to inherit verified `acquisition_id`, `specimen_id`, and `polarity`.
  - Native coordinate ROI table (`--roi`) with `acquisition_id`, `x`, `y`, `roi`, and `is_on_tissue` (`bool`) so downstream matrix screening and decoy-FDR alignment can separate on-tissue signal from off-tissue matrix background.

---

## 2. Algorithm & Quantitative QC Gates

Stream raw profile spectra in contiguous pixel blocks to bound RAM usage during single-pass extraction:

1. **Local Baseline & Noise Estimation**
   - Estimate the slowly varying chemical baseline via **morphological opening** using a structuring element width specified by `--baseline-da` (default `0.65 Da`).
   - Estimate local electronic/chemical noise $\sigma_{\text{noise}}$ from the **median absolute deviation (MAD)** of adjacent channel intensity differences.
2. **Low-Baseline Apex Detection & Sub-Bin $m/z$ Refinement**
   - Subtract the local baseline and detect all local maxima satisfying $\text{SNR} \ge 2.0$ (retaining low-intensity peaks once so downstream stages never re-read raw `.dat` profiles).
   - Refine each apex $m/z$ via **3-point quadratic (parabolic) interpolation** across the apex bin and its two immediate neighbors; record baseline-subtracted apex height (`intensity`).
3. **Within-Pixel Isolation & Pixel-Level Summary**
   - Sort all $\text{SNR} \ge 2.0$ centroids within each pixel by $m/z$ and compute the distance to the nearest neighboring peak in the **same pixel** (`nn_dist_ppm`).
   - Compute per-pixel raw profile TIC (`raw_tic`), $\log_{10}(\text{TIC})$ (required for 4D space-charge drift calibration in [Peak alignment](04_peak_alignment.md)), and a detector-saturation flag (`is_clipped`) if adjacent bins plateau at the ADC ceiling.
4. **QC Gates & Cache Fingerprinting**
   - Flag acquisitions in `extraction_qc.tsv` if `> 5%` of on-tissue pixels yield zero centroids at $\text{SNR} \ge 2.0$ or if median on-tissue peak count falls below expected baseline thresholds.
   - Store a deterministic fingerprint in `<acquisition_id>.meta.json` hashing **source file path, byte size, modification timestamp (`mtime`), pixel count, and extraction CLI parameters (`param_hash`)**. Loader utilities must verify all fingerprint fields and abort with a clear error if parameters or source files drift.

```mermaid
flowchart LR
    A["Profile pixel block"] --> B["Morphological baseline & MAD noise"]
    B --> C["SNR ≥ 2 apex & quadratic m/z"]
    C --> D["Within-pixel isolation (ppm) & pixel TIC"]
    D --> E["Memmap .centroids cache & fingerprint JSON"]
```

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow extract-centroids \
  --raw RAW_DIR \
  --out CENTROID_CACHE \
  --manifest PROFILE_RUN/manifest.tsv \
  --roi metadata/rois.tsv \
  --baseline-da 0.65 \
  --min-snr 2.0
```

### Output Artifacts & Canonical Schema

Reuse the exact same `CENTROID_CACHE` for both [Matrix-ion search](03_matrix_ion_search.md) and [Peak alignment](04_peak_alignment.md). Any change to `--baseline-da` or `--min-snr` must write to a separate cache directory.

| Artifact | Format | Schema / Binary Layout Contract |
| :--- | :--- | :--- |
| `<acquisition_id>.centroids` | Flat Binary (`memmap`) | Contiguous little-endian structured records sorted by `(pixel_idx, mz)` for zero-copy `np.memmap` slicing:<br>• `pixel_idx`: `int32` — 0-based pixel index<br>• `mz`: `float64` — quadratically refined centroid $m/z$<br>• `intensity`: `float32` — baseline-subtracted apex height<br>• `snr`: `float32` — local signal-to-noise ratio<br>• `nn_dist_ppm`: `float32` — within-pixel nearest-neighbor distance (ppm) |
| `<acquisition_id>.pixels.parquet` | Apache Parquet | Per-pixel lookup table (`n_pixels` rows) bridging events to spatial coordinates:<br>• `pixel_idx` (`int32`), `x` (`float32`), `y` (`float32`), `roi` (`str`), `is_on_tissue` (`bool`)<br>• `raw_tic` (`float32`), `log10_tic` (`float32`), `n_peaks` (`int32`), `event_start` (`int64`), `event_end` (`int64`) |
| `<acquisition_id>.meta.json` | JSON | Input source path, file byte size, `mtime`, `n_pixels`, `n_events`, polarity, `param_hash`, and schema version |
| `extraction_qc.tsv` | TSV | Cross-acquisition summary: `acquisition_id`, `n_pixels`, `n_events`, `median_peaks_on_tissue`, `median_peaks_off_tissue`, `zero_peak_pixel_pct`, `qc_status` |