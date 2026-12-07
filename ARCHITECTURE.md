# MSI workflow architecture

This code follows sections II–IV of [msi_agents.md](../msi_agents.md). Each stage accepts explicit inputs and writes to a new output path. The native acquisition x–y grid is the common coordinate key. Use the acquisition and specimen design to choose the unit of statistical replication.

| Project area | Location |
|---|---|
| Bruker reading, alignment, and peak QC | [msi_workflow/preprocessing/](msi_workflow/preprocessing/) |
| Optical pairing, spatial domains, and between-section registration | [msi_workflow/spatial/](msi_workflow/spatial/) |
| Exploratory brain-atlas tools | [msi_workflow/spatial/atlas/](msi_workflow/spatial/atlas/) |
| Annotation and differential analysis | [annotation/](msi_workflow/annotation/) and [statistics/](msi_workflow/statistics/) |
| Stage guides, matrix-ion reference, and existing runs | [Workflow overview](docs/00_overview.md) · [references/](references/) · [results/](results/README.md) |

```mermaid
flowchart LR
    A["Vendor spectra and metadata"] --> B["Preprocess and audit peaks"]
    B --> C["Pixel × ion matrix"]
    C --> D["Mass candidate annotation"]
    C --> E["MSI domain segmentation"]
    C -.-> F["Optional same-section photo pairing"]
    C --> G["Acquisition or specimen contrasts"]
    E --> G
    D --> H["Pathway screen"]
    G --> H
```

## II. Raw spectra and preprocessing

| Workflow section | Code and functions | Data passed to the next stage |
|---|---|---|
| II.1 Input and mass calibration | `preprocessing.rapiflex.Acquisition` reads native DAT blocks and checks coordinates. `preprocessing.calibration.match_landmarks` and `align_mass_axes` quantify and validate relative corrections. | Manifest and acquisition profiles, `mass_qc.tsv` and optional `mass_alignment.tsv` |
| II.2 Denoising and baseline | `preprocessing.spectra.robust_noise` estimates profile noise. `quantify` integrates local baseline-subtracted windows and records pixel detection independently. | Peak areas and Boolean detection flags |
| II.3 Peak picking and alignment | `preprocessing.spectra.make_features` picks shared peaks from the training profiles. `preprocessing.pipeline.prepare_windows`, `quantify_acquisitions`, and `choose_settings` apply the mass and detection checks. `audit-peaks` exposes the detailed spectral review. | `features.tsv`, per-acquisition `matrix/*.npz`, and the peak audit |
| II.4 Pixel normalization | `preprocessing.normalization.normalize` supports raw, TIC and spectral median. `quality` evaluates interleaved spatial tiles and compares ion maps with raw values. | `normalization_qc.tsv`, `roi_summary.tsv`, and selected settings in `summary.json` |

`preprocessing.pipeline.main` sequences configuration, profile scans, window preparation, quantification, selection, and output publication. The current reader uses the Bruker export mass axis. Relative landmark agreement measures consistency across acquisitions. An absolute lock-mass backend needs known calibrants and a separate residual audit.

An imzML reader can reuse the spectrum-block interface. A reader must provide the acquisition ID, coordinates, scan order, pitch, image metadata, mass axis, and blocks of spectra. Processed imzML with a separate m/z axis per pixel needs common-window integration or resampling before it can use the current shared-axis quantification. Global smoothing, TopHat or SNIP baseline correction, RMS normalization and internal-standard normalization are additional backends described by the standard.

### Anchor-guided progressive alignment

The `extract-centroids` command implements `centroid_block` in [centroids.py](msi_workflow/preprocessing/centroids.py). It streams the profile DATs, estimates a local baseline by morphological opening and noise by the median absolute deviation of adjacent differences, and records all centroids with SNR ≥ 2. A three-point quadratic interpolation refines m/z. The binary cache records pixel index, m/z, baseline-subtracted height, SNR, and the nearest within-pixel centroid distance in ppm. Isolation uses the full low-SNR candidate set.

The `progressive-align` command calls [anchors.py](msi_workflow/preprocessing/anchors.py) to assemble SNR ≥ 20, isolated >25 ppm anchors detected in at least 80% of sections. It fits a robust quadratic section correction and optionally adds a smoothed spatial tile correction. The reference and correction are estimated on discovery pixels. The audit withholds both pixels and anchor IDs and selects the simplest correction with materially lower held-out p90 and a bounded mass axis.

[progressive.py](msi_workflow/preprocessing/progressive.py) sweeps SNR 20, 15, 12, 10, 8, 6, 5, 4, 3, 2.5, and 2. A bin keeps the center selected at its first proposal and admits at most one centroid per pixel. The default assignment window is ±25 ppm, and a valid bin has at least 40 distinct pixels and detection in two sections. A section detects a bin when it has at least three detected pixels or 0.2% of its sampled pixels, whichever is greater.

The sweep records the fraction of valid bins shared by at least 80% of sections, mean per-bin co-detection among measured 8-neighbors, median and p90 absolute residuals for newly admitted bins, and bin gains and losses. The selection uses the lowest threshold before either sharing or co-detection drops more than eight percentage points from its prior best. It requires p90 below 10 ppm for both newly admitted and retained bins. The diagnostic percentiles use conservative 0.05 ppm bins at the default target. The exported matrix is checked against the exact event-level percentile. When the all-supported sweep has no passing threshold, a separate track screens whole bins by their within-bin p90 and repeats the same knee selection. Both tracks are reported.

The output matrix is a SciPy sparse CSR `aligned_matrix.npz` of baseline-subtracted peak heights. Row and column labels are in `pixels.tsv` and `features.tsv`. The preprocessing feature-window NPZ format remains available through the original `preprocess` command. The residuals in this workflow measure alignment to data-derived centers. Absolute mass accuracy requires external calibrants.

```bash
python -m msi_workflow extract-centroids RAW_FOLDER CENTROID_CACHE
python -m msi_workflow progressive-align RAW_FOLDER CENTROID_CACHE NEW_RUN_FOLDER
```

For large jobs, the phases are `calibrate`, `histogram`, `bins`, `match`, and `finish`, selected with `--stage` in that order. `histogram` and `match` accept `--samples` for parallel work on disjoint sets. Each later phase verifies the run configuration against the calibration phase.

## III. Metabolite annotation

| Workflow section | Code and functions | Data passed to the next stage |
|---|---|---|
| III.1 Exact mass and adducts | `annotation.mass_match.load_reference` loads a neutral mass library. `annotate` applies an explicit polarity, adduct set and tolerance. | Candidate compound ID, adduct, neutral exact mass, mass error and pathway links |
| III.2 Isotope and spatial evidence | `statistics.differential.probable_isotopes` groups likely related peaks for pathway scoring. FDR-scored spatial annotation requires a METASPACE result adapter. | Candidate annotations with evidence provenance |
| III.3 Structural confirmation | CCS and LC-MS/MS or on-tissue MS/MS evidence can be joined by acquisition and m/z in a future evidence adapter. | Compound evidence for interpretation and confirmed-ID pathway analysis |

The current reference adapter consumes `compounds.tsv.gz` with columns `kegg_id`, `exact_mass`, `name`, and `pathway_ids`, plus `pathways.tsv` with `map_number`, `mouse_pathway`, and `category`. An annotation based on mass and an adduct hypothesis is a tentative candidate. The current pipeline reports its provenance and tolerance, and permits different mass windows for sensitivity analysis. METASPACE scores, CCS and structural confirmation remain separate evidence sources.

## IV. Spatial and statistical analysis

| Workflow section | Code and functions | Data passed to the next stage |
|---|---|---|
| IV.1 Optional image coordinates | `spatial.photo.read_photo` prepares the photo map. `write_photo_coordinates` pairs the MSI raster with the fixed same-section photograph. `spatial.region_optical.raster_to_image` uses the vendor teaching points. | `msi_to_bright_pixels.tsv.gz`, photo QC and optional x–y ROI TSVs |
| IV.2 Spatial domains | `spatial.domains.load_slices`, `embed`, `spatial_neighbours`, and `fit_models` fit a joint intensity embedding and evaluate held-out acquisitions. `spatial.clustering` fits centroid, mixture, SSC and Leiden models. `spatial.advanced_clustering` runs Potts HMRF, UMAP–HDBSCAN and optional graph autoencoding. `spatial.sweep` aligns training labels, organizes trial and consensus outputs, and delegates plotting. `spatial.spatial_regions` writes assignments and comparisons. | `roi_masks/*.tsv`, coverage tables, and plots |
| IV.3 Differential and pathway screening | `statistics.contrasts` provides specimen-aware contrasts with design metadata. `statistics.differential` assembles acquisition summaries and exploratory permutations. `statistics.pathways.pathway_test` scores compound candidates with ambiguity-weighted pathway membership. | Feature effects, sensitivity summaries, pathway scores and adjusted probabilities |
| IV.4 Spatial multi-omics | A future adapter can join validated coordinates, resample to transcriptomics spots, and write an AnnData or SpatialData object. | Spot coordinates, feature identifiers, and aggregation provenance |

Optional same-section photo pairing uses the teaching-point and photo-to-photo affine transforms. Between-section MSI warps are a separate optional command. Adjacent histology registration, Cardinal SSC, additional embedding methods, supervised multivariate validation, pathway topology scoring and transcriptomic co-localization are separate extensions. The current IFNa–MX refinement and pathway workflow uses native MSI intensities and optional composition weights from MSI domains.

## Run a stage

Run from the current `project_msi` checkout using the shared Python environment. See the [command guide](docs/16_commands.md) for the full stage list.

```bash
python -m msi_workflow --help
python -m msi_workflow preprocess --help
python -m msi_workflow annotate --help
python -m msi_workflow pair-photo --help
python -m msi_workflow differential-pathways --help
```

```bash
job=/data/huotong/agent_jobs/project_msi_maldi
raw=/data/huotong/project_msi/rawdata/neimengguYKDX-zhangguizhi/msi
py=/home/huotong/miniconda3/bin/python
reference="$job/differential_pathway_inputs_20261204/huotong-msi-kegg-reference"

"$py" -m msi_workflow pair-photo "$job/alignment_20261204" "$raw" \
    "$job/msi_photo_pairing" --registration "$job/bright_slide_overlay_20261204/summary.json"

"$py" -m msi_workflow differential-pathways "$job/alignment_20261204" \
    "$job/peak_atlas_20261204" "$job/spatial_regions_20261204/roi_masks" "$raw" \
    "$reference" "$job/msi_native_differential"
```

For the full pipeline, start with `preprocess`, compare candidate processing settings with `compare-preprocessing`, and generate the mass-window audit with `audit-peaks`. `review-ion-strength` separates between-group signal from within-group detection and abundance variability. `segment` uses the peak audit and the exploratory contrast review to exclude flagged or prioritized peaks from clustering. `annotate` can operate on any selected m/z TSV independently of the differential pipeline. In the command above, `peak_atlas_20261204` is the mass-window audit folder.
