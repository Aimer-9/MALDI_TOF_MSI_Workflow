# MSI workflow commands

Run from the `project_msi` directory in the MSI Python environment. The [workflow overview](00_overview.md) links to stage guides with inputs, output formats and QC checks.

```bash
python -m msi_workflow --help
python -m msi_workflow search-matrix-ions --help
```

Each command accepts the same input arguments as its former script. Python callers can import the implementation from the package locations below.

Use a new `run_YYYYMMDD_<dataset>_<route>` directory for each run and give each `--out` directory a lowercase stage name. The results index shows the naming pattern for baseline and sensitivity outputs. [Results index](../results/README.md)

## Preprocessing and peak alignment
The `adapt-matrix` command takes `--input` (adaptive H5AD or progressive run directory), `--profile-run` (native x–y and metadata source), and `--out` (new downstream run directory). Use `audit-peaks --cache` for raw-centroid QC on this output. The `normalize` command benchmarks saved pixel matrices.

| Command | Use | Package location |
|---|---|---|
| `preprocess` | Read Bruker spectra and build pixel × ion matrices | [preprocessing.pipeline](../msi_workflow/preprocessing/pipeline.py) |
| `extract-centroids` | Cache low-SNR centroids and nearest-neighbor distances | [preprocessing.centroids](../msi_workflow/preprocessing/centroids.py) |
| `search-matrix-ions` | Screen catalog ions by matrix and polarity | [preprocessing.matrix_search](../msi_workflow/preprocessing/matrix_search.py) |
| `progressive-align` | Calibrate with isolated anchors and sweep SNR thresholds | [preprocessing.progressive](../msi_workflow/preprocessing/progressive.py) |
| `adaptive-align` | Screen hybrid anchors and run adaptive KDE with shifted decoys | [preprocessing.adaptive.run_pipeline](../msi_workflow/preprocessing/adaptive/run_pipeline.py) |
| `compare-preprocessing` | Compare preprocessing trials | [preprocessing.compare_trials](../msi_workflow/preprocessing/compare_trials.py) |
| `audit-peaks` | Compare peak profiles and local maxima across acquisitions | [preprocessing.peak_alignment_atlas](../msi_workflow/preprocessing/peak_alignment_atlas.py) |
| `review-ion-strength` | Review detection and intensity distributions by acquisition | [preprocessing.peak_group_strength](../msi_workflow/preprocessing/peak_group_strength.py) |

The Bruker reader lives in [preprocessing.rapiflex](../msi_workflow/preprocessing/rapiflex.py). See the [peak alignment protocol](04_peak_alignment.md), the [alignment results and QC figures](15_peak_alignment_results.md), and the [matrix reference catalog](../references/README.md).

## Spatial analysis and metabolite statistics
Use `screen-pathways` to replay saved differential permutations across reference scenarios. `integrate-multiomics` creates a joint H5AD with independently validated spot coverage. It takes a landmark TSV or a landmark list in the spatial transcriptomics metadata.

| Command | Use | Package location |
|---|---|---|
| `pair-photo` | Optionally pair native MSI coordinates with the same-section photo | [spatial.photo](../msi_workflow/spatial/photo.py) |
| `segment` | Cluster peak intensities on the native raster and compare methods with --methods, --domains and --resolutions | [spatial.spatial_regions](../msi_workflow/spatial/spatial_regions.py) |
| `register-sections` | Compare metabolic warps between sections | [spatial.metabolic_registration](../msi_workflow/spatial/metabolic_registration.py) |
| `annotate` | Generate tentative exact-mass compound candidates | [annotation.mass_match](../msi_workflow/annotation/mass_match.py) |
| `differential-pathways` | Compare acquisition groups and screen mouse KEGG pathways | [statistics.differential](../msi_workflow/statistics/differential.py) |

Vendor optical coordinate helpers live in [spatial.region_optical](../msi_workflow/spatial/region_optical.py).

## Exploratory atlas tools

| Command | Use | Package location |
|---|---|---|
| `atlas-screen` | Screen Allen atlas coronal levels | [spatial.atlas.mouse_atlas_screen](../msi_workflow/spatial/atlas/mouse_atlas_screen.py) |
| `atlas-review-orientation` | Plot candidate coronal orientations | [spatial.atlas.coronal_orientation_review](../msi_workflow/spatial/atlas/coronal_orientation_review.py) |
| `atlas-nonrigid` | Compare affine and deformable atlas fits | [spatial.atlas.nonrigid_atlas](../msi_workflow/spatial/atlas/nonrigid_atlas.py) |
| `atlas-oblique` | Compare flat and tilted atlas sections | [spatial.atlas.oblique_atlas](../msi_workflow/spatial/atlas/oblique_atlas.py) |
| `atlas-paxinos-coronal` | Rank Paxinos coronal plates and orientations | [spatial.atlas.paxinos_coronal](../msi_workflow/spatial/atlas/paxinos_coronal.py) |
| `atlas-paxinos-samples` | Register Paxinos plates per acquisition | [spatial.atlas.paxinos_sample_registration](../msi_workflow/spatial/atlas/paxinos_sample_registration.py) |
| `atlas-to-msi` | Register atlas sections to clustered MSI regions | [spatial.atlas.atlas_to_msi_registration](../msi_workflow/spatial/atlas/atlas_to_msi_registration.py) |
| `atlas-overlay` | Render saved atlas fits on the whole-slide photograph | [spatial.atlas.whole_slide_overlay](../msi_workflow/spatial/atlas/whole_slide_overlay.py) |
