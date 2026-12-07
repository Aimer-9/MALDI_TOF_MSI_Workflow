# Native Metabolic Domain Segmentation & Multi-Paradigm Benchmarking

[Workflow overview](00_overview.md) · [Peak quality control](05_peak_quality_control.md) · [Normalization](06_normalization.md) · [Photo pairing](08_photo_pairing.md) · [Differential analysis](12_differential_analysis.md) · [Code](../msi_workflow/spatial/spatial_regions.py) · [CLI reference](16_commands.md)

## 1. Inputs & Anti-Circularity Guardrails

Spatial segmentation operates directly on each acquisition’s **native physical `x–y` raster** and benchmarks **all eleven method IDs spanning the four major MSI spatial clustering paradigms** across swept domain counts (`--domains`) and graph/density resolutions (`--resolutions`). Brightfield photograph pairing is **strictly optional**—when omitted, the entire multi-paradigm sweep and comparative spatial visualization suite run natively in MSI coordinates.

- **Preprocessed & Normalized Run (`RUN_DIR`):** Either a [Profile preprocessing](01_preprocessing.md) directory or an adapter-converted Track B ([Peak alignment](04_peak_alignment.md)) directory containing `manifest.tsv`, `features.tsv`, and `matrix/<acquisition_id>.npz`.
- **Peak Quality & Anti-Circularity Exclusions:**
  - `PEAK_AUDIT/peak_index.tsv` (from [Peak quality control](05_peak_quality_control.md)): Excludes features with `qc_flag != "pass"`.
  - `TRIAL_QC/contrast_review.tsv` (from [Peak quality control](05_peak_quality_control.md)): **Anti-circularity guardrail**—excludes ions prioritized in the preliminary contrast shortlist (`in_shortlist == True`) from driving clustering so domain boundaries are not circularly fitted on condition-differential markers.
- **Scaling Configuration (`--norm-summary`):** Reads `selected_method` from [Normalization](06_normalization.md) (`NORM_QC/summary.json`, overridable via `--norm-method`). Raw unscaled intensities in `.npz` remain untouched for downstream regional quantification.
- **Optional Optical Overlay Inputs (`--photo-pairing` / `--raw`):** Optional `PHOTO_PAIRING/msi_to_bright_pixels.tsv.gz` from [Photo pairing](08_photo_pairing.md) (or raw Bruker metadata) to project domain boundaries onto brightfield photographs alongside native raster plots.

---

## 2. Four Clustering Paradigms & Eleven Benchmarking Engines

```mermaid
flowchart TD
    A["Matrix (.npz) + QC & Shortlist exclusions"] --> B["1. Apply selected scaling<br/>(keep raw values intact)"]
    B --> C["2. Train-only fit across 4 Paradigms (11 Methods)<br/>• Classical: K-means / Bisecting K-means, GMM<br/>• Spatial Stat: SA-Kmeans, SSC, HMRF<br/>• Graph/Manifold: Spatial Leiden, UMAP+HDBSCAN, SNN spectral, SNN–Leiden<br/>• Deep Spatial Graph: STAGATE / GraphST / SpaGCN"]
    C --> D["3. Sweep K (--domains) & Granularity (--resolutions)<br/>+ Held-out projection & Hungarian label alignment"]
    D --> E["4. Quantitative benchmark & confounding audit<br/>(Held-out ARI, Pairwise 11×11 ARI, TIC/scan η²)"]
    E --> F["5. Native masks, consensus maps &<br/>Method × K × Resolution visual grids"]
    Opt["Optional: Photo pairing<br/>(msi_to_bright_pixels.tsv.gz)"] -.-> G["Optional brightfield<br/>domain overlays"]
    F --> G
    F --> H["Downstream Stages 10, 11 & 12"]
```

### Step 1: Feature Filtering & Train-Only Scaling
- Restrict clustering inputs to on-tissue pixels (`roi != "off_tissue"`) and features passing both `peak_index.tsv` (`qc_flag == "pass"`) and the anti-circularity filter (`in_shortlist == False`).
- Apply the selected pixel scaling (`tic`, `median`, `none`, or `rms`) followed by variance stabilization ($\log1p$ and z-score standardization fitted strictly on **training acquisitions**, `split == "train"`).

### Step 2: Eleven Pluggable Clustering Engines Across Four Paradigms (`--methods`)
All models are fitted exclusively on **training acquisitions** and projected onto **held-out acquisitions** (`split == "holdout"`) without refitting to prevent data leakage:

| Paradigm | Method ID | Algorithm & Spatial Regularization | Granularity Control & Held-Out Projection |
| :--- | :--- | :--- | :--- |
| **1. Classical Feature-Space** | `kmeans` / `bisecting_kmeans` | Joint PCA (`--n-pcs`) followed by standard K-means or divisive Bisecting K-means (zero spatial smoothing baseline) | Sweeps `--domains` ($K$); nearest-centroid assignment on held-out PCA embeddings; confidence from centroid distance margin |
| | `gmm` | Gaussian Mixture Model fitted on train-only PCA embeddings | Sweeps `--domains` ($K$); posterior component probabilities on held-out embeddings (`confidence = max_posterior`) |
| **2. Spatially Regularized Statistical** | `sa_kmeans` | **Spatially-Aware K-means:** Blends pixel PCA embeddings with 4/8-connected native raster neighbors (`--spatial-weight`) prior to K-means | Sweeps `--domains` ($K$) and `--spatial-weights`; nearest-centroid assignment in smoothed PCA space |
| | `ssc` | **Spatial Shrunken Centroids:** Gaussian/adaptive spatial kernel smoothing (`--spatial-radius`) + $L_1$ soft-thresholded centroid shrinkage (`--shrinkage`) | Sweeps `--domains` ($K$) and `--shrinkage`; minimum shrunken-centroid distance classification with built-in ion selection |
| | `hmrf` | **Hidden Markov Random Field:** Models domain labels as a spatial Potts energy field ($\beta$ neighborhood smoothness) via EM optimization | Sweeps `--domains` ($K$) and Potts smoothness $\beta$; iterative ICM/belief-propagation inference on held-out raster neighbors |
| **3. Graph & Manifold** | `spatial_leiden` | **Spatially-Constrained Leiden:** Community detection over a hybrid feature-kNN + native spatial adjacency graph | Sweeps `--resolutions` (`0.2` to `1.5`), logging realized `effective_n_domains`; projects held-out pixels via kNN/centroid classifier trained on training communities |
| | `umap_hdbscan` | **UMAP + HDBSCAN:** Non-linear manifold embedding followed by density-based clustering (isolating unclustered outlier pixels as `domain_noise`) | Sweeps density granularity (`--min-cluster-size` / `--resolutions`), logging `effective_n_domains` and `noise_fraction`; projects held-out pixels via approximate HDBSCAN prediction |
| | `snn` | **SNN spectral:** Partitions a Jaccard-weighted graph of shared peak-intensity neighbors in training PCA space | Sweeps `--domains`, with frozen training-neighbor voting on holdout sections |
| | `snn_leiden` | **SNN–Leiden:** Finds communities on the same weighted SNN graph | Sweeps `--resolutions`, reports realized K and projects with frozen training-neighbor voting |
| **4. Deep Spatial Graph Networks** | `spatial_gae` | **Graph Attention / Convolutional Autoencoder** (`STAGATE` / `GraphST` / `SpaGCN` architecture) jointly encoding spectral profiles and spatial neighbor graphs *(optional PyTorch runtime; skips with a recorded reason when unavailable)* | Sweeps `--domains` ($K$) or `--resolutions` on learned latent embeddings; encoder forward-pass inference on held-out graphs |

### Step 3: Cross-Granularity ($K$ vs. Resolution) Alignment & Quantitative Audit
1. **Unifying Fixed-$K$ and Resolution-Driven Runs:**
   - Fixed-$K$ engines (`kmeans`, `bisecting_kmeans`, `gmm`, `sa_kmeans`, `ssc`, `hmrf`, `spatial_gae`, `snn`) evaluate every $K \in \text{--domains}$ (default `3 4 5 6`).
   - Resolution-driven engines (`spatial_leiden`, `umap_hdbscan`, `snn_leiden`) sweep `--resolutions` (default `0.2 0.4 0.6 0.8 1.0 1.2`), record the realized `effective_n_domains`, and match each resolution trial to its nearest realized $K$ stratum (`K = 3..6`) for direct cross-paradigm comparison.
2. **Hungarian Label Alignment & Multi-Method Consensus:**
   - Within each target $K$ stratum, solve optimal bipartite matching (Hungarian algorithm maximizing training-pixel overlap against `sa_kmeans` or `--reference-method`) so labels indicate matched training-pixel overlap across the evaluated methods.
   - Compute full $11 \times 11$ pairwise Adjusted Rand Index matrices (`pairwise_method_ari.tsv`) and per-pixel consensus masks (`consensus_masks/<acquisition_id>.tsv`) capturing majority-vote labels and cross-paradigm disagreement entropy.
3. **Reproducibility & Technical Confounding Gate (`segmentation_trials.tsv`):**
   - Track random-seed stability (`seed_ari`), held-out projection stability (`heldout_stability`), overlap with optional prior coarse masks (`coarse_overlap_ari`), and variance explained ($\eta^2$) by raw `tic` and `scan_order` (flagging `tech_confounded_warn = True` when `tic_eta2 > 0.35` or `scan_order_eta2 > 0.35`).

### Step 4: Neutral Mask Export & Epistemic Naming Guardrail
- Export standardized native-coordinate masks (`roi_masks/<acquisition_id>.tsv` for the selected primary model, plus `roi_masks_<method>_<granularity>/<acquisition_id>.tsv` across benchmarked trials).
- *Naming guardrail:* Assign neutral identifiers (`domain_1`, ..., `domain_K`). Never assign biological or anatomical labels solely from unsupervised clustering; anatomical naming requires verified histological landmarks or [Atlas registration](11_atlas_registration.md).

---

## 3. Multi-Method × Domain × Resolution Visualization Suite

`spatial_regions.py` automatically renders four standardized diagnostic figure sets (non-interactive `Agg` backend, `300 dpi`) in native MSI coordinates:

1. **`overlays/<acquisition_id>_all_methods_K<k>.png` (2×7 Spatial Comparison Grid per Domain Count $K$):**
   - Panels 1–11 display native `x–y` domain maps for all eleven method IDs (`kmeans`, `bisecting_kmeans`, `gmm`, `sa_kmeans`, `ssc`, `hmrf`, `spatial_leiden`, `umap_hdbscan`, `spatial_gae`, `snn`, `snn_leiden`) using Hungarian-aligned `domain_1`..`domain_K` color palettes.
   - Panel 12 renders the **Multi-Method Consensus Map**; Panel 13 renders the **Cross-Paradigm Disagreement Entropy Heatmap** highlighting boundary pixels where spatial smoothing or non-linear graph methods diverge from classical feature-space baselines.
2. **`overlays/<acquisition_id>_granularity_sweep.png` (Method × Domain / Resolution Matrix):**
   - Rows represent representative methods across the four paradigms; columns progress across `--domains` ($K = 3 \rightarrow 4 \rightarrow 5 \rightarrow 6$) and `--resolutions` ($0.2 \rightarrow 0.4 \rightarrow 0.8 \rightarrow 1.2$), visualizing hierarchical domain splitting and spatial smoothing trade-offs on the same tissue section.
3. **`method_resolution_benchmark.png` (2×3 Quantitative Multi-Paradigm Dashboard):**
   - **Panel A (Held-Out & Seed Stability vs. $K$ / Resolution):** Line/point curves comparing `heldout_stability` and `seed_ari` across the evaluated methods and granularity settings.
   - **Panel B (Resolution-to-Domain Scaling Curve):** Plots realized `effective_n_domains` and `noise_fraction` against `--resolutions` (for `spatial_leiden`, `snn_leiden` and `umap_hdbscan`) and active ion fraction against $L_1$ `--shrinkage` for SSC.
   - **Panel C (11×11 Cross-Method Concordance Heatmap):** Clustered `pairwise_method_ari` matrix illustrating structural agreement within and between the four clustering paradigms.
   - **Panel D (Technical Confounding Audit):** Grouped bars of `tic_eta2` and `scan_order_eta2` across methods and resolutions with the `0.35` confounding threshold marked.
   - **Panel E (Domain Hierarchy & Clustree Transition Diagram):** Shows how `domain_1`..`domain_K` subdivide across increasing $K$ and `resolution` values.
   - **Panel F (Cross-Section Coverage & Feature Sparsity):** Compares `region_coverage.tsv` consistency across acquisitions alongside active feature counts (`ssc` shrunken feature selection).
4. **`overlays/<acquisition_id>_native_domains.png` & Optional Brightfield Overlay:**
   - Always renders the selected model’s native `x–y` domain map paired with its `assignment_confidence` heatmap.
   - Renders `overlays/<acquisition_id>_brightfield_domains.png` **only when** `--photo-pairing` (or `--raw`) is supplied.

---

## 4. Run Commands & Output Data Contract

### CLI Execution

```bash
# 1. Benchmark all 11 methods across domain counts (3..6) and resolutions (0.2..1.2) on native coordinates
python -m msi_workflow segment \
  --run RUN_DIR \
  --audit PEAK_AUDIT/peak_index.tsv \
  --shortlist TRIAL_QC/contrast_review.tsv \
  --norm-summary NORM_QC/summary.json \
  --methods all \
  --domains 3 4 5 6 \
  --resolutions 0.2 0.4 0.6 0.8 1.0 1.2 \
  --out DOMAIN_BENCHMARK

# 2. Run selected methods with custom spatial weights, coarse-mask check, and optional brightfield overlay
python -m msi_workflow segment \
  --run RUN_DIR \
  --audit PEAK_AUDIT/peak_index.tsv \
  --shortlist TRIAL_QC/contrast_review.tsv \
  --norm-summary NORM_QC/summary.json \
  --methods sa_kmeans ssc spatial_leiden hmrf \
  --domains 3 5 \
  --resolutions 0.4 0.8 \
  --coarse-masks PRIOR_DOMAIN_RUN/roi_masks \
  --photo-pairing PHOTO_PAIRING \
  --out DOMAIN_RUN_SELECTED
```

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `roi_masks/<acquisition_id>.tsv` *(and per-trial subdirs)* | TSV | Native-coordinate domain assignment table (`n_pixels` rows):<br>• `acquisition_id` (`str`), `pixel_idx` (`int32`), `x` (`float32`), `y` (`float32`) — immutable native keys<br>• `roi` (`str`) — Hungarian-aligned neutral domain label (`"domain_1"`..`"domain_K"`, `"domain_noise"`, or `"off_tissue"`)<br>• `assignment_confidence` (`float32`) — posterior probability or normalized margin score (`[0, 1]`) |
| `consensus_masks/<acquisition_id>.tsv` | TSV | Multi-method consensus table per target $K$: `acquisition_id`, `pixel_idx`, `x`, `y`, `target_k`, `consensus_roi`, `agreement_fraction`, `disagreement_entropy` |
| `segmentation_trials.tsv` | TSV | Master parameter-grid & QC audit across all `(method, domains, resolution)` runs: `trial_id`, `paradigm`, `method`, `requested_k`, `resolution_or_shrinkage`, `effective_n_domains`, `noise_pixel_pct`, `spatial_weight`, `n_clustering_features`, `n_active_features`, `seed_ari`, `heldout_stability`, `mean_peer_ari`, `coarse_overlap_ari`, `tic_eta2`, `scan_order_eta2`, `tech_confounded_warn` (`bool`), `runtime_sec`, `selected` (`bool`) |
| `pairwise_method_ari.tsv` | TSV | Full pairwise cross-method concordance table stratified by exact realized $K$. The companion `pairwise_target_bucket_ari.tsv` compares the candidates shown in the target-K maps. Exact-table columns include `realized_k`, `method_a`, `trial_a`, `method_b`, `trial_b`, `train_ari`, `heldout_ari`, `overall_ari` |
| `region_coverage.tsv` | TSV | Cross-section domain composition table: `trial_id`, `method`, `effective_n_domains`, `acquisition_id`, `specimen_id`, `condition`, `split`, `roi`, `n_pixels`, `pct_on_tissue_area`, `median_tic` |
| `domain_markers.tsv` | TSV | Post-hoc descriptive ion enrichment (plus SSC shrunken $t$-scores for `ssc`): `trial_id`, `method`, `roi`, `feature_id`, `mz_center`, `in_domain_det_rate`, `out_domain_det_rate`, `log2_enrichment`, `ssc_score` |
| `overlays/*` & `method_resolution_benchmark.png` | PNG | Native multi-method comparison grids (`_all_methods_K<k>.png`), granularity sweep matrices (`_granularity_sweep.png`), quantitative benchmark dashboard (`method_resolution_benchmark.png`), confidence maps (`_native_domains.png`), and optional brightfield overlays (`_brightfield_domains.png`) |

> **Downstream Handoff:** Native domain masks (`roi_masks/<acquisition_id>.tsv`) feed directly into [Section registration](10_section_registration.md), [Atlas registration](11_atlas_registration.md), and within-domain contrasts in [Differential analysis](12_differential_analysis.md). Archive multi-paradigm clustering benchmarks in [Results index](../results/README.md).

## Runtime and benchmark interpretation

- With all selected methods, the implementation benchmarks eleven algorithm IDs. Classical K-means and bisecting K-means are separate engines. The default command without --methods uses spatially aware k-means. The Gaussian mixture uses diagonal covariance. K-means, bisecting K-means, GMM, and graph autoencoding share the training PCA basis. The default --n-pcs is 15. The raster blend can use --connectivity 4 or 8. HMRF uses four-connected checkerboard inference and defaults to Potts weights --betas 0.5 1.5.
- Leiden uses the R igraph package. The default resolution grid applies to the graph and density methods. The density engine fits UMAP on training pixels and uses the frozen transform and HDBSCAN approximate prediction for every section. At resolution 1, --min-cluster-size is the requested HDBSCAN minimum size. At other resolutions, the size is rounded from that baseline divided by the resolution, with a minimum of 2. HDBSCAN noise, including undispatched holdout pixels, is retained as domain_noise with its prediction strength. [igraph Leiden](https://r.igraph.org/reference/cluster_leiden.html) · [HDBSCAN approximate prediction](https://hdbscan.readthedocs.io/en/latest/prediction_tutorial.html)
- The optional graph autoencoder uses native sparse graph convolution in PyTorch, fits section graphs from training acquisitions, and partitions frozen held-out encoder outputs at the requested K. This is a compact graph-convolutional implementation inspired by spatial graph models such as STAGATE. Its weighted graph propagation uses the native raster and runs on CPU. [STAGATE](https://www.nature.com/articles/s41467-022-29439-6)
- SSC performs Gaussian or adaptive smoothing and feature-space centroid shrinkage so scores map back to measured ions. Set --ssc-kernel adaptive to downweight dissimilar neighboring spectra. HMRF fits diagonal Gaussian emissions using hard EM with Potts label updates. Frozen emissions are used for within-section inference on held-out slices. [Cardinal spatial shrunken centroids](https://www.bioconductor.org/packages/release/bioc/manuals/Cardinal/man/Cardinal.pdf) · [Spatial HMRF](https://pubmed.ncbi.nlm.nih.gov/30758831/)
- The trial table records requested, target and effective counts separately. A resolution attaches to the nearest requested K, with ties going to the smaller K. For each method within a target K, comparison figures prefer an exact count when available, then the closest count. Unmatched regions have unique neutral labels. The exact-K pairwise table leaves ARI cells blank when an engine did not realize that count. The companion target-bucket table retains comparisons between different realized counts and identifies both counts. Consensus uses the available method representatives, keeps noise explicit, records vote ties, and favors the reference label when it is tied for first.
- The primary comparison uses the worst-section silhouette in a common unsmoothed PCA space. Density noise contributes zero to this score. Coverage, held-out seed stability and technical confounding gates apply to the selection. Cluster correspondence and interval continuity are exploratory and can be checked against independently verified landmarks.

[Ten-section method and resolution sweep results](../results/run_20261206_10samples_stage09_sweep/README.md)
## Shared-nearest-neighbor comparison

The two SNN engines use the same graph fitted to training pixels. Each edge in the union of directed kNN links gets weight $|N_i\cap N_j|/|N_i\cup N_j|$. Defaults are 20 intensity neighbors and a pruning threshold of 1/15, configurable through --snn-neighbors and --snn-prune. SNN spectral partitions the graph at a fixed K. SNN–Leiden uses weighted modularity and lets isolated training vertices abstain from voting. Both use the fitted training neighbor index to assign held-out pixels. The confidence score measures the top-two vote margin. The graph uses peak intensities in PCA space. Native coordinates determine the evaluation metrics and display. [Seurat SNN construction](https://satijalab.org/seurat/reference/findneighbors)

~~~bash
python -m msi_workflow segment \
  --run RUN_DIR --audit PEAK_AUDIT --shortlist TRIAL_QC/contrast_review.tsv \
  --norm-summary NORM_QC/summary.json --methods snn snn_leiden ssc \
  --reference-method ssc --domains 3 4 5 6 \
  --resolutions 0.025 0.05 0.1 0.15 0.2 0.4 0.8 1.2 --out SNN_COMPARISON
~~~
