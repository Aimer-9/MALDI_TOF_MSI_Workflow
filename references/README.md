# MALDI matrix ion catalog

[matrix_ions.csv](matrix_ions.csv) is the in-house exact-mass search table. Each row records the matrix, acquisition polarity, ion assignment, elemental composition, monoisotopic m/z, and source. `DAN` denotes 1,5-diaminonaphthalene. `M` denotes the neutral matrix molecule or, for NEDC, its free base. All listed ions have a single charge. Matrix, solvent, substrate, laser settings, and tissue can change which ions appear.

| Matrix | Published calibrants to look for by polarity |
| --- | --- |
| 1,5-DAN | Negative 156.06930 [M−H₂]•⁻. Positive 158.08385 [M]•⁺. |
| DHB | Negative 153.01933 and 289.03538. Positive 137.02332. |
| CHCA | Positive 146.06004 and 455.00423. |
| 9-AA | Negative 193.07712 and 385.14587. |
| NEDC | Published chloride background ions at 34.96940 and 70.94608. Both are below the DAN cohort's acquired m/z range and are non-specific. |
| 2,6-DHAP | Negative 151.04007 and 303.08741. Positive 153.05462 and 228.96638. |
| Norharmane | Negative 167.06147 and 333.11457. Positive 169.07602 and 337.14477. |

- `published_calibrant` denotes an ion used for calibration in the cited study. `published_ion` denotes an assignment reported by the source. [Treu and Römpp article](https://doi.org/10.1002/rcm.9110) · [Supplementary tables reproduced in the Treu dissertation](https://epub.uni-bayreuth.de/id/eprint/6407/1/Dissertation_Treu.pdf) · [Hou et al., NEDC matrix spectrum in Figure 1](https://pubs.rsc.org/en/content/getauthorversionpdf/C4AN00297K#page=16)
- `theoretical` denotes a mass calculated from a formula and charge. The catalog includes these masses for exploratory matching.
- Local calibration requires evidence of matrix origin from matrix-only or off-tissue pixels, plus reproducible, unsaturated peaks and holdout calibration QC. The adaptive alignment whitelist is a separate input that also controls peak removal. Use only reviewed assignments in that whitelist.

## Search Bruker centroid caches

Run from `project_msi` in the MSI Python environment. Set the matrix and polarity for each acquisition batch. Use `both` for exploratory mass matching when polarity is unconfirmed.

```bash
python -m msi_workflow search-matrix-ions RAW_DAT_DIR CENTROID_CACHE OUT_DIR \
  --matrix-type DAN --polarity negative \
  --guide-run PROGRESSIVE_ALIGNMENT_DIR
```

The command screens raw centroid m/z and, if supplied, the prior relative-calibration guide separately. It requires SNR ≥5 and within-pixel nearest-neighbor separation >25 ppm by default. It reports isolated matches within ±20 ppm and ±100 ppm, with a separate SNR ≥20 count in the tight window. One centroid per pixel per window is retained, prioritizing SNR. A section contributes to a reproducibility count when at least three pixels and 0.2% of its raster meet the corresponding criterion. The wider window can reveal drift or nearby peaks. Within-window mass errors are conditional on matching.

The outputs are `ion_summary.tsv`, `section_matches.tsv`, the tight-window pixel matches for spatial review, and `search_settings.json`. The [first in-house audit](../results/archive/matrix_anchor_search/README.md) covers the DAN mouse-brain cohort.
