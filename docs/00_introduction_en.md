# Introduction to MALDI-TOF Spatial Metabolomics

[简体中文](00_introduction_zh.md) · [Workflow overview](00_overview.md) · [Command guide](16_commands.md) · [Results index](../results/README.md)

This guide follows a mouse brain section from the raw Bruker Rapiflex signal to an ion image, a group comparison, and a pathway hypothesis. The numerical examples illustrate the methods.

## 1. What the instrument measures

A laser fires at successive positions on a matrix-coated tissue section. The matrix absorbs energy and assists desorption and ionization of nearby molecules. A pixel is the recorded laser position, often with multiple shots contributing to its spectrum. One section gives a raster of spectra $I_p(m/z)$ indexed by native $(x,y)$ coordinates. Raster pitch is the distance between positions. Laser footprint, matrix preparation, and analyte spreading also affect effective spatial resolution. The mouse brain pilot uses 1,5-diaminonaphthalene (1,5-DAN). [Imaging MS principles](https://pmc.ncbi.nlm.nih.gov/articles/PMC5425681/) · [Matrix ions as internal standards](https://doi.org/10.1002/rcm.9110)

In an ideal linear time-of-flight analyzer, an ion of mass $m$ and charge $ze$ accelerated through voltage $V$ has kinetic energy $|z|eV$. Over a flight path of length $L$,

$$
t=L\sqrt{\frac{m}{2|z|eV}}.
$$

Flight time therefore scales with the square root of mass-to-charge ratio under these assumptions. In practice, timing offsets, ion optics, and instrument calibration determine the mass axis in the export. The workflow reconciles the Bruker channel grid and recorded positions with the acquisition metadata. A known reference ion and the orientation in the vendor viewer provide useful checks. [Profile preprocessing](01_preprocessing.md)

A **profile** contains sampled intensities across each peak. A **centroid** summarizes a detected peak with an estimated $m/z$ and a signal value. Resolving power is $R=(m/z)/\mathrm{FWHM}$, where FWHM is the full width at half maximum. Mass accuracy describes agreement with a reference mass. An ion image shows the measured signal at each acquired position. Ion suppression, matrix coating, laser power, and detector saturation can all affect the signal. One molecule may produce several ion features through adducts, fragments, or isotopes. Conversely, one measured mass can match several compounds. [Centroid extraction](02_centroid_extraction.md) · [Metabolite annotation](07_metabolite_annotation.md)

## 2. How the workflow fits together

~~~mermaid
flowchart TD
    S["Profile spectra, native x–y positions, and design metadata"]
    S --> P["01 · Quantify shared profile windows"]
    S --> C["02–03 · Extract centroids and screen matrix ions"]
    C --> A["04 · Calibrate mass and align centroid peaks"]
    P --> Q["05–06 · Audit features and evaluate normalization"]
    A -->|Accepted matrix| Q
    Q --> F["07 · Match candidate compounds"]
    Q --> R["09 · Find domains from peak intensities"]
    R -.-> O["08, 10–11 · Optional photo overlay and registration"]
    Q --> D["12 · Compare conditions at the replicate level"]
    R --> D
    D --> W["13 · Score pathway hypotheses"]
    F --> W
    R --> M["14 · Optional spatial multiomics"]
    Q -. Review failed QC .-> P
    Q -. Review failed QC .-> A
~~~

Record the acquisition ID, specimen ID, condition, batch, polarity, matrix, and acquisition settings. Include verified tissue masks when available. Same-section photographs are optional. Keep sections from the same specimen together when assigning training and holdout data. The **profile route** learns common mass windows on training acquisitions and quantifies them in each pixel. The **centroid route** caches low-SNR events and models drift before assigning peaks to features. It can recover features that fixed windows miss when the mass axis moves, subject to calibration and export checks. Each accepted route yields a pixel-by-feature intensity matrix, feature centers, pixel metadata, and detection information. [Workflow overview](00_overview.md)

## 3. From a profile to a measured peak

Model a raw spectrum as $I_p(u)=B_p(u)+S_p(u)+\epsilon_p(u)$, where $u=m/z$, $B$ is baseline, $S$ is peak signal, and $\epsilon$ represents noise. For a profile window $W$, the workflow estimates $B$ from nearby channels outside occupied windows and quantifies $\sum_{j\in W}\max(I_j-B,0)$. It also records a separate detection flag based on the window apex and flank noise. Optional profile mass correction uses scan-order reference observations and requires improved held-out agreement before accepting the correction. [Profile preprocessing](01_preprocessing.md)

The centroid route estimates baseline by morphological opening, a local minimum followed by a local maximum over a mass window. It estimates noise from adjacent channel differences. For approximately independent Gaussian channel noise, taking a difference increases its standard deviation by $\sqrt{2}$, giving

$$
\widehat{\sigma}_{\mathrm{noise}}\simeq \frac{1.4826}{\sqrt{2}}\operatorname{MAD}(\Delta I).
$$

MAD is the median absolute deviation from the median. The baseline-subtracted apex divided by the estimated noise gives the signal-to-noise ratio (SNR). Candidate apices with $\mathrm{SNR}\ge2$ enter the cache. For equally spaced channels, the three-point parabolic estimate of the apex offset in channel units is

$$
\delta=\frac{I_{-1}-I_{+1}}{2(I_{-1}-2I_0+I_{+1})}.
$$

The workflow bounds the refinement to half a channel and records the distance to each centroid's nearest neighbor within the same pixel. For example, a strong peak more than 25 ppm from its closest neighbor can enter isolation-based anchor screening. Weak cached peaks remain candidates until alignment and QC. [Centroid extraction](02_centroid_extraction.md)

## 4. How peaks become comparable across sections

**Mass error and correction.** The signed error is $e_{\mathrm{ppm}}=10^6(m_{\mathrm{obs}}-m_{\mathrm{ref}})/m_{\mathrm{ref}}$, with $m$ denoting $m/z$ here. A peak at 500.005 relative to 500.000 has an error of $+10$ ppm. With predicted drift $d$ in ppm, the correction is $m_{\mathrm{corr}}=m_{\mathrm{obs}}/(1+d\,10^{-6})$. The signed median shows systematic shifts. The median and 90th percentile of absolute error measure typical and upper-tail disagreement. Residuals against endogenous anchors inferred from the dataset primarily measure agreement to a shared mass grid. [Peak alignment](04_peak_alignment.md)

**Hybrid anchors.** The adaptive route combines validated lower-mass matrix ions and strong, isolated, reproducible higher-mass endogenous ions. Matrix formula and polarity define candidate masses. Tight and wide mass searches, verified on- and off-tissue support, and saturation checks help identify usable references. Both sources can contribute a monoisotopic $M+0$ peak and a validated $M+1$ partner. For an unresolved matrix $M+1$ peak, the relative weight of single isotope substitution $j$ is $w_j=n_j p_{\mathrm{heavy},j}/p_{\mathrm{light},j}$, using the element's atom count $n_j$ and natural isotope abundances. The predicted centroid offset is

$$
\Delta(m/z)_{M+1}=\frac{\sum_j w_j\Delta m_j}{|z|\sum_j w_j}.
$$

A singly charged endogenous $^{13}\mathrm C$ partner is screened near a $+1.003355$ Da offset, alongside intensity ratio, spatial concordance, and reproducibility checks. The holdout keeps each parent and its isotope together where enough anchor families are available. Held-out residuals evaluate a regularized thin-plate spline in $m/z$, $x$, $y$, and $\log_{10}(\mathrm{raw\ TIC})$. The relative correction is retained when the adaptive fit fails its improvement checks. [Matrix-ion search](03_matrix_ion_search.md) · [Peak alignment](04_peak_alignment.md)

**Progressive alignment.** Strong, isolated peaks establish a relative mass axis per section and in spatial sub-grids with sufficient support. The sweep admits weaker centroids and tracks the fraction of bins detected in at least 80% of sections, co-detection in the eight-connected raster, absolute mass residuals in newly added bins, and incremental feature gain. The SNR threshold balances feature gain against drops in sharing or local support and the target for the 90th percentile of mass error. Review the final precision gate before using the panel. [Peak alignment](04_peak_alignment.md)

**Adaptive alignment.** After calibration, the pipeline removes matrix events before calculating post-strip TIC and constructing a target/decoy comparison. The decoy shifts the same surviving events by $+0.3700$ Da. Kernel density estimation (KDE) pools nearby centroids using Gaussian bandwidth $\sigma=(m/z)/(2.355R)$ and intensity weights proportional to $\log(1+I)$. Density maxima identify candidate centers, and valleys delimit nearby modes. The SNR sweep checks spatial or section support, tissue enrichment, mass residuals, and density separation. The ratio $N_{\mathrm{decoy}}/\max(N_{\mathrm{target}},1)$ is a stopping diagnostic. A constant shift preserves spatial patterns, so interpreting that ratio as a feature false-positive rate requires independent negative controls. The current implementation requires verified off-tissue controls for cutoff selection, accepted local calibrations, and held-out absolute error P90 of at most 5 ppm in each section before matrix export. [Peak alignment](04_peak_alignment.md)

## 5. Quality control, normalization, and iteration

Review each feature with common-scale ion maps, detection masks, and residual or centroid-density plots across sections. Compare per-section detection fractions and intensity quantiles by group and batch. A feature confined to a small brain region can have low whole-section coverage. Section depth, domain area, and intensity near the detection limit can all affect sharing. Inspect residuals where the ion was detected and repeat the comparison within comparable domains to determine whether the mass assignment is consistent. [Peak QC](05_peak_quality_control.md) · [Visualization](15_visualization.md)

Normalization rescales pixel intensities by a valid factor $s_p$, giving $X'_{pi}=X_{pi}/s_p$ up to a common multiplier. The project compares raw intensities with options such as total ion current (TIC), median profile intensity, and root-mean-square feature intensity. Raw profile TIC sums sampled intensities. Adaptive post-strip TIC sums surviving events under that route's definition. A strong ion can dominate a TIC denominator and alter the apparent contrast of other ions. Compare technical dispersion on shared tissue support, using interleaved pixels in native $12\times12$ tiles, and inspect maps after scaling. The detection flag comes from measurement. Use pixel metadata to distinguish measured zeros, below-threshold observations, and unacquired or excluded coordinates. [Normalization](06_normalization.md)

During iteration, keep raw inputs and the split fixed, write each trial separately, and compare mass residuals, feature support, spatial maps, and effect stability together. Tune on training acquisitions and assess the chosen settings on the holdout. A failed gate may justify using a narrower feature list or proceeding via the profile route. [Peak QC](05_peak_quality_control.md) · [Command guide](16_commands.md)

## 6. Spatial domains, photographs, and registration

Build metabolic domains from QC-passed peak intensities using a shared PCA fit on training acquisitions. Compare classical, spatial statistical, graph, and graph-autoencoder methods across target domain counts and graph resolutions. The graph methods include a shared-neighbor spectral partition and SNN–Leiden based on peak intensities. Use training-overlap label matching and consensus maps to see where the different partitions agree. A same-section photograph can be paired with the native MSI coordinates for optional overlay and orientation checks. Excluding preliminary contrast candidates from clustering reduces reuse of condition-associated signals to define the regions tested downstream. Review held-out projection, stability across seeds, domain area, and association with TIC or scan order before choosing the domain count and spatial weight. Labels such as domain_1 describe metabolic patterns. Assigning hippocampus, striatum, or thalamus requires independent landmarks and the appropriate coronal level. [Photo pairing](08_photo_pairing.md) · [Spatial segmentation](09_spatial_segmentation.md)

Section-to-section registration helps compare patterns across slices. Optional atlas registration may apply affine and non-rigid transforms to metabolic-domain images using verified section orientation and anatomical landmarks. Retain native MSI coordinates for quantification and use the bright slide of the same physical section as a paired visual reference. Spatial multiomics additionally requires paired modality data, a documented transform, and sufficient coverage at the locations being compared. [Section registration](10_section_registration.md) · [Atlas registration](11_atlas_registration.md) · [Spatial multiomics](14_spatial_multiomics.md)

## 7. Differential analysis and multiple testing

Summarize each ion's intensity and detection fraction over valid pixels within each acquisition and region. The unit for biological inference is the independently assigned specimen. Pixels share section-level biology and technical effects, and multiple sections from one mouse inform the same specimen. For the acquisition-level pilot, the effect is the group mean difference of $\log_2(\bar X_{ai}+c_i)$, where $\bar X_{ai}$ is the intensity summary of ion $i$ in acquisition $a$ and $c_i$ is the feature's low-signal offset, based on the 10th percentile of positive summaries when available. Record the direction of the contrast. An effect of $+1$ is a twofold difference on the offset-adjusted geometric-mean scale. [Differential analysis](12_differential_analysis.md)

The two-sided permutation $p$-value is the fraction of permitted label allocations with $|T_{\mathrm{perm}}|\ge|T_{\mathrm{obs}}|$, including the observed allocation, for the studentized statistic $T$. Permutations preserve group counts within exchangeability blocks and keep sections from the same specimen together. A batch with only one condition may have no informative relabeling. With verified independent specimens, at least three per group, and an estimable batch design, the specimen-level route fits a batch-adjusted linear model and uses HC3 heteroskedasticity-consistent standard errors. Review detection, effect size, uncertainty, leave-one-acquisition-out stability, alternative scaling, and correlations with technical variables. A fixed-composition comparison uses $\sum_d\bar w_d\bar X_{adi}$ for each acquisition with the same domain weights $\bar w_d$, showing how much changes in domain area contribute to the contrast. [Differential analysis](12_differential_analysis.md)

For $m$ finite tests, Benjamini–Hochberg sorts the raw $p$-values and computes $q_{(i)}=\min(1,\min_{j\ge i}(m\,p_{(j)}/j))$. The adjusted values refer to the tested panel and depend on the inference design and assumptions. Acquisition-level results with unverified biological replication support exploratory comparisons. [Differential analysis](12_differential_analysis.md) · [Benjamini and Hochberg, 1995](https://www.jstor.org/stable/2346101)

## 8. Compound candidates and pathway hypotheses

For a singly charged ion, subtract the signed adduct offset from measured $m/z$ to infer the neutral mass. Search the compound reference under the stated polarity and adduct assumptions using a tolerance $\max(\tau_{\mathrm{Da}}, m_{\mathrm{ref}}\tau_{\mathrm{ppm}}10^{-6})$ on the matching mass axis. Keep the matching candidates and their mass errors. Exact mass leaves ambiguity among isomers and other near-mass matches. MS/MS, authentic standards, or complementary evidence can strengthen an assignment. [Metabolite annotation](07_metabolite_annotation.md) · [Imaging MS annotation methods](https://www.nature.com/articles/nmeth.4072)

The pathway screen uses QC-passed, non-matrix ions and groups supported isotope families to reduce repeat votes. Let $\mathcal C_i$ be the candidate set for representative ion $i$ and $\mathcal C_P$ the compound set for pathway $P$. Then $w_{iP}=|\mathcal C_i\cap\mathcal C_P|/|\mathcal C_i|$. If one of four candidates belongs to $P$, the ion contributes weight 0.25. With ion effect $\Delta_i$, the pathway score and net direction are reported separately.

$$
S_P=\frac{\sum_i w_{iP}|\Delta_i|}{\sum_i w_{iP}},
\qquad
D_P=\frac{\sum_i w_{iP}\Delta_i}{\sum_i w_{iP}}.
$$

A high $S_P$ can include ions that move in both directions. The workflow compares pathway scores under allowed label permutations, adjusts pathway-level tests, and reports which ions, candidate compounds, and adduct or tolerance settings drive a pathway's rank. The result is a set of MS1 pathway hypotheses. [Pathway analysis](13_pathway_analysis.md)

## 9. Where to start reading a run

| Question | Start here |
| --- | --- |
| Which acquisitions were read and held out? | Acquisition manifest, preprocessing summary, and acquisition QC |
| Did mass correction improve agreement? | Anchor coverage, held-out errors by anchor source and acquisition, and the SNR sweep |
| Does an aligned peak look consistent across samples? | Per-section ion maps, detection and strength distributions, and peak QC |
| Which scaling and region definitions were used? | Normalization summary, segmentation trials, region coverage, and native ROI masks |
| What supports a group difference? | Design metadata, effect estimates, adjusted values, and sensitivity analyses |
| Which ions and compounds drive a pathway? | Pathway results, feature weights, candidate table, and reference provenance |

Run the command below from the project_msi directory to list stages. The command guide gives their arguments and dependencies. The results index records run-specific choices and QC outcomes. [Command guide](16_commands.md) · [Results index](../results/README.md)

~~~bash
python -m msi_workflow --help
~~~
