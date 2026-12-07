# Metabolite Annotation by Exact Mass

[Workflow overview](00_overview.md) · [Matrix-ion search](03_matrix_ion_search.md) · [Peak quality control](05_peak_quality_control.md) · [Pathway analysis](13_pathway_analysis.md) · [Code](../msi_workflow/annotation/mass_match.py) · [CLI reference](16_commands.md)

## 1. Inputs & Reference Data Contract

- **Feature Table (`FEATURES.tsv`):** Any tab-separated file containing a finite, strictly positive `mz` column (`float64`), plus an optional `feature_id` column (auto-generated if omitted). Accepts `features.tsv` from Track A ([Preprocessing](01_preprocessing.md)), feature exports from Track B ([Peak alignment](04_peak_alignment.md)), or custom summary tables.
- **Reference Database Directory (`KEGG_REFERENCE`):**
  - `compounds.tsv.gz`: Must contain `kegg_id` (`str`), `exact_mass` (`float64`, neutral monoisotopic mass), `name` (`str`), and `pathway_ids` (`str`, semicolon- or comma-delimited).
  - `pathways.tsv`: Must contain `map_number` (`str`), `mouse_pathway` (or organism pathway name, `str`), and `category` (`str`).
- **Optional Provenance & Exclusion Filters:**
  - `--matrix-strip MATRIX_AUDIT/matrix_strip_list.tsv` (from [Matrix-ion search](03_matrix_ion_search.md)): Flags or excludes features falling within `±10 ppm` of known matrix clusters, $M+1$, or $^{37}\text{Cl}$ companion ions so matrix background is not misannotated as endogenous metabolites.
  - `--audit PEAK_AUDIT/peak_index.tsv` (from [Peak quality control](05_peak_quality_control.md)): Attaches upstream `qc_flag` status to each annotated feature.

---

## 2. Matching Protocol, Scenarios & Epistemic Guardrails

```mermaid
flowchart LR
    A["Features (mz) + Reference DB"] --> B["1. Optional matrix & QC flag screen"]
    B --> C["2. Polarity & adduct mass expansion"]
    C --> D["3. Hybrid tolerance match<br/>max(min_da, ppm_tol)"]
    D --> E["4. Multi-hit retention & ambiguity weights<br/>-> Stage 13 Pathway Analysis"]
```

1. **Matrix & Technical QC Screening**
   - Validate that all input `mz` values are finite and `> 0`. When `--matrix-strip` is supplied, flag features matching known matrix background (`is_matrix_ion = True`) and exclude them by default unless `--keep-matrix-hits` is explicitly requested.
2. **Polarity & Adduct Scenario Expansion**
   - Select an explicit polarity and adduct scenario (`--scenario`) matching acquisition metadata:
     - `negative_10ppm` / `negative_25ppm` / `negative_50ppm` / `negative_75ppm`: Models deprotonation ($[\text{M}-\text{H}]^-$) at the specified ppm tolerance (use `10ppm` or `25ppm` for 4D-calibrated Track B matrices; `50ppm` or `75ppm` for uncalibrated/wide-window sensitivity screens).
     - `negative_cl_50ppm`: Models both $[\text{M}-\text{H}]^-$ and chloride adducts ($[\text{M}+\text{Cl}]^-$, recommended for `NEDC`, `9-AA`, and `Norharmane` acquisitions).
     - `positive_10ppm` / `positive_50ppm`: Models protonated ($[\text{M}+\text{H}]^+$), sodiated ($[\text{M}+\text{Na}]^+$), and potassiated ($[\text{M}+\text{K}]^+$) adducts.
3. **Hybrid Mass Interval Matching**
   - For each feature $m/z$ and theoretical adduct $m/z_{\text{calc}}$, evaluate matches within a hybrid half-width tolerance:
     $$\Delta m/z_{\text{tol}} = \max\left(\text{min\_da},\ m/z_{\text{obs}} \times \text{ppm\_tol} \times 10^{-6}\right)$$
     where `--min-da` defaults to `0.007 Da` (preventing overly narrow windows in the low-mass region) and can be tightened (e.g., `0.002 Da`) for high-resolution calibrated runs.
   - Compute signed mass error (`signed_ppm_error`), absolute mass error (`abs_da_error`), inferred neutral mass, adduct species, compound ID, and mapped pathway memberships.
4. **Ambiguity Retention & Structural Confidence Guardrail**
   - **Retain all plausible isobars/isomers:** Never arbitrarily collapse multiple within-tolerance hits to a single top match. Record `n_feature_candidates` per feature and assign `ambiguity_weight = 1.0 / n_feature_candidates` for downstream pathway weighting.
   - **MSI Level 3 / Putative Boundary:** Exact-mass matching alone provides putative formula/compound hypotheses only. Assign higher structural confidence (MSI Level 1–2) **only** when supported by orthogonal evidence such as MS/MS fragmentation spectra, authentic chemical standards, or trapped ion mobility collision cross sections (CCS).

---

## 3. Run Command & Output Data Contract

### CLI Execution

```bash
python -m msi_workflow annotate \
  --features FEATURES.tsv \
  --reference KEGG_REFERENCE \
  --matrix-strip MATRIX_AUDIT/matrix_strip_list.tsv \
  --audit PEAK_AUDIT/peak_index.tsv \
  --scenario negative_50ppm \
  --min-da 0.007 \
  --out CANDIDATES.tsv
```

### Output Artifacts & Canonical Schema

| Artifact | Format | Schema / Content Contract |
| :--- | :--- | :--- |
| `CANDIDATES.tsv` | TSV | One row per `(feature_id, kegg_id, adduct)` match:<br>• `feature_id` (`str`), `obs_mz` (`float64`), `inferred_neutral_mass` (`float64`)<br>• `adduct` (`str`), `theoretical_adduct_mz` (`float64`), `signed_ppm_error` (`float64`), `abs_da_error` (`float64`)<br>• `kegg_id` (`str`), `compound_name` (`str`), `pathway_ids` (`str`), `pathway_names` (`str`), `pathway_categories` (`str`)<br>• `n_feature_candidates` (`int32`), `ambiguity_weight` (`float32`), `is_matrix_ion` (`bool`), `qc_flag` (`str`), `evidence_level` (`"MS1_exact_mass"`) |
| `annotation_provenance.json` | JSON | Written alongside `CANDIDATES.tsv`: input feature file hash, reference DB snapshot/version, `--scenario`, `--min-da`, adduct mass constants, total matched features, and multi-hit ambiguity summary |

> **Pathway Integration & Provenance:** [Pathway analysis](13_pathway_analysis.md) invokes this exact matching engine internally and uses `ambiguity_weight` to down-weight multi-compound features. Archive run-specific provenance logs in [Results index](../results/README.md).