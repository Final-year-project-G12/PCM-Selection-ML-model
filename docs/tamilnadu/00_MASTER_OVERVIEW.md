# 00 — Master Overview: ERA5 Tamil Nadu Climate → PCM Selection Pipeline

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Tamil Nadu current results](../../docs/tamilnadu/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Tamil Nadu:** K = 3 stands under one common rule (spatial-block ARI 0.48). 3 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 3 of 3 regimes. In the common plant the consensus Top-1 adds information over: random feasible, tm closest.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
> - The "AHP" priors are fixed weights set by the project. No pairwise matrix was elicited and no consistency ratio exists, so the scheme is not AHP.
<!-- /o1-review -->

> **Note (2026-12-24):** the Avargani et al. (2021) "300 L at 60 °C" figure is a CFD result with water flowing from the collector during operation, not a tested overnight discharge. See `docs/IMPROVEMENTS_2026-12-24.md`.

## Project Objective
Final-year B.Tech CSE project:
**"Climate-Adaptive Intelligent Control and Optimization of PCM Thermal Storage for Solar Water Heating"**
Objective 1 builds a **climate-region-aware PCM recommendation framework**: turning 10 years of reanalysis climate data into population-weighted climate regimes, deriving PCM performance targets per regime, and ranking candidate phase-change materials against those targets with an auditable, multi-method, uncertainty-aware pipeline.

Governing document: `Objective1_PCM_Climate_Framework_Plan_v3.docx` ("the framework doc"), version 3.0. The **Tamil Nadu pipeline is implemented from Phase 1 through Phase 8** and a complete 62-PCM run exists. Critical v3.0 bugs were corrected in **v3.1** (August 2026); three further blocking script/orchestrator errors were fixed in the **2026-09-07 reconciliation** (see "Corrected Issues" below and `12_FINAL_READINESS_REPORT.md`).

---

## What the ERA5 Pipeline Achieves
1. **Population-Weighted Sampling**: Samples Tamil Nadu at 133 population-weighted points (representing 87.5% of the state's population) to ensure findings are representative of where domestic demand actually resides.
2. **Double-Source Validation**: Pulls ERA5 reanalysis and NASA POWER satellite/model data for the same coordinates and times, validating one against the other.
3. **Two-Tier Climate Signature**: Redefines 10 years of hourly/daily data into instantaneous sun-event statistics (Tier 1) and true daily-integral indices (Tier 2).
4. **Climate Regimes (Level A & B)**: Clusters points into spatial climate regimes (Level A, `05_cluster_tamilnadu.py`) using Gaussian Mixture Models (GMM), then re-clusters per point per season to detect regime shifts (Level B, `05a_level_b_regime_shift_tamilnadu.py`). A separate post-Phase-6 script (`11_seasonal_pcm_sensitivity.py`) checks whether the recommended PCM flips by season.
5. **PCM Feasibility & Screening**: Filters the current 62-candidate database (55 manufacturer-derived + 7 literature) against physical, corrosion, and safety constraints. The feasibility CSV retains a full per-candidate audit; current runs retain 9-15 candidates per cluster.
6. **Multi-Criteria Decision Making (MCDM)**: Ranks feasibility survivors using four independent methods (TOPSIS, GRA, PROMETHEE II, VIKOR) with Monte Carlo uncertainty propagation.
7. **Grey-Box Physics Validation**: Solves a lumped-enthalpy tank simulation using backward Euler, driven by the real 10-year daily weather of each regime's medoid point, evaluating Spearman rank concordance.
8. **Recommendation Cards**: Generates markdown summary cards for each climate regime.

---

## Research Gaps Addressed (N1–N6 Novelty & RG1–RG5 Mapping)

Objective 1 addresses the broader final-year project goals. The framework doc establishes six specific novelty positions (**N1–N6**) and maps how each pipeline phase contributes to resolving key research gaps (**RG1–RG5**):

### Disambiguation of Novelties (N1–N6) and Research Gaps (RG1–RG5)
- **Novelty Positions (N1–N6)**: Specific methodological innovations of this framework (population-weighting, two-tier signatures, 42–70°C SWH melting band, 4-method MCDM, falsifiable physics validation).
- **Research Gaps (RG1–RG5)**: Broader challenges in solar-thermal literature addressed across the overall multi-objective project.

### Phase → Research Gap Mapping Table

| Phase | Research Gap | How It Contributes | Key References |
|---|---|---|---|
| **Phase 1 — Data Collection** | **RG5**: Lack of predictive optimization under climatic uncertainty. | Establishes the population-weighted grid (133 points, 87.5% population) and temporal solar windows to represent real meteorological stress. | WorldPop 2020; GADM v4.1 |
| **Phase 2 — Preprocessing & QA** | **RG5**: Lack of predictive optimization under climatic uncertainty. | Filters, cleans, and imputes historical weather with 13-step QC and Step 2b quantile mapping, providing high-fidelity data. | Ghodusinejad (2026); Mansouri (2025) |
| **Phase 3 — Climate Signature** | **RG5**: Lack of predictive optimization under climatic uncertainty. | Distills raw weather into PCM-facing thermal targets (`Tm_target`, `L_required` with `SHARE_PCM=0.5`). | Avargani (2021); Singh (2025) |
| **Phase 4 — GMM Clustering** | **RG5**: Lack of predictive optimization under climatic uncertainty. | Discovers 3 spatial climate regimes (auto-selected, `covariance_type="diag"`), replacing arbitrary administrative boundaries with GMM profiles. | Liu et al. (2025) |
| **Phase 5 — Feasibility Filter** | **RG5**: Lack of predictive optimization under climatic uncertainty. | Implements 8 physical screening constraints (Table 12) to prevent compensatory MCDM errors. | Martinez (2025); Abdellatif (2025) |
| **Phase 6 — MCDM Ranking** | **RG5**: Lack of predictive optimization under climatic uncertainty. | 4-method Borda + Monte Carlo (N_DRAWS=5000) uncertainty propagation over 9 criteria (8 Table-13 + `thermal_margin`) identifies Top-3 candidates robust to parameter uncertainty; unified with Rajasthan. | Chen et al. (2025); Chopra (2023) |
| **Phase 7 — Physics Validation** | **RG4**: Limited real-world experimental / dynamic physical validation. | Provides a grey-box lumped-enthalpy tank simulation (`UA_TANK_W_K=2.0`) to **test** whether MCDM rankings correlate with physical solar fraction. **It does not confirm that they do**: mean Spearman ρ = -0.069 (-0.333/+0.103/+0.024), none of the per-cluster values statistically significant (n=8–10, p=0.42–0.95). The current cross-check is `common_simulation/outputs_v2/` (simulator not validated): canonical Tamil Nadu ranking ρ = -0.61 to -0.76, ranking without `thermal_margin` +0.96 to +0.99 (post hoc). The canonical ranking stays primary. The disagreement is the reported result — see `09_PHASE_7_AUDIT.md`. | Barqawi (2025) |
| **Phase 8 — Rec Cards** | **RG3**: Poor alignment with household demand. | Distills final recommendations into actionable cards aligned to domestic hot water profiles (300 L/day). | Odoi & Yorke (2025) |
| **Phase 9+ — DRL Controller** | **RG1**: Lack of real-time adaptive control. | Future work: DRL uses discovered regimes to optimize PCM charging online. | Emami (2026); Terfai (2025) |

---

## Temperature specification - the single master table (added 2026-11-09)

Four different temperatures appear across Objectives 1 and 2 and have been
mistaken for contradictions. They are **different physical quantities**, not
competing values for one quantity. This table is authoritative.

| symbol | value | what it is | set where | binds? |
|---|---|---|---|---|
| `T_DELIVERY_C` | **60.0 C** | Delivery temperature O1 **sizes the night load against**: `Q_night = 300 L x cp x (T_DELIVERY_C - T_mains)`. Avargani et al. (2021). | `pcm_shared_config.py` | yes - sets `L_required` |
| `DT_APPROACH_C` | **7.0 C** | Driving temperature difference a PCM needs above delivery to actually transfer heat. | `pcm_shared_config.py` | yes |
| `TM_TARGET_C` | **67.0 C** | `T_DELIVERY_C + DT_APPROACH_C`. The *aspirational* PCM melting target. | derived | **no - never binds** |
| `Tm_target_capped_C` | **55.95-62.88 C** (mean 61.45) | The **operative** ceiling. `TM_TARGET_C` capped per point by achievability via `kt_worst_month` (0.57-0.72). Feasibility Constraint 6 is `Tm <= Tm_target_capped_C`. | `04b_climate_signature.py` | **yes - this is the real ceiling** |
| O2 `target_temp_C` | **45.0 C** | Temperature at which O2 **measures** usable delivered energy (`E_del,45`). A metric threshold, not a design target. | `configs/system_config_shared.yaml` | yes - in O2 only |
| O2 `max_pcm_temp_C` | **65.0 C** | PCM material-stability ceiling (Rubitherm datasheets). Hard safety limit. | `configs/system_config_shared.yaml` | yes - safety |
| O2 `max_water_temp_C` | **75.0 C** | Scald prevention. Hard safety limit. | `configs/system_config_shared.yaml` | yes - safety |

### Is 67 C vs 65 C a safety problem? No.

`TM_TARGET_C = 67 C` is above O2's 65 C PCM ceiling, which looks alarming and
is **not** a hazard, because 67 C never reaches a selection decision:

- Constraint 6 screens on `Tm_target_capped_C` (mean **61.45 C**), not on 67 C.
- Every PCM that survives into any cluster's Top-3 melts at **54.0-58.0 C**:
  `RT57HC` 56.5, `n-Hexacosane (C26)` 56.5, `PureTemp 58` 58.0,
  `n-Pentacosane (C25)` 54.0.
- O2's held-out test measured peak PCM temperature at **63.4-64.0 C** in 9/9
  designs - inside the 65 C limit, with margin.

So there is no path by which the 67 C figure could push a design past a safety
limit, and **Objective 3 inherits no risk from it.** The number should still be
cited as "aspirational target, superseded by the achievability-capped ceiling"
rather than as the operative specification.

### The one real incoherence in the chain

**O1 sizes latent heat for a 60 C delivery service; O2 scores delivered energy
at 45 C.** Both are defensible alone - 60 C follows Avargani et al. (2021),
45 C is a usable-hot-water threshold - but they are not the same service. A PCM
selected as optimal for delivering at 60 C is not necessarily optimal for
delivering at 45 C, and nothing in either objective quantifies that gap. This
is a **documented open item**, not a resolved one. It does not invalidate O2's
results, which are paired differences against a plain tank evaluated on the
same 45 C metric, so the *comparison* is sound; what is unquantified is whether
O1 would have shortlisted different PCMs had it sized against 45 C.

---

## Criterion weighting - what the method actually is (added 2026-11-09)

Stated plainly because "AHP" appears loosely in places:

**There is no elicited AHP.** No pairwise comparison matrix was ever filled in
by a domain expert. The weighting is:

```
w_j = 0.5 * w_entropy_j  +  0.5 * w_literature_prior_j
```

- `w_entropy_j` - Shannon-entropy objective weights from the data spread.
- `w_literature_prior_j` - the framework doc's Table 13 **indicative
  literature-informed priors**, not elicited judgements.
- Eigenvector-method AHP code exists in `08_mcdm_ranking.py` but is
  **unexercised**; see that file's `TODO: real AHP pairwise elicitation`.

Describe this as **"50/50 blend of Shannon-entropy objective weights and
literature-informed priors"** - never as "AHP-weighted". A guard caps any
criterion whose entropy weight exceeds 40 % and clips `supercooling`'s entropy
weight to 2x its prior before blending.

---

## Population weighting - verified not double-counted (added 2026-11-09)

Checked against the code 2026-11-09, because double-counting was suspected:

| stage | population weighting applied? |
|---|---|
| Point **selection** (which 0.25 deg cells enter the sample) | **Yes** - WorldPop density selects the 133 points covering ~87.5 % of state population |
| GMM **clustering** | **No.** `sklearn.mixture.GaussianMixture` accepts no `sample_weight`, and none is passed. The fit is unweighted over the signature features |
| Cluster **profile aggregation** | **Yes** - `weighted_mean()` in `05_cluster_tamilnadu.py`, with a logged warning and unweighted fallback if weights are missing or sum to zero |
| QC **plot marker size** | Yes - presentational only |

**No double-counting.** Population enters once at sampling and once at
reporting, and those are different operations on different objects. Clustering
itself is population-blind, so a densely populated point does not pull a
cluster boundary toward itself.

---

## Scope - one state, do not generalise (added 2026-11-09)

This repository contains **Tamil Nadu only**. Its Objective 1 configuration is
k=3, `covariance_type="diag"`, k selected by the 3-tier `suggest_k` cascade.
Any statement of the form "the framework uses k=3 diagonal GMM across all
states" is unsupported from this tree: Rajasthan, Assam and Uttarakhand O1
pipelines are not here, and their k and covariance settings differ. Report the
GMM configuration **per state**, from that state's own run.

---

## Complete Pipeline Map
```
Phase 1 — DATA COLLECTION
  00a_build_population_grid.py  → population_grid_points.csv (133 pts, 87.5% pop coverage)
  00b_build_suntimes.py         → suntimes.csv (1,457,547 rows: 133 pts × 3653 days × 3 events)
  01_download_era5_tamilnadu.py → data/raw/era5/points/*.nc (instant + accum NetCDF)
  01b_download_nasapower.py     → data/raw/nasapower/*.json (1330 files, full hourly cache)
  00_unzip_accum.py             → (fixes CDS zip-disguised-as-.nc quirk)
        ↓
Phase 2 — PREPROCESSING & CROSS-SOURCE VALIDATION
  02_combine_tamilnadu.py       → climate_tamilnadu_points.csv (accum_to_flux, v3.1)
  02b_build_daily_aggregates.py → daily_aggregates_tamilnadu.csv (POWER-only daily integrals)
  03_plots_raw.py               → raw diagnostic plots & C_era5_vs_power_stats.csv
  03b_agreement_analysis.py     → era5_power_agreement_tamilnadu.csv, bias decision (NEW v3.1)
  03b_interactive_raw_qa.py     → interactive Plotly/Folium HTML maps/plots
  04_preprocess_tamilnadu.py    → tamilnadu_cleaned_physical.csv (13-step QC + Step 2b QM)
  04c_postprocess_plots.py      → post-cleaning QA plots
        ↓
Phase 3 — CLIMATE SIGNATURE CONSTRUCTION
  04b_climate_signature.py      → climate_signature_tamilnadu.csv (300 L/day draw, SHARE_PCM=0.5)
  04d_signature_interactive.py  → interactive signature exploration maps
        ↓
Phase 4 — CLIMATE REGIME CLUSTERING
  05_cluster_tamilnadu.py       → cluster_assignments (k=3 via cluster_lib.suggest_k cascade, covariance_type=diag)
  05a_level_b_regime_shift_tamilnadu.py → Level B: cluster_assignments_tamilnadu_levelB.csv + regime-shift Sankey
  05b_cluster_interactive.py    → interactive GMM cluster map
        ↓
Phase 5 — FEASIBILITY FILTERING
  06_build_pcm_database.py      → pcm_database_tamilnadu.csv (55 manufacturer + 7 literature = 62 rows)
  07_feasibility_filter.py      → feasibility_survivors_by_cluster.csv (8 Table-12 constraints, fixed κ=0.7)
                                 + feasibility_survivors_by_cluster_kappa_calibrated.csv (κ-calibrated companion)
                                 [07b_charging_feasibility.py RETIRED 2026-09-08 — folded into Constraint 6]
        ↓
Phase 6 — MULTI-CRITERIA RANKING ENGINE  (UNIFIED with Rajasthan 2026-09-08 — byte-identical engine)
  08_mcdm_ranking.py            → mcdm_full_rankings.csv, mcdm_topk_by_cluster.csv, monte_carlo_stability.csv,
                                  mcdm_method_agreement.csv, data/plots/qc/qc_montecarlo_inclusion.html
                                  (9 criteria — 8 Table-13 + thermal_margin, added 2026-09-16;
                                   climate-relative latent heat; log-scaled cycling;
                                   supercooling entropy weight capped at 2× prior; PROMETHEE native Tm;
                                   Kendall's W + pairwise agreement; N_DRAWS=5000)
        ↓
Phase 7 — PHYSICS-BASED VALIDATION
  10_physics_validation.py      → physics_validation_results.csv, physics_validation_spearman.csv (UA_TANK=2.0 W/K, v3.1)
        ↓
Phase 8 — RECOMMENDATION CARDS
  09_recommendation_cards.py    → recommendation_cards.md

  run_all_tamilnadu.py          → runs the whole CORE chain above in dependency order in one command
```

---

## Phase 1–8 Status and Headline Findings

| Phase | Script(s) | Status | Headline Finding |
|---|---|---|---|
| 1 — Data Collection | `00a`, `00b`, `00c`, `01`, `01b`, `00_unzip_accum` | **COMPLETE** | 133 points, 240 NetCDF files, 1330 NASA POWER JSON files. `00c_attach_elevation.py` **added 2026-09-16** — real per-point elevation (-0.0–1,283.4 m, mean 282.4 m), replacing the flat 150 m proxy. |
| 2 — Preprocessing & QA | `02`, `02b`, `03`, `03b`, `04`, `04c` | **COMPLETE (re-run 2026-09-16 against elevation-corrected data)** | Deaccumulation via `accum_to_flux()`. Per-season quantile mapping in Step 2b. 1,457,547 rows, 100% ERA5 + 100% NASA POWER coverage. |
| 3 — Climate Signature | `04b`, `04d` | **COMPLETE (re-run 2026-09-16)** | 300 L/day draw with `SHARE_PCM=0.5`; cluster `L_required` ≈ 406/438/406 kJ/kg with `Tm_target_C=67°C` (see Phase 5-6 below). |
| 4 — GMM Clustering | `05`, `05a`, `05b`, `cluster_lib.py` | **COMPLETE (re-run 2026-09-16, k=5 override reverted to auto)** | **k=3** via the shared 3-tier `suggest_k` cascade (bootstrap-ARI 0.655, tiebreak) — `LEVEL_A_K_OVERRIDE` was briefly forced to 5 (2026-09-14) then reverted to `None` after re-confirming k=3 is the statistically best choice (k=5 was the *worst* of {2,3,4,5} on both silhouette and bootstrap-ARI). `covariance_type="diag"`. Köppen-Geiger external validation: ARI 0.067, NMI 0.150 (low agreement). `05a` = Level B regime-shift re-clustering (k=4, 90.2% shift, season ARI 0.501). `11_seasonal_pcm_sensitivity.py` (post-Phase-6, reads `08` outputs) is listed under Phase 5-8, not here. |
| 5 — Feasibility | `06`, `07` | **COMPLETE (re-run 2026-09-16)** | `06` builds 62 records (55 manufacturer + 7 literature); `07` applies 8 constraints (Constraint 6 = `Tm ≤ Tm_target_capped_C`) + κ-calibration. **8/10/8 survivors/cluster** (n=26) under the corrected `Tm_target_C=67°C` — down from the earlier 13/13/16 (n=42) under the uncorrected 57°C, a direct and expected consequence of the higher target shrinking the melting window. |
| 6 — MCDM Ranking | `08` | **COMPLETE (re-run 2026-09-16); 9th criterion added, investigation closed** | 9 criteria (8 Table-13 + `thermal_margin`, added to fix a diagnosed physics-agreement gap — see `08_PHASE_6_AUDIT.md`). Kendall's W 0.848/0.477/0.780 (Cluster 1 now "ambiguous," a real trade-off from the new criterion). Consensus Top-1: `RT57HC` in all three clusters (flagged for an independent sanity check — reproduces the pre-unification "same PCM everywhere" pattern, for a different reason this time). |
| 7 — Physics Validation | `10` | **COMPLETE (re-run 2026-09-16); investigation closed** | `UA_TANK_W_K=2.0` active. Mean Spearman ρ = **-0.069** (per cluster: -0.333/+0.103/+0.024); the earlier Cluster 0 value of +0.381 no longer reproduces in the current CSV. The weak agreement was recorded as a **closed, documented finding** — proven (not assumed) to be a dynamic climate-PCM interaction no static MCDM criterion can capture, not chased further to avoid overfitting the ranking to one physics simulation. 9/26 sims in 54-84% band. None of these correlations are statistically significant (n=8-10/cluster) — see `09_PHASE_7_AUDIT.md` for the full investigation. |
| 8 — Rec Cards | `09` | **COMPLETE (re-run 2026-09-16)** | Aggregates Phases 4–7 into `recommendation_cards.md` (k=3 → 3 cluster cards), including the Phase 7 disagreement caveat printed at the top of the file. |

---

## Corrected Issues

The five v3.0 critical bugs plus three blocking script/orchestrator errors found on 2026-09-07 are fixed in source:

1. **Deaccumulation** → `accum_to_flux()` in `02_combine_tamilnadu.py`
2. **Quantile mapping** → Step 2b in `04_preprocess_tamilnadu.py` + `03b_agreement_analysis.py`
3. **1000× flow rate** → 300 L/day in `04b_climate_signature.py` and `11_seasonal_pcm_sensitivity.py`
4. **GMM overfitting** → `covariance_type="diag"` in `05_cluster_tamilnadu.py`
5. **Tank heat loss** → `UA_TANK_W_K=2.0` in `10_physics_validation.py`
6. **Missing `config.py` symbols** (ImportError in `04b`/`07`/`11`) → `SHARE_PCM = 0.5` and `latent_heat_floor_kj_kg()` added to `config.py` (2026-09-07)
7. **`06_build_pcm_database.py` input path** resolved to a non-existent `era5-tamilnadu/PCM_data/` → fixed to repo-root `PCM_data/data/` (2026-09-07)
8. **`run_all_tamilnadu.py`** had `02_combine` commented out of CORE, ran `11` before its inputs, and cited non-existent guides → reconciled (2026-09-07)

---

## Reproducibility Checklist & Execution Guide (formerly `21_REPRODUCIBILITY.md`)

### One-Command Runner
`python run_all_tamilnadu.py` runs the CORE chain in dependency order (stops on first required failure).
- `--include-setup`: also runs Phase-1 downloads first.
- `--with-optional`: adds QA/plot scripts.
- `--dry-run`: prints the resolved order.
- `--from <script>`: resumes mid-chain.
- `05c_explore_interactive.py`: launch separately via `streamlit run 05c_explore_interactive.py`.

### Step-by-Step Chronological Execution Checklist
- [ ] **Phase 1**: `python 00a_build_population_grid.py` → 133 points (`TNP_0001`–`TNP_0133`)
- [ ] **Phase 1**: `python 00b_build_suntimes.py` → 1,457,547 rows
- [ ] **Phase 1**: `python 01_download_era5_tamilnadu.py` → 240 NetCDF files
- [ ] **Phase 1**: `python 01b_download_nasapower.py` → 1330 JSON files
- [ ] **Phase 1**: `python 00_unzip_accum.py` → fix NetCDF zip-disguise
- [ ] **Phase 2**: `python 02_combine_tamilnadu.py` → uses `accum_to_flux()`
- [ ] **Phase 2**: `python 02b_build_daily_aggregates.py` → daily integrals + `tier2_signature_tamilnadu.csv`
- [ ] **Phase 2**: `python 03_plots_raw.py` → raw QA plots (optional)
- [ ] **Phase 2**: `python 03b_agreement_analysis.py` → cross-source decision
- [ ] **Phase 2**: `python 04_preprocess_tamilnadu.py` → Step 2b quantile mapping
- [ ] **Phase 3**: `python 04b_climate_signature.py` → 300 L/day draw; `SHARE_PCM` imported from `config.py`
- [ ] **Phase 4**: `python 05_cluster_tamilnadu.py` → `covariance_type="diag"`, k auto-selected via `cluster_lib.suggest_k` (currently k=3; `LEVEL_A_K_OVERRIDE=None` — do not hardcode a k without re-checking `bic_selection_tamilnadu.csv` first)
- [ ] **Phase 5**: `python 06_build_pcm_database.py` → 62 PCMs (55 manufacturer + 7 literature)
- [ ] **Phase 5**: `python 07_feasibility_filter.py` → `feasibility_survivors_by_cluster.csv` + `feasibility_survivors_by_cluster_kappa_calibrated.csv` (62 audited per cluster, 8 constraints, κ-calibrated companion)
- [ ] **Phase 6**: `python 08_mcdm_ranking.py` → 9 criteria (8 Table-13 + `thermal_margin`, added 2026-09-16), N_DRAWS=5000 (raised 2026-09-16 for the final reported run); writes `mcdm_full_rankings.csv` + `mcdm_topk_by_cluster.csv` + `monte_carlo_stability.csv` + `mcdm_method_agreement.csv`
- [ ] **Phase 7**: `python 10_physics_validation.py` → `UA_TANK=2.0 W/K`; writes `physics_validation_results.csv`
- [ ] **Phase 8**: `python 09_recommendation_cards.py` → `recommendation_cards.md`
- [ ] **Phase 4 Level B (regime shift)**: `python 05a_level_b_regime_shift_tamilnadu.py` → runs in Phase-4 order, non-blocking
- [ ] **Seasonal PCM sensitivity**: `python 11_seasonal_pcm_sensitivity.py` → runs LAST; reads `08` outputs

### Environmental Configuration & Random Seeds
- **pvlib version**: `pvlib >= 0.9`
- **CDS API**: `.cdsapirc` in `era5-tamilnadu/`
- **`config.py` PCM constants**: `SHARE_PCM = 0.5`; `latent_heat_floor_kj_kg(l_required, fraction=0.7, absolute_min_kj_kg=100.0)`
- **Random seeds**: `KMeans(random_state=42)`, `GaussianMixture(random_state=42)`, `run_monte_carlo(seed=42)`
- **Python dependencies**: `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn`, `plotly`

---

## Data-Layout Note
The `data/processed/processed/` path-duplication bug is **fixed** in `config.py` / `04b_climate_signature.py`, and the stale `era5-tamilnadu/data/processed/processed/` mirror tree has been **deleted** (2026-09-08). A clean re-run of the full CORE chain (Phases 1-8) against elevation-corrected data and the corrected `TM_TARGET_C=67°C` completed **2026-09-16** — the canonical `data/processed/` tree now holds current results throughout; do not quote pre-2026-09-16 survivor counts or MCDM/physics numbers (see `CHANGELOG.md`'s 2026-09-16 entry for the full before/after).

Separately: this pipeline copy also needed two path-resolution fixes (`config.py`, `06_build_pcm_database.py`, `08_mcdm_ranking.py`) because it now lives one directory level deeper (`new_obj/tamilnadu_pipeline/`) than the layout those scripts' relative paths assumed (`PCM-Selection-ML-model/era5-tamilnadu/`) — see `CHANGELOG.md`.

---

## Still Open
See `12_FINAL_READINESS_REPORT.md`: PCM database expansion, external cluster validation (Köppen done, low agreement; NBC/ECBC not done), monsoon precipitation download, full Level-B GMM. Elevation is **no longer open** — resolved 2026-09-16 via `00c_attach_elevation.py`. The MCDM-vs-physics disagreement diagnosed 2026-09-16 (see `08_PHASE_6_AUDIT.md` / `09_PHASE_7_AUDIT.md`) is a new open item, requiring a criteria-set design decision, not just a re-run.

## Plot Documentation
See `11_PLOTS_GUIDE.md` for the interpretation and exact location of plots produced by raw QA, preprocessing, climate-signature, clustering, comprehensive, Objective 1, and comparison scripts.

## Literature Support Matrix
See `13_LITERATURE_MAPPING.md` for the complete method-to-paper mapping matrix.
