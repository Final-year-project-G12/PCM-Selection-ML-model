# 05 — Phase 3 Audit: Climate Signature Construction

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Rajasthan:** K = 3 stands under one common rule (spatial-block ARI 0.62). 1 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 2 of 3 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
<!-- /o1-review -->

> **Superseded (2026-12-24):** `04b_climate_signature.py` reads `data/preprocessed/rajasthan_cleaned_physical.csv`. Cluster-level `L_required` is now 438 / 427 / 443 kJ/kg and `Tm_target_capped_C` 55.47 / 61.06 / 59.19 °C. Legacy Borda-vs-simulation rho is -0.200 / -0.168 / +0.569. See `docs/rajasthan/00_MASTER_OVERVIEW.md`, "Corrections applied 2026-11-10", and the CSVs in `era5-rajasthan/data/processed/`. The current ranking cross-check is `common_simulation/run_v2.py` (`outputs_v2/RESULTS.md`); the simulator is not validated against experiment.

Scripts: `signature_lib.py`, `04b_climate_signature.py`.

**Unified with Tamil Nadu (2026-09-08).** `signature_lib.py` is now also
present, unchanged, in `era5-tamilnadu/`, and Tamil Nadu's `04b` is a
state-parameterised mirror of this one — same Tier-1 code, same curated
column list, same five sun-event interaction terms, same 8-column PCA block,
same derived-quantity formulas. `climate_signature_rajasthan.csv` and
`climate_signature_tamilnadu.csv` are verified to have the identical
88-column schema (names, order, dtypes). The Phase 2/3 numeric design basis
(`SHARE_PCM`, `ASSUMED_PCM_MASS_KG`, `T_DELIVERY_C`, `DT_APPROACH_C`,
`TM_TARGET_C`, `COVERAGE_TARGET`, `MAX_MATCH_HOURS`, `PCA_N_COMPONENTS`) now
lives once in `PCM-Selection-ML-model/pcm_shared_config.py` and is
re-exported by each state's `config.py`. The read-only
`04f_signature_interactive.py` explorer was deleted in the same pass
(non-core, no downstream dependents).

## Purpose

Reduce each point's 10-year climate record to one compact "climate signature" vector suitable for
clustering and for deriving PCM performance targets. The framework doc's own design principle
(§6.1, quoted): *"Every index must answer the question 'which PCM property does this constrain, and
by what physical mechanism?'. If that sentence cannot be completed, the index is removed."*

## Inputs

**Corrected 2026-08-11**: `climate_rajasthan_points_CLEAN.csv` (Phase 2.5's output —
`03b_quality_check_rajasthan.py`'s Hampel-filtered/imputed clean file, NOT `02_combine_rajasthan.py`'s
raw output directly, since 2026-08-11 — see `04_PHASE_2_AUDIT.md` Part B and its A.13 Dependencies
section), `daily_aggregates_rajasthan{,_summary}.csv`, `suntimes.csv`,
`population_grid_points.csv` (Phases 1–2/2.5).

## Processing — Tier 1 (sun-event statistics, `signature_lib.build_tier1_signature()`)

Shared between this script's Level-A (whole-year) call and `05_cluster_rajasthan.py`'s Level-B
(per-season) call — one implementation, two `group_keys`. Produces, per group:
`T_sunrise_mean/p05`, `T_noon_mean`, `T_sunset_mean/p95`, `diurnal_gradient` (noon−sunrise, an
acknowledged *underestimate* of true DTR since peak air temp lags solar noon by 2–3h — this is why
Tier 2's `DTR_true` exists as a companion), `kt_noon_mean/std`, `GHI_noon_mean`, `GHI_sunset_mean`,
`RH_sunrise_mean`, `wind_noon_mean/sunset_mean`, `HSI_sunrise`, `Ta_mean/p95/p05` (daily-collapsed
first, then aggregated), `daylength_mean`, `daylength_amplitude` (half the seasonal swing, standard
oscillation-amplitude convention).

**`HSI_sunrise` is literally Thom's (1959) Discomfort Index / Temperature-Humidity Index**, not a
bespoke "humidity stress index":
```
HSI_sunrise = T_sunrise_mean − 0.55·(1 − RH_sunrise_mean/100)·(T_sunrise_mean − 14.5)
```
Cited in-code to Thom, E.C., "The Discomfort Index," *Weatherwise* 12(2), 1959. The
`compute_hsi_sunrise` docstring in `signature_lib.py` was updated 2026-09-08 to call this
**"Thom's (1959) Discomfort Index (HSI)"** (matching Tamil Nadu's clearer framing) — a
citation/naming fix only, the formula is unchanged. Cite it as Thom's Discomfort Index in any
write-up, not as an original derivation; the `HSI_sunrise` column name is kept for continuity.

## Processing — Tier 2 (daily-integral join)

Left-joined from `daily_aggregates_rajasthan_summary.csv`: `GHI_daily_kWh, SAI, kt_daily_mean/std,
cloudy_frac, CCI, HDD18, CDD24, DTR_true, seasonality, monsoon_index`.

## Processing — derived PCM-facing quantities

**`Tm_target_C = T_delivery + ΔT_approach = 60 + 7 = 67.0°C`**, constant across all 320 points by
design (indirect-system assumption; ΔT_approach is the midpoint of the doc's stated 5–8 K
heat-exchanger approach range). **T_delivery corrected 50→60°C on 2026-09-13** — see "Delivery
temperature corrected to match Avargani (2026-09-13)" below for why.

**`Tm_target_capped_C`** — the per-point regime-adjusted upper bound, capturing "Tm must lie below
the collector delivery temperature achievable on a poor-insolation period":
```
kt_worst_month = min over 12 calendar months of (mean kt_daily for that month, pooled 2016-2025)
kt_ratio = clip(kt_worst_month / kt_daily_mean, upper=1.0)
Tm_target_capped_C = min(67.0, Ta_mean + kt_ratio·(67.0 − Ta_mean))
```
**This formula was revised on 2026-08-11**, replacing an original `kt_p05` (5th-percentile single
*day*) basis with `kt_worst_month` (lowest of 12 calendar-month *means*), after the single-day basis
was checked against independent field evidence (Nahar 2003, tested at Jodhpur — inside this state's
arid-west cluster — reporting 100 L delivered at average 50–70°C across the year) and found to
produce implausibly low caps (40.8–49.5°C, at/below the low end of what a real Jodhpur system
delivered even in its weakest season). The `kt_p05`-based value is retained as
`Tm_target_capped_C_p05day` for audit/comparison only — **no downstream script reads it.** The
worst-month basis is anchored to Durin et al. (2018), "'Worst Month' and 'Critical Period' Methods
for the Sizing of Solar Irrigation Systems" — a genuine, appropriately-applied sizing-methodology
citation for this kind of cap.

**`L_required_kJ_per_kg`** — the latent-heat floor:
```
T_mains_est_C = Ta_mean − 2.0          [documented as NOT a published correlation — see below]
Q_night_kJ = 300.0 · 4.186 · (60.0 − T_mains_est_C)     [Avargani et al. 2021: 300 L @ 60±2°C, 7h]
L_required_kJ_per_kg = Q_night_kJ / 50.0                [ASSUMED_PCM_MASS_KG = 50 kg placeholder]
```
(Shown here already corrected — see "Delivery temperature corrected to match Avargani (2026-09-13)"
below; this box used `50.0` in place of `60.0` before that fix, i.e. it computed Q_night at a
delivery temperature Avargani's own paper never validated the cited 300 L/7h figure at.)
This formula was itself corrected in-place: an earlier version fed a **60 L/min sustained rate for
7 hours** (25,200 L total) into the same formula — traced to a units confusion where Avargani et
al.'s cited figure ("300 L of hot water at 60±2°C for 7 h of operation") is a **total volume over
the discharge window**, not a per-minute rate; the corrected code uses the literal 300 L total. The
script's own docstring is explicit that **`L_required` is a ceiling, not an achievability bar** — it
assumes the PCM bed alone supplies the entire load with zero contribution from tank sensible heat or
overlapping collector charge, an assumption that does not hold even in Avargani's own experimental
rig — and flags forward, correctly, that Phase 5's fixed κ=0.7 latent-heat constraint will zero out
every candidate given this ceiling (confirmed true — see `07_PHASE_5_AUDIT.md`).

**✅ VALIDATED (2026-08-31 re-run complete):** The all-latent assumption was corrected to use
SHARE_PCM=0.5 (literature-anchored). Avargani et al.'s 300 L benchmark is delivered by a combined
PCM-tank architecture; literature on combined sensible-latent SWH reports PCM contributing 40–78%
of total delivery (Zhao 2022, Huang 2020, Abdelsalam 2020, Kowhitney 2021). The corrected formula:
```
L_required = (SHARE_PCM * Q_night) / ASSUMED_PCM_MASS_KG    [SHARE_PCM = 0.5, literature-anchored]
```
**Validation results (2026-08-31 re-run):**
- L_required halved: 608–641 kJ/kg (old all-latent) → 285–344 kJ/kg (new, literature-anchored)
- Output message: "L_required_kJ_per_kg  : 285 - 344 kJ/kg  (literature-anchored, PCM 50% of total night delivery, with tank sensible heat + concurrent charging supplying the rest)"
- Clustering stability: bootstrap-ARI improved from 0.8137 to 0.8272 (robust to methodology change)
- Downstream impact: Phase 5 κ-calibrated survivors increased from 20 to 39 candidates (9/14/16 per cluster)

**✅ Delivery temperature corrected to match Avargani (2026-09-13, re-run complete):** `T_DELIVERY_C`
was `50.0°C` in every formula above, but Avargani et al. (2021)'s cited 300 L/7h night-discharge
capability is specifically validated **at 60±2°C delivery** (their Fig. 5/10 show the deliverable
volume/duration shrinking at other target temperatures) — using it at 50°C silently borrowed a
number the cited paper never validated at that temperature. Corrected in `pcm_shared_config.py`
(shared by every state pipeline that imports it — currently Rajasthan and Tamil Nadu) so
`T_DELIVERY_C = 60.0`, matching what Avargani actually tested.
```
TM_TARGET_C = T_DELIVERY_C + DT_APPROACH_C   [57.0 -> 67.0 C]
Q_night_kJ  = 300.0 * 4.186 * (60.0 - T_mains_est_C)   [was (50.0 - T_mains_est_C)]
```
**Validation results (2026-09-13 re-run):**
- `Tm_target_C`: 57.0 → **67.0°C** (constant, all 320 points)
- `Tm_target_capped_C`: 45.5–56.9°C (old, `kt_p05`-basis reference only) → **53.2–64.5°C** (worst-month
  basis, all 320/320 points now below the raised base target — previously many points sat at or
  above it)
- `L_required_kJ_per_kg`: 285–344 kJ/kg → **410–469 kJ/kg** (higher T_delivery raises Q_night, so
  the SHARE_PCM=0.5 floor rises with it — same formula, larger ceiling)
- Downstream impact (Phase 5): the fixed κ=0.7 diagnostic run now yields **0 survivors in all 3
  clusters** (was non-zero pre-fix) — `excluded_c3_latent_heat=62` in every cluster confirms the
  raised `L_required` ceiling is again the sole cause, not a melting-window issue. The
  κ-calibrated companion pass still recovers a usable pool: cluster 0 lands at κ=0.0 with only
  4 survivors (`status=insufficient_even_at_kappa_0` — flagged, not silently accepted), clusters 1
  and 2 land in-band at κ=0.5 (8 survivors) and κ=0.3 (11 survivors) respectively. See
  `07_PHASE_5_AUDIT.md` for the full breakdown.
- Physics validation (Phase 7): calibration medoid solar fractions shifted down (~58–60% vs. the
  pre-fix ~64–66%, still inside the 54–84% benchmark band) since the simulator now targets a
  harder-to-hit 60°C delivery threshold. Per-cluster Spearman rho (MCDM rank vs. simulated
  solar-fraction rank) moved to 0.105 / -0.095 / -0.091 (cluster 0/1/2) — still NEGATIVE-band per
  the existing interpretation convention; cluster 0's reading is on an n=4 undersized pool and
  should be read with that caveat. See `physics_validation_summary_rajasthan.txt`.

## The five interaction terms (exact, with in-code physical justification)

```
int_GHI_x_ktstd              = GHI_daily_kWh × kt_daily_std            (erratic-but-large resource)
int_DTR_x_cloudyfrac         = DTR_true × cloudy_frac                  (cycling stress under intermittency)
int_RH_x_TsunriseMinusTm     = RH_sunrise_mean × (T_sunrise_mean − Tm_target_C)   (condensation risk)
int_wind_x_TsunsetMinusTdelivery = wind_sunset_mean × (T_sunset_mean − T_delivery) (evening convective loss)
int_CCI_x_1minusSAI           = CCI × (1 − SAI)                        (combined autonomy requirement)
```

## PCA block

`PCA_BLOCK = [Ta_mean, Ta_p95, Ta_p05, T_sunrise_mean, T_noon_mean, HDD18, CDD24, elevation_m]` (8
columns). The stale "temperature/*pressure* block" label (there is no pressure variable in the list)
was corrected to **"temperature/elevation block"** in the code 2026-09-08. `StandardScaler` →
`PCA(n_components=PCA_N_COMPONENTS, random_state=42)` — **component count is now PINNED to 4**
(`pcm_shared_config.PCA_N_COMPONENTS`), not a data-determined `n_components=0.95` threshold, so
`climate_signature_rajasthan.csv` and `climate_signature_tamilnadu.csv` carry the same `PC1..PC4`
columns and `05_cluster_regions.py` can concatenate them. 4 was Rajasthan's own 95%-variance count
(cumulative variance retained ≈ 0.967), so this leaves Rajasthan's PC columns numerically unchanged.
Loadings and explained-variance ratio are printed for interpretation, not silently discarded.

**Elevation is a resolved design ambiguity, not excluded**: the brief's "STATIC ATTRIBUTES...NOT
included in the clustering feature matrix" instruction and its "elevation_m" PCA-block membership
initially read as contradictory; the code's own resolution (documented as "Correction 2") is that
elevation's *raw* value is reporting-only, but it *does* feed the PCA block, and the resulting PC*_z
scores (which subsume it) are what actually enters the clustering matrix.

## Standardization

`NON_CLUSTERING_COLS` explicitly excludes `lat, lon, population, weight, T_mains_est_C, kt_p05,
kt_worst_month, Tm_target_capped_C_p05day, tm_target_capped_flag`, plus the raw PCA-block columns
(replaced by `PC1..PC4`). Everything else — including `Tm_target_C`, `Tm_target_capped_C`,
`L_required_kJ_per_kg`, and all 5 interaction terms — is z-scored. Verified directly against the
actual output CSV header: no `lat_z`/`lon_z` exist, confirming the exclusion claim in data, not just
in code.

## Literature support

Thom (1959) THI — direct, correctly attributable citation for `HSI_sunrise`. Avargani et al. (2021),
*J. Energy Storage* — direct citation for the 300 L/60±2°C/7h night-discharge basis. Durin et al.
(2018) — direct citation for the worst-month sizing method. Nahar (2003) — cited as field-evidence
justification for the `kt_worst_month` correction, present in `.claude/references.md` as a bare
citation note (not a full BibTeX entry — worth completing before a formal write-up).
`T_mains_est_C = Ta_mean − 2.0` is **explicitly documented in-code as not derived from any published
correlation** — kept only for cross-state consistency with an identically-unsourced Tamil Nadu
precedent. This is a genuine literature gap, not a citation the audit failed to find: **a real
ground-temperature lag correlation (e.g., Kusuda & Achenbach-style annual-lag models) should be
substituted before this number is presented as anything more than a placeholder.**

## Climate Signature Feature-to-PCM-Property Mapping

**Design principle:** Every feature in the signature must answer "which PCM property does this
constrain, and by what physical mechanism?" If that sentence cannot be completed, the feature is
removed.

| Feature Group | Represents | PCM Constraint | Target Property |
|---|---|---|---|
| `T_sunrise_mean, RH_sunrise_mean` + `HSI_sunrise` | Pre-dawn condensation risk at storage surface | Corrosion resistance req. | Feeds Phase 5 corrosion veto |
| `T_noon_mean, GHI_noon_mean, kt_noon/std` | Charging-window heat availability & reliability | Melting-window achievability, charging feasibility | `Tm_target_capped_C` (Phase 5 constraint 6) |
| `T_sunset_mean, wind_sunset_mean` | Evening heat-loss potential during discharge onset | Discharge-window thermal-loss sensitivity | `int_wind_x_TsunsetMinusTdelivery` interaction term |
| `diurnal_gradient, DTR_true` | Daily thermal swing magnitude (Tier 1 underestimates true swing, Tier 2 captures real) | Cycling stress on PCM | `int_DTR_x_cloudyfrac` + Phase 5 constraint 4 (cycles≥300) |
| `GHI_daily_kWh, kt_daily_mean/std, SAI, CCI` | Total charging energy & day-to-day reliability | Latent-heat sizing & autonomy req. | `L_required_kJ_per_kg` + `int_CCI_x_1minusSAI` interaction |
| `HDD18, CDD24` | Seasonal thermal-load context (degree-days, base 18°C/24°C) | Indirect: feeds PCA temperature block, informs regime characterization | Phase 4 clustering |
| `cloudy_frac, seasonality, monsoon_index` | Charging intermittency & seasonal variability | Cycling stress under intermittent charging | `int_DTR_x_cloudyfrac` + `int_GHI_x_ktstd` interactions |
| `elevation_m` (PCA block only, not standalone) | Atmospheric/airmass context | Already baked into pvlib solar-geometry upstream | Indirectly informs regime separation via PC*_z scores |
| `daylength_mean, daylength_amplitude` | Seasonal charging-window-length variation | Charging duration context | **Level-B ablation candidate** — flagged as possibly climatically-tautological (daylength is deterministic-by-construction from latitude/day-of-year, not a weather outcome) |

**Why Tier 2 (daily integrals) exists alongside Tier 1 (sun-event instantaneous):**
Tier 1 samples at 3 points/day but systematically underestimates true diurnal range (`diurnal_gradient`
vs. `DTR_true`). Tier 2 (full-hourly NASA POWER integration) captures accurate daily energy totals
and variability but cannot be computed from ERA5 alone within this pipeline's scope (would require
24h/day ERA5 request, explicitly out of scope). Keeping both, rather than picking one, is the
correct choice given each one's distinct blind spot.

**Two-tier design as consistent with Objective 1's novelty claim (N2):**
A one-tier signature would miss either the charging-window detail (Tier 1 only) or the true daily
energy perspective (Tier 2 only). The two-tier approach is the framework doc's own specified design
(§6.2) and is now explicitly justified in-code and documented, supporting the claim that this
climate signature is an advance over single-temperature proxies.

## Validation

Correlation heatmap + `|r|>0.9` flagging on the final (pre-standardization, post-PCA-block-removal)
feature set — printed only, not persisted, not auto-acted-upon. No flagged pairs are reported as
"already handled by PCA" without independent verification; the check explicitly distinguishes new
collinearity from PCA-absorbed collinearity.

**Note on PCA scope:** Only the temperature/elevation block undergoes PCA (deliberately excluding
solar-variability, humidity, and cycling-relevant indices, which carry the actual discriminating
signal for regime separation). This is a correctly-scoped dimensionality reduction: it removes
*within-block* redundancy specifically without compressing away the features that actually separate
the clusters. As of 2026-09-08 the retained component count is fixed at 4 (`PCA_N_COMPONENTS`) for
cross-state schema parity rather than chosen per-run by a variance threshold — see the PCA block
section above.

## Outputs

`data/processed/climate_signature_rajasthan.csv` — **320 rows × 88 columns** (87 as counted by the
script, which carries `point_id` as the index). Schema name/order/dtype-identical to
`climate_signature_tamilnadu.csv` (133 rows × 88 columns). Plus `outputs/
signature_distributions_rajasthan.html` (histogram of every clustering-input column across all 320
points — a bimodal column here previews a possible Level-A cluster split on that feature alone) and
`outputs/signature_point_map_rajasthan.html` (geographic view of `GHI_daily_kWh` and `monsoon_index`)
— both pure visualization of data this script already computes, in addition to the pre-existing
`outputs/signature_correlation_heatmap_rajasthan.html`. Correlation `|r| > 0.9` flags on the final
feature set: **37 pairs** (vs. 16 for Tamil Nadu), printed only, not auto-acted-upon.

## Dependencies

Requires Phase 2's `climate_rajasthan_points.csv` and `daily_aggregates_rajasthan_summary.csv`.
Feeds Phase 4 (clustering) and Phase 5 (feasibility targets `Tm_target_C`, `Tm_target_capped_C`,
`L_required_kJ_per_kg`).

## Problems / risks

- **Dangling citation**: the module docstring references
  `Objective1_Section5_Methodology_Update.docx` for the draw-rate correction provenance, and
  **explicitly self-flags that this file was not found in the project tree** — a real, honestly-logged
  gap, not a fabricated citation. Resolve before final write-up (either locate the file or update the
  in-code pointer).
- **RESOLVED — "forward-dated docstring" concern.** A previous version of this audit flagged
  "Correction 5" (the `kt_worst_month` fix)'s 2026-08-11 date as a likely clock/environment artifact.
  It is not: 2026-08-11 is a real date with many independently-verified, mutually-consistent same-day
  fixes across this codebase (the GMM canonical-relabeling fix, `provenance_lib.py`, `physics_lib.py`'s
  two solver bugs — see `00_MASTER_OVERVIEW.md` "Current known issues"). This fix is settled history.
- **`T_mains_est_C` is unsourced** — flagged above; this feeds directly into `L_required_kJ_per_kg`,
  which is the constraint that currently zeros out the entire feasibility filter (Phase 5), so this
  is not a low-priority gap.
- **`monsoon_index` proxy status is a structural, not incidental, limitation** — confirmed
  unconditionally true (PRECTOTCORR never downloaded), correctly self-flagged in a printed warning,
  but should be stated as a limitation in any methodology write-up that reports `monsoon_index`.

## Visualization script (`04f_signature_interactive.py`) — DELETED 2026-09-08

The read-only interactive (Folium + Plotly) explorer for
`climate_signature_rajasthan.csv` was deleted alongside its Tamil Nadu twin
`04d_signature_interactive.py` — non-core, no downstream dependents, consistent with the earlier
decision to drop plotting scripts from the core chain. Its entry was removed from
`run_all_rajasthan.py`'s `OPTIONAL_SCRIPTS`. The static signature QC HTML
(`outputs/signature_*_rajasthan.html`) is still emitted by `04b_climate_signature.py` itself — see
Outputs above.

## Status

**COMPLETE — with two open citation gaps** (dangling methodology-update reference, unsourced
T_mains lag correlation) that should be resolved before this phase's derived quantities
(`Tm_target_capped_C`, `L_required_kJ_per_kg`) are presented as fully literature-grounded.
