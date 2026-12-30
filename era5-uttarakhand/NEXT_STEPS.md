# Objective 1 — Sprint Plan (Uttarakhand Only)

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Uttarakhand current results](../docs/uttarakhand/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline. Uttarakhand's features and regimes were also rebuilt.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - The "AHP" priors are fixed weights set by the project. No pairwise matrix was elicited and no consistency ratio exists, so the scheme is not AHP.
<!-- /o1-review -->

> **Superseded (2026-12-24):** dated sprint tracker. Since then: 4 recommendation cards (not 5); the seasonal check shows 0/16 flips (not 8/20); the Phase 7 rank check is replaced by `common_simulation/outputs_v2/RESULTS.md`.

Scope decision for this sprint: **finish Objective 1 on Uttarakhand alone.**
Cross-state clustering (the original 4-state plan v3.0 design) is real
future work, already documented and state-parameterised, but it is not
required to defend Objective 1 as a working framework. Don't spend time
trying to onboard another state's data yet.

## Where things actually stand

**Update (2026-09): all 8 phases below are done and verified**, including
a full rerun after fixing two correctness bugs (flat elevation proxy, and
an ERA5 GHI/longwave/precipitation deaccumulation bug that deflated GHI
~10x — see the elevation and GHI notes near the end of this doc). The
table below is kept for phase-by-phase context, not as an open TODO list.

| Phase | What's needed | Status |
|---|---|---|
| 1. Data Collection | ERA5 + NASA POWER, 45 population-weighted Uttarakhand points, 3 sun-events/day, 10 years | **Done.** Points confirmed (`00a_build_population_grid.py`, ~87.5% population coverage); `02_combine_uttarakhand.py` produces `climate_uttarakhand_points.csv` (493,155 rows, 100% ERA5/POWER coverage). |
| 2. Preprocessing & QC | 13-step sequence + Tier-2 daily-integral repair | **Done.** `02b_build_daily_aggregates.py` confirmed (45/45 points, 164,385 point-days). `04_preprocess_uttarakhand.py` run — `qc_report.txt` ends 5/5 checks PASS, 489,105 rows, 0 NaN/duplicates. |
| 3. Climate Signature | 2-tier ~18-index vector per point, Tm_target/L_required, PCA, standardization | **Done.** `04b_climate_signature.py` run (Tier1+Tier2 merge, 45/45 Tier-2 coverage). PCA: 2 components, 90.7%/6.8% variance, `elevation_m` loads a balanced ~0.37 on PC1. |
| 4. Climate Regime Clustering | GMM, BIC-selected K, silhouette sanity | **Done.** `05_cluster_uttarakhand.py` run, **K=4**, auto-selected since 2026-12 by a rank-sum vote (re-chosen from 5 in 2026-10: best silhouette/Calinski-Harabasz of K=2..10, second-best Davies-Bouldin, most stable across seeds and subsamples; K=5 was worse on all three), silhouette=0.362 (in the expected 0.15-0.40 band for 45 points — see `README_PREPROCESSING.md` for why higher isn't better here). Cluster sizes: 10/23/9/3, ordered warm plains → high Himalaya. |
| 5. Feasibility Filtering | Hard-filter PCM database per cluster | **Done.** `06_build_pcm_database.py` (55 candidates: 31 manufacturer + 24 literature) + `07_feasibility_filter.py` — all 4 clusters HIGH survivor count (29/29/29/30). |
| 6. Multi-Criteria Ranking | TOPSIS + GRA minimum, entropy+AHP weights, Gaussian Tm fitness transform, Borda consensus | **Done.** `08_mcdm_ranking.py` run — Kendall's W 0.78-0.84 per cluster. After the 2026-09 bug-fix round below, the high-elevation cluster genuinely differentiates: Cluster 3's regime-capped Tm_target (55.2C) makes PureTemp 53 its consensus #1, not PureTemp 58 (the pick in Clusters 0-2; Clusters 0 and 1 rank identically) — the earlier "same PCM everywhere" was a real bug (07b's regime cap), not a finding. |
| 7. Physics-Based Validation | Grey-box lumped enthalpy tank model, Spearman rho vs. MCDM rank | **Done, but see the RESOLVED note below — the "92% in benchmark band" figure was itself a bug artifact and is no longer accurate.** Current, bug-fixed result: 0% of simulations land in the published 54-84% solar-fraction band (actual: ~15-19% across clusters). |
| 8. Explanation & Output | Recommendation card per cluster | **Done.** `09_recommendation_cards.py` run — `recommendation_cards.md`, 5 cluster cards. |

---

## Suggested order of operations

### Step 1 — confirm Phase 2 and 3 are actually clean
1. `python 02b_build_daily_aggregates.py` — **already confirmed run**, safe to
   re-run (always overwrites fresh, doesn't resume).
2. `python 03_plots_raw.py` — confirm noon still peaks GHI (plot B) and
   ERA5-vs-POWER agreement (plot C) looks sane before trusting anything
   downstream.
3. `python 04_preprocess_uttarakhand.py` — Phase 2. Check `qc_report.txt`
   ends with all checks PASS. With only 45 points, pay particular
   attention to how many rows step 4's zone-median imputation fallback
   actually had to use — with fewer points, each spatial "zone" is
   coarser than it would be for a bigger state.
4. `python 04c_postprocess_plots.py` — confirm cleaning didn't flatten
   the seasonal GHI shape (plot E) and residual missing % is ~0 (plot A).

### Step 2 — Phase 3 + Phase 4 + PCM database (parallel if you have a teammate)
5. `python 04b_climate_signature.py` — Phase 3, merges Tier1+Tier2. Check
   `pca_loadings.csv` reads sensibly (should look like "heat"/"humidity"
   components) and `signature_distributions.png` doesn't show anything
   degenerate. `elevation_m` weight was already checked and resolved (see
   the elevation note near the end of this doc and in
   `README_PREPROCESSING.md`) — real per-point elevation now feeds this,
   not a proxy.
6. `python 05_cluster_uttarakhand.py` — Phase 4. K is picked
   automatically: among K values whose silhouette lands in the 0.15-0.40
   band (not higher — see the script's own comments on why; with only 45
   points a high silhouette is *more* likely to mean an over-simple
   signature than a genuinely crisp regime split), the lowest rank-sum over
   silhouette / Davies-Bouldin / Calinski-Harabasz wins. Check
   `k_vote_uttarakhand.csv`; force a K with `--k N` or `K_OVERRIDE`.
7. In parallel: build/extend the PCM property database. Target the
   **42-70 C melting band** (this is the v3.0-corrected band, derived
   from the corrected Tm_target rule — not a state-specific number, it
   applies the same way here as anywhere). Pull directly from whatever's
   already in your `Sources/` folder — the same literature base the
   Tamil Nadu build used (Rubitherm RT-series, PLUSS OM-series, fatty
   acids/eutectics, salt hydrates) is general PCM materials research, not
   region-specific, so it carries over directly. One thing that *does*
   differ from the Tamil Nadu version: expect the corrosion veto to bite
   for high-monsoon-humidity Uttarakhand clusters (Terai/valley points
   during Jun-Sep) rather than the coastal-salinity framing that applied
   to Tamil Nadu's coastal points — same veto, different physical
   mechanism, worth noting in text.

### Step 3 — Phase 5 + Phase 6 core
8. Feasibility filter: for each cluster's `Tm_target`/`L_required` from
   `cluster_profiles_uttarakhand.csv`, apply the hard filters (melting
   window `[Tm_target-5, Tm_target+8]`, absolute 42-70C band, latent heat
   >= 0.7x L_required, corrosion veto if HSI above that cluster's 75th
   percentile, supercooling veto >8K, safety exclusion). Report survivor
   counts per cluster. With fewer, more elevation-differentiated clusters
   than a 133-point state, don't be surprised if per-cluster survivor
   counts are on the lower end — relax the window by 2K if under 5.
9. Implement the **Gaussian Tm fitness transform** before anything else
   touches melting temperature:
   `f_Tm = exp(-(Tm - Tm_target)^2 / (2*sigma^2))`, sigma ~4K. This is
   the step every PCM-MCDM paper gets wrong if skipped — do it first.
10. Implement TOPSIS and GRA (minimum viable pair). Entropy weights
    computed per cluster from that cluster's own filtered matrix; blend
    0.5/0.5 with AHP priors if you can get time with your guide,
    otherwise use entropy-only (lambda=1) and say so.
11. Add PROMETHEE II if time remains — it's the method that handles the
    target-based Tm criterion most naturally and is worth having as a
    second independent method even if you drop VIKOR/CoCoSo.

### Step 4 — aggregation, minimal validation, writeup
12. Aggregate to consensus Top-3 per cluster via Borda count; report
    Kendall's W across your 2-3 methods per cluster (low W is itself a
    valid, reportable finding — it means that regime's PCM choice is
    genuinely ambiguous, and with fewer points per cluster here than in a
    bigger state, this is a real possibility worth watching for).
13. If time allows: a **minimal** physics check — one grey-box lumped
    PCM tank simulation for just the Top-1 PCM in 1-2 clusters, compared
    against published Table-16-style benchmarks (annual solar fraction
    54-84%). A single calibration run per cluster is enough to write
    "consistent with published benchmarks" honestly. If you can't fit
    this in, say explicitly in the paper that physics validation is
    future work — an accepted outcome per the plan doc, not a weakness
    you need to hide.
14. Write the recommendation cards (one per cluster: identity, climate
    signature summary, Tm_target/L_required, survivor count, Top-3 with
    per-method ranks, caveats) — this is your results section.
15. Reproducibility pass: clean rerun of `02b -> 04 -> 04b -> 05 ->`
    your Phase 5/6 scripts, confirm every number you're about to write in
    the paper regenerates.

---

## What to explicitly not do right now

- Don't onboard Rajasthan/Assam/Tamil Nadu data. `05_cluster_regions.py`
  stays untouched and ready for later.
- Don't build the TabTransformer/VAE encoder ablation — it's explicitly
  optional-only in the plan doc and adds nothing to Objective 1's core
  claim.
- **Done**: per-point real elevation (plan v3.0's "Repair 2") — see the
  elevation note near the end of this doc. `elev_proxy` did carry real
  weight, as expected for Uttarakhand's 200m-2500m populated range;
  `00c_attach_elevation.py` now supplies real `elevation_m`, and clusters
  have been regenerated against it.
- Don't run the full 5,000-draw Monte Carlo stability analysis unless
  Phase 5/6 finishes with time spare — a smaller draw count (even 500)
  with the method reported honestly beats skipping it silently, but it
  is genuinely optional.
- Don't try to add PRECTOTCORR to the NASA POWER download and fix
  `monsoon_index` — flag the proxy limitation in text instead, it costs
  no correctness in the ranking (monsoon_index isn't a ranking criterion,
  it's descriptive of the regime).

---

## Files this phase adds to your repo

```
02b_build_daily_aggregates.py    (Phase 2 Repair 1)             — RUN, confirmed done
04c_postprocess_plots.py         (post-clean QA, PNG)
04c_interactive_postprocess_qc.py(post-clean QA, interactive)
03b_interactive_raw_qa.py        (raw QA, interactive)
04d_signature_interactive.py     (Phase 3 explorer, interactive)
05_cluster_uttarakhand.py        (Phase 4, single-state)
05b_cluster_interactive.py       (Phase 4 explorer, interactive)
05c_explore_interactive.py       (Streamlit explorer, raw/processed/comparison)
05d_plots_comprehensive.py       (batch maps/timeseries/stats plots)
04b_climate_signature.py         (Tier1+Tier2 merge)
06_build_pcm_database.py         (Phase 5 prep — PCM database)   — RUN NEXT
07_feasibility_filter.py         (Phase 5 — feasibility filter)  — RUN NEXT
07b_charging_feasibility.py      (optional — regime-dependent Tm cap)
08_mcdm_ranking.py               (Phase 6 — TOPSIS+GRA ranking)  — RUN NEXT
09_recommendation_cards.py       (Phase 8 — results section)     — RUN LAST
README_PREPROCESSING.md          (documents every Phase 2-4 step)
```

Run order for what's left:
```
python 04_preprocess_uttarakhand.py   # if not already confirmed run
python 04c_postprocess_plots.py
python 04b_climate_signature.py
python 05_cluster_uttarakhand.py      # K auto-selected (see k_vote_uttarakhand.csv); --k N to override
python 06_build_pcm_database.py       # edit INPUT_CSV path at the top first
python 07_feasibility_filter.py
python 08_mcdm_ranking.py
python 09_recommendation_cards.py
```

`03_plots_raw.py` and `04_preprocess_uttarakhand.py` are schema-identical
to their Tamil Nadu counterparts — nothing in their logic needed to change
for Uttarakhand, only filenames.

## What's genuinely still open after 06-09 run

- **PCM database is now 55 rows** (31 manufacturer + 24 literature,
  MICE+RF+PMM-imputed to full coverage across 42-70C) — the earlier ~25-row
  count is stale; `06_build_pcm_database.py`'s docstring has the current
  breakdown.
- **Corrosion veto — implemented (2026-09).** `07_feasibility_filter.py`
  now compares each cluster's HSI against the 75th percentile across all
  clusters and vetoes any `corrosion_class="check_manually"` candidate in
  a high-humidity cluster. Currently a documented no-op — all 55 database
  candidates are organic (`low_organic`), so nothing is vetoed with the
  current database — but it will bind automatically once an inorganic
  candidate is added. `NEXT_STEPS.md`'s earlier anticipation that "the
  corrosion veto will bite for high-monsoon-humidity Uttarakhand clusters"
  still can't be realized until the database gains an inorganic row.
- **5th-percentile-day charging feasibility** is still not applied in
  `07` — the cluster profiles don't carry a daily GHI percentile (just the
  mean), which this specific Table-12 filter needs. Documented, not
  silently skipped. `07b_charging_feasibility.py` covers the
  regime-dependent Tm cap piece of Table 12 (a different filter).
- **Physics validation (Phase 7)** is completed in `10_physics_validation.py`. It runs a grey-box lumped-enthalpy simulation across all 4 clusters against Table 16 benchmark ranges (54-84% annual solar fraction). **Result changed materially by the 2026-09 bug-fix round below — see that note.** Current result: 0% of runs fall within the benchmark band (actual solar fraction ~12-20% across clusters; the high-elevation Cluster 3 never meets the delivery target), down from a previously-reported 92% that was itself inflated by the tank-model bug.
  **A sizing inconsistency between Phase 3 and Phase 7 was found and fixed** (also 2026-09, after
  the bug-fix round): `10_physics_validation.py`'s tank/PCM/collector sizing was independently
  literature-cited (Barqawi2025's own "mid-configuration": 150kg tank, 2.5m^2 collector, 28kg PCM)
  rather than matching `04b_climate_signature.py`'s own household sizing (300kg/day draw, 150kg
  PCM) that the MCDM's `L_required` criterion was actually built around. Reconciled: tank mass
  300kg, PCM mass 150kg (via `V_PCM_M3=0.1705` at the database's median solid density), collector
  area 5.0m^2 (scaled by Barqawi2025's own collector-to-tank ratio, not an arbitrary number), draws
  doubled to 2x150kg/day. **Result: solar fraction barely moved** (still 12-19%, still 0% in-band) —
  proportional scaling of the whole system doesn't change a ratio-based metric like solar fraction,
  so this confirms the low result is a genuine climate-vs-design-ratio finding for Uttarakhand, not
  a residual sizing bug. The reconciliation is still worth keeping (Phase 3 and Phase 7 are now
  internally consistent, which they weren't before) — just don't expect it to close the benchmark
  gap, and don't further inflate these numbers chasing the benchmark without a new, external
  justification (that would be tuning toward a target, not fixing a bug).

- **Second correctness audit round — 10 bugs found and fixed, RESOLVED
  (2026-09).** After the elevation/GHI fixes below were confirmed working,
  four independent audits of the MCDM ranking, feasibility filter, climate
  signature, and physics-validation code found and fixed:
  - `08_mcdm_ranking.py`: `vikor_compromise_check()` only tested VIKOR's
    "acceptable advantage" condition, never the "acceptable stability"
    condition (needs S/R, which weren't even passed in) — could report a
    single winner where standard VIKOR requires a compromise set. Fixed to
    check both; now correctly flags Clusters 1 and 2 as compromise sets.
  - `08_mcdm_ranking.py` / `09b_monte_carlo_stability.py`: `topsis()`
    applied its own vector normalization on top of a matrix the caller had
    already min-max normalized (the same basis GRA/PROMETHEE/VIKOR and the
    entropy+AHP weights use) — put TOPSIS on a different effective
    normalization basis than the other three methods, manufacturing
    spurious method disagreement. Fixed to use the shared basis directly.
  - `07b_charging_feasibility.py`: the regime-dependent Tm cap divided
    `poor_day_kt` by `kt_mean`, collapsing to a coefficient-of-variation
    measure that erases the absolute clearness signal the heuristic needs
    — this is exactly why it printed "0/5 clusters where the regime cap
    actually lowers Tm_target" every time it ran. Fixed to use
    `poor_day_kt` directly; now 2 clusters get a real, physically
    meaningful lower cap (in the current K = 4 run: Cluster 2: 56.5C,
    Cluster 3: 55.2C), which is **why the high-elevation cluster's MCDM #1
    is PureTemp 53, not PureTemp 58** — the
    "same PCM in every cluster" pattern reported earlier was this bug, not
    a genuine finding.
  - `10_physics_validation.py`: the backward-Euler tank-temperature solve
    (phases 1 and 3) had a spurious extra term, verified by hand-deriving
    the linear system AND cross-checking against `scipy.integrate.
    solve_ivp` (representative case: correct answer 59.98C, fixed formula
    59.25C, buggy formula 91.04C — a ~32C error). The phase-2 latent-heat
    accumulator (`Qp`) was also clamped to never decrease, so the tank
    could draw unlimited heat from the PCM overnight without the tracked
    stored energy ever depleting, and there was no way back to phase 1 for
    a PCM that started melting but never finished. Both fixed. This is why
    the physics-validation benchmark-band result changed from 92% to 0% —
    the old result was inflated by a compounding, hour-by-hour overheating
    bug active for essentially the whole simulated year, not a real match
    to the literature benchmark. The 15-19% solar fraction this produces
    now reflects the model's *stated* collector/tank assumptions
    (2.5m^2 collector, 0.70 efficiency, 150kg tank, 2.0 W/K ambient loss)
    computed correctly — those assumptions themselves were not changed and
    may be worth an independent look, but that is a methodology question,
    not a bug.
  - `04b_climate_signature.py`: `RH_mean`/`wind_mean` were the only two
    Tier-1 indices stored without a `_proxy` suffix, so their canonical
    (true-else-proxy) fallback silently resolved to NaN instead of the
    Tier-1 value whenever Tier-2 coverage was missing — currently latent
    (100% Tier-2 coverage here) but fixed for future runs.
  - `02b_build_daily_aggregates.py`: the `>=20 hours/day` coverage gate
    counted timestamps present, not valid (non-NaN) values — NASA POWER
    returns a fixed 24-timestamp grid even when a reading is missing, so
    this was effectively a no-op. Currently harmless (verified zero actual
    missing values across all 450 point-year files) but fixed for any
    future re-download or new state with real gaps.
  - `02b_build_daily_aggregates.py`: `CCI_true` (longest consecutive
    cloudy-day run) computed positionally over `daily_df`'s existing rows,
    which could bridge a real missing-data gap into one inflated run.
    Fixed to reindex onto a contiguous calendar-day range first (mirroring
    the safeguard Tier-1's `CCI_proxy` already had) — verified with a
    synthetic gap test.
  - `07_feasibility_filter.py` / `11_level_b_seasonal_analysis.py`: both
    hardcoded a local `LATENT_HEAT_FRACTION = 0.7` instead of importing
    it from `config.py` (which defines the same value) — currently
    numerically identical, fixed to remove the future drift risk.
  All ten verified individually (hand-derivation, scipy cross-check, or a
  synthetic test case, not just "ran without erroring"). Full pipeline
  rerun from `02b` through recommendation cards and all plots against
  every fix.
- **Elevation proxy — RESOLVED (2026-09).** `00c_attach_elevation.py` now
  attaches real per-point elevation from ERA5 geopotential (196m-2510m
  across the 45 points, replacing both the flat 1200m solar-geometry
  default and the pressure-ratio `elev_proxy`). PCA loading is now a
  balanced ~0.37 on PC1 alongside temperature/humidity, not an outsized,
  unexplained weight. Clusters, feasibility, MCDM ranking, seasonal
  analysis, physics validation, and all plots have been regenerated
  against this.
- **ERA5 GHI/LW/precipitation were deflated ~10x — RESOLVED (2026-09).**
  `02_combine_uttarakhand.py`'s `deaccumulate()` assumed ERA5's old
  cumulative-since-forecast-reset convention and diffed consecutive hours.
  The CDS/cfgrib pipeline actually delivers `ssrd`/`strd`/`tp` already as
  per-step (hourly) values — confirmed by inspecting raw NetCDF across
  2016/2020/2025 (a diurnal curve that rises then falls and returns to
  exactly 0 at night is impossible under the old cumulative convention).
  Noon GHI went from averaging ~60 W/m^2 (CSI ~0.09 on a documented
  zero-cloud-cover day — physically impossible) to ~683 W/m^2 (CSI ~1.0 on
  the same day). Cross-source agreement with NASA POWER went from
  MBE=-602 W/m^2, r=-0.03 (branch: MANUAL_REVIEW) to MBE=+20 W/m^2,
  r=0.76 (branch: QUANTILE_MAP). The radiation-based signature indices
  (GHI_daily_kWh, kt_mean, SAI, cloudy_frac, CCI, seasonality) were
  already sourced from NASA POWER via Tier-2 (100% coverage) and were
  NOT affected by this bug; `monsoon_index` (ERA5 precipitation-based)
  and the Tier-1 proxy fallbacks were. Full pipeline rerun (04 through 12)
  against the fix; seasonal PCM flips went from 4/20 to 8/20
  (cluster, season) combinations — a stronger version of the same finding.
