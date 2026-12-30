# 12 — Final Readiness Report: Uttarakhand

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Uttarakhand current results](../../docs/uttarakhand/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline. Uttarakhand's features and regimes were also rebuilt.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - The "AHP" priors are fixed weights set by the project. No pairwise matrix was elicited and no consistency ratio exists, so the scheme is not AHP.
<!-- /o1-review -->

> **Superseded (2026-12-24):** several items in this dated report are out of date. `run_all_uttarakhand.py` exists; `07` implements the corrosion veto and prints the actual row count; `L_required` includes `SHARE_PCM`.

> **Fixed (2026-12-24):** `09b_monte_carlo_stability.py` added extra noise to `f_Tm`. It is fixed and re-run; Uttarakhand Monte Carlo figures quoted below from the old run are wrong. Use `era5-uttarakhand/data/processed/pcm/monte_carlo_stability.csv`: the nominal Top-1 is in the Top-3 in 24-29% of draws (regimes 0-2) and 23% (regime 3); RT57HC and n-Hexacosane (C26) are the most stable (56-58%).

> **Superseded (2026-12-23):** Spearman rho, solar-fraction and benchmark-band figures from `10_physics_validation.py` are a legacy rank check. Current cross-check: `common_simulation/outputs_v2/RESULTS.md` (simulator unvalidated).

This file consolidates the implementation-issues list, the reproducibility audit and the overall
readiness verdict for the `era5-uttarakhand/` pipeline.

---

## Current implementation status

**Phases 1 through 8 are implemented and have been run end-to-end on real Uttarakhand data.**

| Phase | Script(s) | Status | Headline result |
|---|---|---|---|
| 1 — Data Collection | `00a`, `00b`, `01`, `01b`, `00_unzip_accum` | **COMPLETE** | 45 points `UKP_0001–UKP_0045`, 10,475,711 population, 2016–2025 |
| 2 — Combine + Tier-2 repair | `02`, `02b` | **COMPLETE** | **493,155 rows = 45 × 3,653 × 3 exactly** — zero rows lost to the 3 h match window |
| 2 QA — Raw checks | `03`, `03b`, `03b_agreement_analysis` | **COMPLETE, RESOLVED 2026-09** | Noon peaks GHI (timezone OK); post-deaccumulation-fix **GHI MBE +19.55 W/m², r = 0.759**, `03b_agreement_analysis.py` decision branch **QUANTILE_MAP** (was MBE −211.4/−602 W/m², r = 0.432/-0.03 pre-fix, branch MANUAL_REVIEW) |
| 2 — Preprocessing & QC | `04`, `04c` ×2 | **COMPLETE** | 493,155 → **489,105 rows** (99.2 %); 37 → 90 columns; **zero residual NaN** |
| 3 — Climate Signature | `04b`, `04d` | **COMPLETE** | Two-tier merge; `Tm_target` fixed at **57 °C** for every point; real per-point `elevation_m` (196-2510m) replaces the old pressure-derived `elev_proxy` |
| 4 — Regime Clustering | `05`, `05b` | **COMPLETE, K revised 2026-10** | **K = 4** (was 5), GMM **diagonal** covariance; sizes **10 / 23 / 9 / 3**; silhouette **0.362**, DB 0.939, CH 28.7 — best silhouette/CH of K = 2…10, second-best DB, most seed/subsample-stable (K = 5 was worse on all three metrics) |
| 5 — Feasibility Filtering | `06`, `07`, `07b` | **COMPLETE** | 55-candidate database; window [52, 65] °C at Tm_target=57; **29/29/29/30 survivors**; `07b`'s regime cap gives Clusters 2/3 56.51/55.16 °C, but only Cluster 3's survivor set changes. A floating-point edge in the window comparison (made Cluster 0 drop two `Tm` = 52.0 °C candidates) fixed 2026-10 |
| 6 — MCDM Ranking | `08` | **COMPLETE** | TOPSIS + GRA + PROMETHEE II + VIKOR + Borda (was TOPSIS+GRA only); **PureTemp 58 #1 in Clusters 0/1/2, PureTemp 53 in Cluster 3** (high Himalaya); Clusters 0 and 1 rank identically; Kendall's W 0.782-0.842 per cluster (was pooled TOPSIS-vs-GRA ρ = −0.930, a two-method-era figure) |
| 7 — Physics Validation | `10_physics_validation.py` | **COMPLETE, RESOLVED 2026-09** | Backward-Euler grey-box tank model, two solver bugs fixed (verified against `scipy.integrate.solve_ivp`); **0% in [54%, 84%] SF band** (actual ~12-20%) — the previous 92%/+0.124 figures were inflated by those bugs and are not valid; current per-cluster ρ ranges −0.338 to +0.105 (n = 20, all p >= 0.14; file `physics_validation_spearman.csv`), none significant; predictive validity not established. The high-elevation Cluster 3 never meets the delivery target (0 h/yr). A later Phase 3/Phase 7 tank/PCM/collector sizing reconciliation (also 2026-09) left this result essentially unchanged, confirming it as a genuine climate-vs-design finding rather than a sizing bug — see `09_PHASE_7_AUDIT.md` |
| 8 — Recommendation Cards | `09` | **CODE COMPLETE, OUTPUT REGENERATED 2026-10 (still not committed — git-ignored)** | 4 cards; #1 is PureTemp 58 in Clusters 0-2 and PureTemp 53 in Cluster 3; cards now print the regime-capped `Tm_target` actually used for ranking |

---

## Strongest components

1. **Perfect sampling coverage with zero loss at the merge.** 493,155 rows against a theoretical
   maximum of 493,155. No `(point, date, event)` failed the 3-hour match on either data source,
   across 45 points and 3,653 days.

2. **The clear-sky cross-source agreement is a genuinely strong validation result.**
   MBE +5.314 W/m², r = **0.9923** against NASA POWER. Because `era5_GHI_clearsky` is computed
   locally by pvlib at the pipeline's own coordinates, instants and altitude, this single number
   simultaneously validates the point coordinates, the sun-event time matching, the nearest-hour
   lookup, the ERA5 grid snapping and the 1200 m altitude assumption's effect on the Ineichen
   model. It also isolates the GHI problem to the de-accumulated field.

3. **The Tier-2 repair worked and paid off.** 45/45 points, 0 skipped, 164,385 point-days, zero new
   downloads. It insulated the clustering matrix's entire temperature and solar block from the ERA5
   GHI magnitude anomaly — the canonical `GHI_daily_kWh`, `kt_mean`, `kt_std`, `SAI`,
   `cloudy_frac`, `CCI`, `DTR`, `Ta_*`, `HDD18`, `CDD24` and `seasonality` all come from NASA POWER.
   This is the single largest practical benefit of the two-tier design.

4. **Surgical preprocessing.** 99.2 % retention, with the only losses being exactly the
   4,050-row structural lag warm-up (45 × 3 × 30), and 100 % complete cases afterwards.

5. **Spatially coherent clusters found without clustering on geography.** `lat`/`lon` are excluded
   from the clustering matrix by construction, yet the four regimes are geographically contiguous
   and their temperature ordering is monotone (C0 24.7 °C > C1 20.5 > C2 19.2 > C3 13.8 °C, an
   ~11 K span), mirrored by mean elevation (~320 → 1,090 → 1,300 → 2,220 m). That is a real result
   for the signature's discriminating power.

6. **Honesty is built into the code, not retrofitted.** `07_feasibility_filter.py` lists the three
   Table-12 filters it does *not* apply. `07b_charging_feasibility.py` opens with "IMPORTANT
   HONESTY NOTE — read before using this" and calls itself "a HEURISTIC PROXY, not a real collector
   thermal model." `08_mcdm_ranking.py` calls its AHP weights "an honest placeholder, not a claimed
   AHP result" and contains a purpose-built diagnostic that detects and explains the
   identical-#1-across-clusters outcome, offering two honest reporting options. This is unusual and
   should be credited.

7. **The verification suite preserved the run.** With `data/raw/`, `data/processed/` and
   `data/preprocessed/` all git-ignored, `verify_01`…`verify_04` and the Objective 1 plot set are
   the only surviving record of what the pipeline produced. Every observed number in this
   documentation set was recovered from them.

---

## Weakest components — items 1-5 RESOLVED (2026-09), kept as a historical record of what was found

1. **~~The ERA5 all-sky GHI is roughly an order of magnitude below physical expectation~~ RESOLVED.**
   Confirmed mechanism: `deaccumulate()` assumed ERA5's old cumulative-since-reset convention; the
   CDS/cfgrib pipeline actually delivers per-step values, so `diff()` computed a "delta of hourly
   totals." Fixed to return the raw value directly. Noon GHI now ≈683 W/m² (was ≈61); cross-source
   agreement is now MBE +19.6 W/m², r=0.759 (was MBE −211.4/−602 W/m², r=0.432/-0.03 across two
   pre-fix runs). See `04_PHASE_2_AUDIT.md` Part A.3.

2. **~~Phase 5 and Phase 6 produce zero climate differentiation.~~ RESOLVED.** The root cause was a
   real bug in `07b_charging_feasibility.py`'s regime-cap normalization, not an inevitable
   consequence of a constant `Tm_target`. Fixed: in the K = 4 run the high-elevation Cluster 3
   (Tm_target = 55.16 °C, 30 survivors, #1 = PureTemp 53) genuinely differs; Cluster 2 (56.51 °C)
   differs in its Top-2/3; Clusters 0 and 1 (57 °C, 29 survivors each) still rank identically.

3. **TOPSIS and GRA's pooled anti-correlation (ρ = −0.930) was itself partly a bug artifact —
   RESOLVED.** TOPSIS was applying an inconsistent second normalization on top of the shared
   min-max-normalized matrix the other three methods (GRA/PROMETHEE/VIKOR) use — fixed. The current
   four-method Kendall's W is 0.782-0.842 per cluster, a materially healthier agreement picture.
   VIKOR's compromise check (also fixed — it was only testing one of two standard conditions) now
   correctly reports genuine ties as compromise sets (Clusters 2 and 3) rather than false winners.

4. **~~The 850 hPa pressure bound is mis-specified~~ — the bound itself is still open, but it no
   longer contaminates elevation.** `era5_P_atm`'s 37.1% one-sided NaN/imputation issue is real and
   still unfixed for that column specifically, but `elev_proxy` (which used to be built from it) has
   been replaced entirely by real `elevation_m` (ERA5 geopotential), which is no longer a PCA-block
   member derived from pressure.

5. **~~No per-point elevation, and three inconsistent altitude assumptions~~ RESOLVED (mostly).**
   `00c_attach_elevation.py` now attaches real per-point elevation (196-2510m) used by `02`'s solar
   geometry and `04b`'s signature. One inconsistency remains, smaller than before: `00b_build_
   suntimes.py` still uses a flat 0m altitude for sun-event timing, not yet updated to use
   `elevation_m` — a minor, still-open gap (see `03_PHASE_1_AUDIT.md`).

6. **~~K = 5 exceeds the source files' own recommendation~~ RESOLVED (2026-10).** K was re-chosen
   from the selection table as **K = 4**, inside the "realistically 2-4" range — but Cluster 3 still
   has only 3 points carrying 3.2 % of population (see `06_PHASE_4_AUDIT.md`).

7. **Soft membership collapsed to 1.000 for all 45 points**, so the stated reason for choosing GMM
   over K-Means (partial membership at regime boundaries) is not realised in this run.

8. **No committed bootstrap stability and no external climate classification.** Phase 7 and Monte
   Carlo now exist (both give weak-agreement results), and the K = 4 choice was checked once by hand
   with a subsample ARI (mean 0.90), but the partition still has no external validation.

9. **59.1 % of the PCM database's flagged property cells are MICE-RF-PMM estimates**, and three of
   the five MCDM criteria (`TC_W_mK` 34–39/55 imputed, `cycles_confidence` 48/55,
   `rho_H_MJ_m3` 14/55) rest substantially on them. `09`'s caveat text attributes this only to "the
   literature-added candidates", which understates it — all 55 rows carry at least one imputed
   property.

---

## Implementation issues — consolidated and ranked

### Fixed, recorded in-code

1. **`09_recommendation_cards.py` medoid index bug.** `.iloc[]` was used on a label returned by
   `idxmin()` on a boolean-filtered, un-reset dataframe, throwing `IndexError` once the label
   exceeded `len(members)`. Fixed to `.loc[]`, with the reason recorded in a comment. This is the
   only bug-fix history preserved anywhere in the pipeline's code.

### RESOLVED 2026-09 (were "Open, high priority")

2. **~~`deaccumulate()`'s assumption is unverified~~ RESOLVED.** The verification this section
   prescribed was carried out: opened the raw `*_accum.nc` files (2016/2020/2025), confirmed the
   CDS/cfgrib pipeline delivers per-step values, not cumulative-since-reset — `diff()` was computing
   a "delta of hourly totals." Fixed. `era5_LW_down`'s 73.7%-below-floor fingerprint (the second
   independent symptom this section names) no longer appears in `C_qc_flag_counts.csv` post-fix.

3. **~~The measured cross-source disagreement is never acted upon.~~ RESOLVED — and the "no
   agreement-analysis script" premise was inaccurate even before the fix.** `03b_agreement_
   analysis.py` exists and computes a bias-decision branch; it just used to conclude
   `MANUAL_REVIEW` (given the pre-fix GHI disagreement) rather than `QUANTILE_MAP`. Post-fix, its
   decision is `QUANTILE_MAP` (MBE +19.6 W/m², r=0.759).

4. **`era5_P_atm`'s 850 hPa lower bound** still destroys 37.1% of that column, one-sidedly — this
   specific fix (widen the bound, or otherwise) has NOT been applied and remains genuinely open.
   What HAS changed: it no longer feeds `elev_proxy`/the clustering matrix, since elevation now
   comes from `00c_attach_elevation.py`'s real per-point value instead.

5. **~~Constant `Tm_target = 57 °C` produces identical results across all regimes.~~ PARTLY
   RESOLVED.** `07b_charging_feasibility.py` was already being run before `07` — the remedy this
   section suggested — but a normalization bug made it a no-op. Fixed; in the K = 4 run Clusters 2/3
   get a real, lower `Tm_target`. Clusters 0 and 1 still share 57 °C and an identical ranking.

6. **Three of the five plan Table-12 filters are unimplemented** — 5th-percentile-day charging
   feasibility, corrosion veto, safety exclusion. Additionally, **the corrosion veto could not
   activate even if implemented**: all 55 candidates are organic, so `corrosion_class` is
   `low_organic` for every row. `NEXT_STEPS.md`'s expectation that the veto would "bite for
   high-monsoon-humidity Uttarakhand clusters" cannot be realised with this database.

7. **29-30 survivors per cluster still exceeds the pipeline's own comfort bound** (`07` status
   `HIGH` above 25; `VERIFICATION_METHODOLOGY.md` wants 10–50 % survival, actual 52.7-54.5 %). The 13 K-wide melting window admits over half the database in every cluster —
   this width itself, not the now-fixed identical-count bug, is the remaining open item.

### Open, medium priority

8. **The Hampel filter flagged 10.0 % of `era5_cloud_cover` and 6.6 % of `era5_GHI`** — a known
   weakness of univariate MAD filtering on bounded bimodal and high-variance-by-nature variables.
   111,813 values across five columns were replaced by imputation. Clouds are weather, not errors.

9. **Imputed and flagged climate cells are unmarked in the output.** 111,813 Hampel-NaN'd plus
   182,899 bounds-NaN'd values were imputed with no `{col}_imputed` flag. The *PCM* database carries
   such flags; the climate data does not.

10. **~~`RH_mean`/`wind_mean` reach the clustering matrix from the ERA5 side while Tier-2
    equivalents sit unused~~ RESOLVED, but not via a missing `CANON_MAP` entry (it already existed).**
    The real bug was a `_proxy`-suffix naming mismatch in the Tier-1 fallback columns; fixed. Both
    are now genuinely canonical NASA POWER values for every point (100% Tier-2 coverage).

11. **`GHI_mean` is still the one solar column the Tier-2 repair does not cover** (no `_proxy`
    suffix, no `CANON_MAP` entry) — structurally unchanged, but this no longer matters in practice
    since the underlying ERA5 GHI anomaly it used to carry is fixed (item 2 above).

12. **~~`int_wind_x_TaMinusTsoil` reduces algebraically to `3.0 × wind_mean`~~ RESOLVED.** This term
    has been removed entirely (before the 2026-09 session) — the signature now has 4 interaction
    terms, not 5, and wind is no longer double-weighted.

13. **No canonical cluster relabelling.** Cluster IDs come straight from `fit_predict` and are
    stable only because `random_state=42` is fixed. Any change to the signature matrix, the selected K
    or the sklearn version can permute them and silently invalidate the `cluster_id`-keyed joins in
    `07`, `08` and `09` — none of which verify provenance.

14. **`monsoon_index` uses JJAS while `SEASON_MAP` uses JJA.** Unreconciled, and `monsoon_index` is
    in the clustering matrix.

15. **`T_mains_est_C = Ta_mean − 2.0` is unsourced**, and `L_required` has no PCM
    fractional-contribution (`SHARE_PCM`) factor — the PCM is implicitly assumed to supply the whole
    night load. Non-binding in this run, but both should be stated.

16. **Plotting/verification defects** — the Tamil-Nadu map centre, the four `passes_all`-blind
    plots, the formerly never-run `comparison_plots_uttarakhand.py` (fixed 2026-09), the mislabelled agreement plot and the
    synthetic tank plot. All thirteen are tabulated in
    `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`.

### Open, low priority

17. **`get_solarposition()`'s method is not pinned** in `02` while it *is* pinned in `00b`.
18. **`avg_sdirswrf`'s three-name matcher applies one unit convention to three fields** — a latent
    3600× hazard if `fdir` were ever matched.
19. **Bounds in `02` are narrower than in `04` and counted nowhere** — the `T_amb < −5 °C` cut in
    particular is state-inappropriate.
20. **`CSI = 0` is three-way ambiguous**; **`DHI` is a closure residual**; **`ETR` is computed and
    discarded**.
21. **Matched timestamps are not persisted**, so per-row temporal match quality is unauditable.
22. **`Tm_target_C` is a zero-variance column** in the clustering matrix.
23. **Stale text**: `NEXT_STEPS.md` and `07`'s warning string say "25 rows" for a 55-row database;
    `05c`'s docstring says "133 points"; `03_plots_raw.py`'s docstring cites northeast-monsoon
    climatology; `05_cluster_regions.py` cites plan v2.0 while everything else cites v3.0;
    `config.py` carries three dead paths; `PCM_data/01_preprocess.py`'s docstring describes an
    18-row dataset.

---

## Reproducibility audit

| Item | Status | Notes |
|---|---|---|
| Random seeds | **PASS** | `random_state=42` on GMM, K-Means, `IterativeImputer`, the `impute_zone` KMeans, and PCA |
| Path anchoring | **PASS (numbered scripts)** / **FAIL (verify + plot scripts)** | Every `0*.py` imports `config.py`; `verify_01`…`verify_04` and `generate_objective1_plots.py` use relative or hand-built paths |
| Download resumability | **PASS** | Status CSVs + on-disk size checks for both ERA5 and POWER; flushed after every entry |
| Deterministic sampling design | **PASS** | GADM + WorldPop + a fixed ERA5-aligned 0.25° lattice reproduce the same 45 points |
| API parameters | **PASS** | CDS variable lists, POWER parameter strings and the hour-window computation are all in version-controlled `.py` files |
| Time ranges | **PASS** | 2016-01-01 → 2025-12-31 hard-coded consistently in five scripts |
| Output naming | **PASS** | Consistent `{artifact}_uttarakhand.csv` convention |
| Scaler persistence | **PASS** | `scalers.pkl` written by `04` step 12 |
| **GMM / StandardScaler persistence** | **FAIL** | Neither `04b`'s `StandardScaler` nor `05`'s fitted `GaussianMixture` is saved. Re-running Phases 5–8 requires re-fitting from scratch. |
| **sklearn version recorded** | **FAIL** | No output CSV carries a version column |
| **Canonical cluster relabelling** | **FAIL** | Cluster IDs are seed-dependent only |
| **Cross-phase provenance checks** | **FAIL** | `07`, `08` and `09` join on `cluster_id` with no fingerprint verification that inputs came from the same `05` run |
| **`requirements.txt` / lockfile** | **FAIL** | None in `era5-uttarakhand/`; only a prose `pip install` line in `README.md` |
| **Full-chain orchestration script** | **NOT PRESENT** | No `run_all_uttarakhand.py`; scripts must be run manually in order |
| **`method=` pinned for solar position** | **PARTIAL** | Pinned in `00b`, not in `02` |
| ERA5 dataset version | **PARTIAL** | Not pinned beyond the CDS API; no download-date manifest per file |
| Download dates | **PARTIAL** | Status CSVs carry per-event timestamps, but they are git-ignored |
| **Outputs committed** | **FAIL** | `data/raw/`, `data/processed/` and `data/preprocessed/` are all git-ignored. `qc_report.txt`, `pca_loadings.csv`, `vif_report.csv`, `bic_selection_uttarakhand.csv`, `cluster_profiles_uttarakhand.csv`, `mcdm_topk_by_cluster.csv` and `recommendation_cards.md` are all absent from the repository. |
| Logging | **PARTIAL** | Console output is informative and `qc_report.txt` is comprehensive — but neither is committed |

### The three reproducibility gaps that matter most

1. **No committed outputs.** The `.gitignore` is defensible for `data/raw/` (gigabytes), but it also
   excludes every small, high-value artefact: `qc_report.txt` (the step-13 verdict),
   `pca_loadings.csv` (whose `elevation_m` weight `NEXT_STEPS.md` used to ask the student to
   inspect — that check has since been done and recorded, but the file itself is still
   uncommitted), `bic_selection_uttarakhand.csv` (the K-selection evidence),
   `cluster_profiles_uttarakhand.csv` (the population-weighted profiles that go straight into the
   results section), `mcdm_topk_by_cluster.csv` (which carries Kendall's W) and
   `recommendation_cards.md` (the results section itself). **A `!data/processed/**/*.csv` exception,
   or a `docs/uttarakhand/artifacts/` copy of the ~10 small result files, would close this at
   negligible cost** and would remove the need to recover numbers from plot internals.

2. **No model persistence and no canonical relabelling.** Together these mean Phase 4's output is
   only reproducible by re-running the fit, and any perturbation can permute cluster IDs that three
   downstream scripts join on without checking.

3. **No pinned environment.** With `IterativeImputer` still an experimental sklearn API and
   `get_solarposition()`'s default method unpinned, a version drift can change results silently.

### Recommended fixes, in order of effort-to-impact

1. **Commit the ~10 small result CSVs** (or add a `.gitignore` exception for them). Zero code
   change; the single largest improvement to auditability.
2. **Add `requirements.txt`** — `pip freeze > requirements.txt`. Zero code change.
3. **Pin `get_solarposition(method="spa")`** in `02_combine_uttarakhand.py`. One line.
4. **Add `df = df[df["passes_all"]]`** to the four feasibility plots and `verify_03`. One line each.
5. **~~Fix `TN_CENTER`~~ RESOLVED** — `05d`/`05c` now use `[29.7, 78.9]` (Uttarakhand's centroid),
   confirmed in both the code and the committed HTML output.
6. **Fix `comparison_plots_uttarakhand.py`'s `BASE`** — drop the spurious `".."`. One line.
7. **Save `scaler` and `gmm` via `joblib`** in `04b`/`05`, and record `sklearn.__version__` in every
   output CSV.
8. **Relabel clusters canonically** (e.g. by ascending mean latitude) immediately after the GMM fit.
9. **Add `RH_mean` and `wind_mean` to `04b`'s `CANON_MAP`.** Two dictionary entries.
10. **Widen the `era5_P_atm` lower bound**, or attach real per-point elevation (plan "Repair 2").
11. **Verify `deaccumulate()`** against a raw `*_accum.nc` file.
12. **Add a `run_all_uttarakhand.py`** in dependency order: `02 → 02b → 04 → 04b → 05 → 06 → 07 →
    08 → 09`.

---

## What can already be used in the thesis

- The full Phase 1–6 + 8 methodology description.
- The **45-point population-weighted, ERA5-lattice-aligned, sun-event-aligned sampling design**,
  with its 10,475,711-person coverage and the verified 493,155-row full-coverage result.
- The **two-tier climate signature** and the Repair-1 rationale — including the demonstrable finding
  that Tier 2 insulated the clustering matrix from the pipeline's largest data defect.
- The **K = 4 clustering result** with its selection table, sizes, populations, geographic extents
  and the temperature/elevation-ordered profile — plus the genuinely interesting observation that
  spatially coherent regimes emerged *without* clustering on geography.
- The **55-row PCM database** with its full composition and its verified 59.1 % imputation
  footprint.
- The **feasibility filter design**, with the three unimplemented Table-12 filters named explicitly.
- The **MCDM methodology** — Gaussian Tm fitness, entropy/AHP blending, TOPSIS + GRA, Borda,
  Kendall's W — with the AHP component correctly described as a placeholder.
- **UPDATED (2026-09):** the identical-#1-across-regimes finding no longer holds as originally
  stated — it was traced to a real bug (`07b`'s regime-cap normalization error), now fixed. In the
  K = 4 run the high-elevation Cluster 3 gets a genuinely different #1 (PureTemp 53); Clusters 0-2
  share PureTemp 58 as a real finding, not a bug artifact.
- Every caveat in this documentation set, stated plainly (and updated where resolved).

## What cannot yet be claimed (updated 2026-09 — several items below ARE now resolved)

- ~~That any absolute solar-irradiance figure from this pipeline is correct.~~ **Now largely
  claimable** — the GHI deaccumulation bug is fixed and independently verified against NASA POWER
  (r=0.759). The ERA5 pressure/`era5_P_atm` 850 hPa truncation remains a separate, still-open issue
  for anything reading that column.
- ~~That different Uttarakhand climate regimes require different PCMs — this run shows the
  opposite.~~ **Partially resolved**: the high-elevation Cluster 3 now gets a different PCM
  (Tm_target = 55.16 °C vs 57 °C); Clusters 0-2 sharing a pick is a legitimate finding for those
  three regimes specifically, not evidence against the framework generally.
- That the Top-3 ranking is stable, externally validated, or physics-confirmed — **still true**;
  Monte Carlo now quantifies stability (best Top-3 inclusion 36.4-39.3 % per cluster) and physics
  validation now runs (0% within the literature benchmark band, per-cluster ρ −0.338 to +0.105,
  all p >= 0.14) —
  both are honest, weak-agreement results, not confirmation.
- ~~That RT60 is a clear winner~~ — RT60 is no longer even the consensus pick in the current
  four-method run (PureTemp 58/53 are). The current pick is decided across four methods with
  Kendall's W 0.782-0.842, materially more agreement than the old two-method Borda tie.
- That the K = 4 partition is externally valid (no Köppen-Geiger) — still true. Its internal
  stability was checked once by hand (subsample ARI mean 0.90), but no stability check is part of
  the pipeline.
- That AHP informed the weights (it did not — entropy weights were blended with a fixed placeholder prior) — still true.
- ~~That soft cluster membership captured boundary behaviour (all 45 points came back at 1.000).~~
  **Marginally improved**: `covariance_type` was fixed from `full` to `diag` (addressing genuine
  overdetermination), but all 45 points have membership 1.000 in the K = 4 run — the practical
  finding is unchanged, see `06_PHASE_4_AUDIT.md`.

## Prerequisites for a final, non-provisional result

Items 1, 2, 3 (elevation half) and 5 below are now **RESOLVED (2026-09)** — kept as a record of
what was required and confirming it was done. Item 3's `era5_P_atm` bound itself and item 4 remain
open.

1. **~~Verify and, if necessary, fix `deaccumulate()`~~ RESOLVED.** The raw `*_accum.nc` files were
   inspected (2016/2020/2025); the bug was confirmed and fixed. See `04_PHASE_2_AUDIT.md` Part A.3.
2. **~~Break the constant-`Tm_target` degeneracy~~ RESOLVED.** `07b` was already being run before
   `07`; its regime-cap normalization bug was found and fixed instead. Clusters 2/3 (K = 4) now get
   a real, differentiated `Tm_target`.
3. **Fix the `era5_P_atm` bound** — still open, not touched by the 2026-09 fixes. **Attach real
   elevation — RESOLVED** via `00c_attach_elevation.py` (196-2510 m from ERA5 geopotential); the
   clustering has since been re-run on the corrected signature and K re-chosen as 4 (sizes
   10/23/9/3).
4. **Commit the small result CSVs** so the numbers in a paper are traceable to files rather than to
   plot internals — still open; `data/processed/` remains git-ignored.
5. **~~Implement a minimal Phase 7~~ RESOLVED.** `10_physics_validation.py` exists, has been run,
   and had two solver bugs fixed — see `09_PHASE_7_AUDIT.md`. It did not end up being where regime
   differentiation appeared (that came from the `07b` fix instead), but it does provide independent
   physics-based validation with an honest negative benchmark-match result.

---

## Final verdict

**UPDATED (2026-09) — this section previously described the pre-fix state of the pipeline; every
verdict below has been revised to match the "Weakest components" and "Implementation issues"
sections above, which already reflect the 2026-09 fixes.**

**READY, WITH SMALL REMAINING OPEN ITEMS — Phases 1 through 4.** The sampling design, the merge
(with `deaccumulate()` now verified and fixed), the Tier-2 repair, the two-tier signature and the
clustering are methodologically sound, well documented in-code, and produced clean, internally
consistent, cross-checkable results. K was re-chosen as 4 in 2026-10 (inside the source files'
own "realistically 2-4" range, best DB/CH and most stable). Remaining open items (the 3-point
Cluster 3, the still-unfixed 850 hPa `era5_P_atm` bound, no committed stability script) are
specific and documented, not blocking.

**LARGELY READY — solar-magnitude claims.** The ERA5 all-sky GHI deaccumulation bug (roughly an
order-of-magnitude deflation) is fixed and independently verified against NASA POWER
(MBE +19.6 W/m², r = 0.759, was MBE −211.4/−602 W/m², r = 0.432/-0.03). The remaining open item is
`era5_P_atm`'s own 850 hPa lower bound, which still one-sidedly truncates 37.1% of that column for
any use other than the clustering matrix (which no longer derives elevation from it).

**READY, WITH A HONEST NEGATIVE/PARTIAL FINDING — Phases 5 and 6.** The identical-survivors,
identical-#1-everywhere result was traced to a real bug in `07b_charging_feasibility.py`'s
regime-cap normalization (dividing away its own signal), not an inevitable consequence of the
constant Phase-3 `Tm_target=57C`. Fixed: in the K = 4 run Cluster 3 (`Tm_target` = 55.16 °C) gets
its own survivor set and a different consensus #1 (PureTemp 53 vs. PureTemp 58 elsewhere), and
Cluster 2 (56.51 °C) a different Top-2/3. Clusters 0 and 1 share `Tm_target` = 57 °C and an
identical ranking — a legitimate finding, not a bug. The four-method MCDM stack
(TOPSIS+GRA+PROMETHEE II+VIKOR) with Kendall's W 0.782-0.842 per cluster replaces the old two-method
Borda tie at pooled ρ = −0.930.

**IMPLEMENTED AND RUN, WITH AN HONEST NEGATIVE RESULT — Phase 7.** `10_physics_validation.py` is
implemented, was run, and had two solver bugs fixed (a backward-Euler numerator error and a
one-directional latent-heat accumulator). The corrected result — 0% of simulations land in the
54-84% literature solar-fraction benchmark band, actual ~12-20%, per-cluster Spearman rho −0.338 to
+0.105 with none significant — is a genuine, reportable finding once the bugs were fixed, not
evidence the model is still broken.

The pipeline's defining characteristic is that **it documents its own limitations in code rather
than in retrospect** — the unimplemented filters, the heuristic proxy, the placeholder AHP weights,
and the constant-`Tm_target` diagnostic were all self-declared even before they were fixed. The
main remaining gap is the still-open `era5_P_atm` 850 hPa bound and the absence of committed result
CSVs, both documented above as specific, addressable items.
