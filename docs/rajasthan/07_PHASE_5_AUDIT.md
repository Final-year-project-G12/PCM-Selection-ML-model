# 07 — Phase 5 Audit: Feasibility Filtering (+ PCM Property Database)

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Rajasthan current results](../../docs/rajasthan/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Rajasthan:** K = 3 stands under one common rule (spatial-block ARI 0.62). 1 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 2 of 3 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
<!-- /o1-review -->

> **Superseded (2026-12-24):** older sections and the Status text quoting 9/14/16 survivors (39 total) are history. Current: calibrated κ = 0.0/0.5/0.3, survivors 4/8/11; 0 at fixed κ = 0.7.

Scripts: `PCM_data/01_preprocess.py` (shared database imputation), `07_feasibility_filter.py`.

## A note on PCM-database provenance

The live Rajasthan feasibility filter reads the shared PCM property database from
`PCM-Selection-ML-model/PCM_data/`, traced directly via `07_feasibility_filter.py`:
`PCM_MANUFACTURER_CSV = BASE_DIR.parent / "PCM_data" / "data" / "PCM_Properties_cleaned_mice_pmm_detailed.csv"`.
Rajasthan's filter does **not** call any `06_build_pcm_database.py`-style database-builder script
(those exist only in the Tamil Nadu / Assam / Uttarakhand trees) — it re-implements its own
manufacturer-row loading inline.

*(Historical note: an earlier draft of this audit referred to an `until phase 4/` staging folder
containing ~15 files whose filenames did not match their content — browser-download auto-suffixing
artifacts. That folder is no longer present in the repository; the file-mislabeling hazard it
illustrated is summarised in `12_FINAL_READINESS_REPORT.md`, "Reproducibility risks".)*

## Purpose

(1) Maintain a real, cited PCM property database in the corrected 42–70°C band. (2) Filter that
database against every cluster's physical/safety/economic requirements before any ranking happens,
so the MCDM stage never has to implicitly discover an infeasible candidate through its scores.

## ✅ SUPERSEDES THE BELOW — delivery temperature corrected to match Avargani (2026-09-13 re-run complete)

The `T_DELIVERY_C` used throughout Phase 3's `L_required` formula was `50.0°C`, but Avargani et
al. (2021)'s cited 300 L/7h night-discharge capability is specifically validated **at 60±2°C
delivery** — using it at 50°C silently borrowed a number the cited paper never validated at that
temperature (see `05_PHASE_3_AUDIT.md`, "Delivery temperature corrected to match Avargani"). Fixed
in `pcm_shared_config.py`: `T_DELIVERY_C = 50.0 → 60.0`, so `Tm_target_C` rises 57.0→67.0°C and
`L_required` rises with it. **This makes every number in the "✅ VALIDATED (2026-08-31 re-run
complete)" section below stale** — that section is left in place as history, not deleted, per this
doc's own convention (see how it already treats the 2026-08-14 all-latent numbers as superseded
history rather than rewriting them).

**Validation results (2026-09-13 re-run):**

| Metric | 2026-08-31 (SHARE_PCM=0.5, T_delivery=50°C) | 2026-09-13 (SHARE_PCM=0.5, T_delivery=60°C) | Status |
|---|---|---|---|
| L_required range | 285–344 kJ/kg | **410–469 kJ/kg** | Raised (higher T_delivery → higher Q_night) |
| Primary run (κ=0.7 fixed) survivors | 4 / 7 / 5 (varies by which re-run cited above) | **0 / 0 / 0** | Back to zero — `excluded_c3_latent_heat=62` in every cluster confirms the raised ceiling, not a melting-window regression |
| Calibrated κ per cluster | 0.5 / 0.6 / 0.5 | **0.0 / 0.5 / 0.3** | Cluster 0 now bottoms out at κ=0.0 |
| Calibrated survivors | 9 / 14 / 16 (n=39 total) | **4 / 8 / 11 (n=23 total)** | Roughly halved |
| Candidate pool status | all healthy (8–20 band) | **cluster 0 `insufficient_even_at_kappa_0` (n=4, undersized), clusters 1/2 `in_band`** | Cluster 0's Top-3 now needs an explicit undersized-pool caveat |

**Key finding:** unlike the 2026-08-31 fix (which *resolved* the zero-survivor problem), this
correction *reintroduces* it at the fixed κ=0.7 threshold — expected, since raising T_delivery
raises the L_required ceiling the fixed-κ gate compares against. The κ-calibration companion pass
still recovers a usable pool for 2 of 3 clusters (in-band at κ=0.5 and κ=0.3), but cluster 0 no
longer reaches the healthy 8-survivor floor at any κ down to 0.0 — report this as a genuine
finding about that cluster's demand profile relative to its available candidates, not something to
paper over by loosening another constraint.

**Fingerprint:** 2557_3_1789246270.557 (changed from 2554_3_*; Phase 6/7/8 re-run and consistent with this fingerprint)

**Investigated 2026-09-13: is Cluster 0's `calibrated_kappa=0.0` a genuine near-zero night-heating
load, or a calibration artifact?** Checked directly rather than assumed. `L_required` for Cluster 0
is 438 kJ/kg — NOT near zero, and comparable to (in fact slightly above) Clusters 1 and 2 (427 and
443 kJ/kg). Manually re-derived: `T_mains_est_C = Ta_mean(27.13) - 2.0 = 25.13C`,
`Q_night_kJ = 300*4.186*(60-25.13) ≈ 43,800 kJ`, `L_required = 0.5*43,800/50 ≈ 438 kJ/kg` — matches
the reported value exactly, confirming Cluster 0's night-discharge load is real and substantial,
not a degenerate near-zero case.

**So why does `calibrated_kappa` bottom out at 0.0?** `calibrate_kappa_for_cluster()`'s own
`rescuable_by_kappa` flag (07_feasibility_filter.py) identifies candidates blocked ONLY by the
latent-heat constraint (c3) — i.e., candidates that already pass every OTHER constraint (melting
window, absolute band, cycling, supercooling, charging feasibility, corrosion, safety). For
Cluster 0, only **4 of 62** candidates are `rescuable_by_kappa` at all. Fully disabling c3
(kappa=0, floor collapses to the absolute minimum) can only ever rescue candidates already in that
4-candidate rescuable set — it cannot rescue the other 58, which fail on OTHER constraints
regardless of kappa. Cross-checking the exclusion breakdown: of 62 candidates, **30 fail the
melting window** (c1) and **28 fail charging feasibility** (c6, `Tm <= Tm_target_capped_C=55.5C` —
the TIGHTEST capped target of the three clusters, vs. 61.1C and 59.2C for Clusters 1/2). **This is
the real bottleneck** — Cluster 0's climate profile yields the lowest achievable worst-month
delivery temperature of the three clusters, which combined with the (Tm_target±5/+8) melting-window
rule anchored to the raised 67C `Tm_target_C` leaves very few candidates with a melting point low
enough to satisfy c6 while still falling inside the melting window. `calibrated_kappa=0.0` is
therefore **not** a calibration boundary artifact and **not** evidence of a near-zero night load —
it correctly reports that the latent-heat constraint was never the actual bottleneck for this
cluster once the other constraints are accounted for. State this explicitly in the write-up:
"Cluster 0's Top-3 rests on a genuinely narrow candidate pool driven by its low achievable
worst-month delivery temperature (melting-window + charging-feasibility overlap), not by a
latent-heat shortfall — relaxing the latent-heat floor to zero does not materially help this
cluster, which is itself informative about where this cluster's real design constraint lies."

---

## ✅ VALIDATED (2026-08-31 re-run complete) — SUPERSEDED 2026-09-13, see section above

**L_required Methodology Correction (OPTION A) validated with strong results.** Phase 3's L_required derivation was corrected 2026-08-31 to use SHARE_PCM=0.5 (literature-anchored fractional-share) instead of all-latent assumption. Phase 5 re-run shows the fix resolved the prior "0 survivors at κ=0.7" problem.

**Validation results (2026-08-31 re-run):**

| Metric | Old (2026-08-14, all-latent) | New (2026-08-31, SHARE_PCM=0.5) | Status |
|---|---|---|---|
| L_required range | 608–641 kJ/kg | 304–320 kJ/kg | **Halved ✓** |
| Primary run (κ=0.7 fixed) survivors | 0 / 0 / 0 | **4 / 7 / 5** | **Major win** |
| Calibrated κ per cluster | 0.2 / 0.3 / 0.2 | **0.5 / 0.6 / 0.5** | **In predicted 0.5–0.7 range** |
| Calibrated survivors | 5 / 8 / 7 (n=20 total) | **9 / 14 / 16 (n=39 total)** | **+95% growth** |

**Key finding:** The **primary run now produces 4, 7, and 5 survivors per cluster at the nominal κ=0.7 threshold**, where before it was zero everywhere even at maximum melting-window relaxation. This is a **materially stronger paper narrative**: you can now report "at the nominal κ=0.7 threshold, a handful of candidates pass; κ-calibration to 0.5–0.6 is what gets into the healthy 8–20 band for robust MCDM ranking" instead of "we had to relax κ to get any result."

**Fingerprint:** 2554_3_1788253415.653 (changed from 2552_3_*; Phase 6/7/8 will correctly hard-fail until re-run)

---

## PCM database status — current state (RE-RUN COMPLETE 2026-08-14 — numbers below are historic, superseded by methodology correction 2026-08-31)

**55 rows** in `PCM_Properties_55records_42_70C_dense.csv` (the current `IN_PATH` in
`PCM_data/01_preprocess.py`), up from the prior 18-row canonical file (8 Pluss savE + 10 Rubitherm
RT). Composition: 14 Rubitherm RT-line, 7 Pluss savE, 4 PCM Products Ltd (PlusICE), 5 PureTemp,
1 CrodaTherm, and 24 literature-sourced rows (n-alkanes, fatty acids, paraffin/composite blends).
This is **inside** the framework doc's 40–60-row target for the 42–70°C band (Table 5). The melting-
point band itself is densely covered, including the previously-named 55–63°C gap (RT54HC=54, RT55=55,
RT57HC=57, PureTemp 58, CrodaTherm 60/RT60/PureTemp 60, RT62HC=62, PureTemp 63). **Note**: the script's
own `literature_rows()` function (unchanged) still unconditionally appends its own 7 Singh2025
literature rows on top of the 55-row manufacturer database — the actual candidate pool this script
evaluates is **62 rows** (55 + 7), not 55. This was true before the expansion too (18+7=25) and is
not itself a bug, just worth stating precisely.

**What is still true**: every one of the 55 expanded manufacturer rows is an organic/composite PCM —
zero salt-hydrate or other inorganic rows are present (not even the old out-of-band `savE® HS36`,
which does not appear in the new dense file) — so the corrosion-veto constraint (constraint 7 below)
remains structurally inert regardless of the expansion.

**What happened in the 2026-08-14 re-run**: `PCM_Properties_cleaned_mice_pmm_detailed.csv` was
regenerated and both `07_feasibility_filter.py` and `08_mcdm_ranking.py` (Phase 6)
were successfully re-run end-to-end against the expanded database. **Two real, previously-undocumented
bugs were found and fixed to make this possible** — see the new section immediately below — before any
of the results in this file could be regenerated.

### Two blocking bugs found and fixed during the 2026-08-14 re-run

1. **Path-nesting mismatch, `PCM_data/` vs `PCM_data/PCM_data/`.** `01_preprocess.py` (and its `data/`
   output folder) live inside a doubly-nested `PCM_data/PCM_data/` directory on disk — almost
   certainly a zip-extraction artifact of the same kind noted in "A note on PCM-database provenance"
   above. `07_feasibility_filter.py`'s
   `PCM_MANUFACTURER_CSV` path (`BASE_DIR.parent / "PCM_data" / "data" / ...`), and its own inline
   comment ("matching where `PCM_data/` actually sits alongside `era5-rajasthan/`"), both assume the
   *non*-nested layout (`PCM_data/data/...`, `01_preprocess.py` directly in `PCM_data/`). This means
   `PCM_Properties_cleaned_mice_pmm_detailed.csv`, once regenerated, would land at
   `PCM_data/PCM_data/data/...` — one level away from where the feasibility filter (and the MCDM
   script) actually looks. **This is why the detailed file was "missing"** even after
   `01_preprocess.py` ran successfully: it was never missing, it was in the wrong place relative to
   what the consuming scripts expect. Fixed non-destructively (repo layout left as-is): the
   regenerated detailed CSV is copied to the `PCM_data/data/` path the consuming scripts read from,
   rather than restructuring the folder tree.
2. **`is_rt_line` column removed by the new `01_preprocess.py`, still referenced by both
   `07_feasibility_filter.py`'s `load_manufacturer_rows()` and
   `08_mcdm_ranking.py`'s `load_rich_pcm_properties()`.** The updated preprocessing script
   (rewritten for the 55-row, 6-manufacturer database) deliberately keeps the full `pcm_type` text
   instead of collapsing it to a binary Rubitherm/Pluss product-line flag (its own docstring: "Unlike
   the earlier script, [Type] is used as-is... preserving that extra chemical-family signal"). Neither
   of the two consuming scripts was updated to match, so both raised `KeyError: 'is_rt_line'` and
   could not run at all against the new detailed CSV, regardless of the path issue above. Fixed
   minimally in both files: the dropped `is_rt_line` binary flag is replaced with the real
   `manufacturer` column the new preprocessing script already provides (6 distinct values instead of
   2), which is used only for a descriptive `family` label in Phase 5 (not read by any constraint
   logic) but *is* load-bearing in Phase 6's Monte Carlo same-family donor-fallback logic — see
   `08_PHASE_6_AUDIT.md` for that distinction and an open judgment-call note (whether `pcm_type`,
   the plan doc's literal "type-class" language, would be a more faithful grouping than
   `manufacturer` for that specific fallback, deferred rather than resolved here).

Neither bug is specific to the database expansion itself — both would have blocked *any* re-run of
Phase 5/6 against a regenerated detailed file, expanded or not. They were simply never triggered
before now because the detailed file had never been regenerated since the preprocessing script itself
was rewritten.

### Imputation method (exact, not what the docstring implies)

Hand-rolled MICE-style chained-equations loop (`N_ITER=8`), `RandomForestRegressor(n_estimators=300,
max_depth=4, min_samples_leaf=2, random_state=42)` refit per numeric column per iteration, columns
processed fewest-missing-first (standard MICE heuristic). A custom PMM-*like* step follows the
forest prediction: nearest **3** real donors by prediction-space distance
(`N_DONORS=3`), combined via **inverse-distance-weighted average**, not classic single-donor PMM.
**This is a documented-vs-implemented discrepancy worth flagging**: the script's own docstring calls
the result "a REAL, previously-measured value donated from the most physically-similar PCM," but the
code produces a weighted *blend* of three real values, not a single donated real value — the output
is not itself a value any real PCM ever measured. Categorical columns (`flammability`, `appearance`)
use a directly-predicting `RandomForestClassifier`, no donor-blend step.

### Cross-series donor pool — the specific question this audit was asked to verify

**Confirmed empirically, not just from the docstring claim**: donor eligibility is governed solely
by "has a real value or not" (`train_idx = ~miss_mask`), global across the whole table (18 rows at
the time of this audit; 55 rows now) — there is no product-line filter. For properties missing across
*all* Rubitherm RT rows (e.g. `TC_liquid`, `TC_solid`, `Cp_solid`), the only *possible* real donors
were Pluss savE rows, and the actual provenance table confirms **100% of logged donors for these
properties are Pluss savE products** — e.g. RT35's `Cp_solid` donors are all savE OM/HS products.
This is the "Rubitherm-only-imputes-from-Rubitherm" problem the project's own docstrings describe.
RT60 and RT62HC have since been added in the 55-row expansion (RT58 itself was not; the closest new
entries in that gap are PureTemp 58 and RT57HC). **Re-checked directly against the regenerated
`PCM_Properties_cleaned_mice_pmm_detailed.csv` and the raw dense CSV: the pattern persists unchanged.**
All 14 Rubitherm RT-line rows — RT60 and RT62HC included — report only a single combined
`Thermal Conductivity - Both Phases = 0.2 W/mK` figure in their manufacturer datasheet; none report
`TC_liquid`/`TC_solid` separately. RT60's and RT62HC's own imputed `TC_liquid`/`TC_solid` donors
(per `05_imputation_provenance.csv`) are Literature/Pluss/CrodaTherm/PCM-Products-Ltd rows — never
another Rubitherm row. The hoped-for "adding RT60/RT62HC might have independently-reported values"
did not pan out; it was a reasonable hypothesis that this re-run disproves with data rather than
resolves in the database's favor.

## `07_feasibility_filter.py` — all 8 constraints, exact as implemented

| # | Constraint | Exact rule | Behavior |
|---|---|---|---|
| 1 | Melting window (relaxable) | `Tm ∈ [Tm_target−5, Tm_target+8]` (K), widened ±2K per round, up to 4 rounds | pass/fail |
| 2 | Absolute band | `Tm ∈ [42, 70]°C` | pass/fail |
| 3 | Latent heat floor | `L ≥ κ·L_required`, κ=0.7 fixed | pass / fail / flag_unreported |
| 4 | Cycling stability | `cycles ≥ 300` | pass / fail / **flag_unreported** (never excludes) |
| 5 | Supercooling | `Tm − Tm_freezing ≤ 8K` | pass / fail / **flag_unknown** (never excludes) |
| 6 | Charging feasibility (new) | `Tm ≤ Tm_target_capped_C` (from Phase 3, not re-derived) | pass/fail |
| 7 | Corrosion veto (new) | bare salt hydrate + cluster `HSI_sunrise` > 75th percentile, unless encapsulated | pass / not_applicable / excluded_bare_high_hsi / excluded_unverified_encapsulation |
| 8 | Safety exclusion (new) | toxic/flammable field | **flag-only in practice** — never actually excludes, since the source field is an unqualified yes/no, not a severity grade |

## The 2026-08-14 headline finding: 0 survivors at nominal thresholds — SUPERSEDED

> **Superseded by the 2026-08-31 L_required methodology correction (see "✅ VALIDATED" section
> above).** Under the corrected combined sensible+latent basis (`SHARE_PCM=0.5`), `L_required`
> dropped to ~304–320 kJ/kg and the κ=0.7 primary run now returns 4 / 7 / 5 survivors per cluster,
> not zero. The narrative in this section describes the *pre-correction* (all-latent) 2026-08-14
> state and is retained only for the audit trail.

Re-confirmed at the time directly from the then-regenerated `feasibility_survivors_rajasthan.csv`
(186 rows = 3 clusters × 62 candidates): **every single row had `survives_all = False`** at the fixed
κ=0.7 latent-heat floor. Under the *pre-correction* all-latent `L_required` derivation (626/608/640
kJ/kg ceiling for clusters 0/1/2 respectively) this was the predicted, self-flagged consequence,
against the *expanded* database's own best-case candidate. **The
best-case candidate improved but the gap is still enormous**: the single highest latent-heat value in
the 62-candidate pool is now `RT70HC` at **260 kJ/kg** (Tm=70°C), up from the pre-expansion best of
~252 kJ/kg (`C30H62`, a literature row) — runners-up are Stearic acid (259), n-Hexacosane (256),
n-Tetracosane (255), n-Octacosane (253). `0.7 × 608 ≈ 426 kJ/kg` (using the lowest of the three
clusters' ceilings) still exceeds even this improved best case by more than 1.6×. The database
expansion added real breadth and depth but did not — and structurally could not have been expected to
— close a gap this large; Phase 3's own docstring prediction holds exactly as before.

### The companion κ-calibration pass — 2026-08-14 result (pre-correction; see "✅ VALIDATED" above for current)

> The κ=0.2 / 0.3 / 0.2 calibrations in the table below are the **pre-correction** (2026-08-14)
> values. After the 2026-08-31 `L_required` correction the calibrated κ reset to 0.5 / 0.6 / 0.5 and
> the calibrated survivor pool to 9 / 14 / 16 (n=39) — see the "✅ VALIDATED (2026-08-31 re-run
> complete)" table at the top of this file. This subsection is kept for the audit trail.

`calibrate_kappa_for_cluster()` steps κ down from 0.7 to 0.0 in 0.1 increments (at the primary run's
already-relaxed melting window), targeting 8–20 survivors per cluster. **2026-08-14 result, all three
clusters healthy:**

| Cluster | Old (pre-expansion) | New (55-row database) | Status |
|---|---|---|---|
| 0 | n=5, `insufficient_even_at_kappa_0` | **κ=0.2, n=9, `in_band`** | Was undersized/unreachable → now clears the 8-survivor floor |
| 1 | κ=0.2, n=8 | **κ=0.3, n=14, `in_band`** | |
| 2 | (n=7, implied undersized) | **κ=0.2, n=16, `in_band`** | |

Total survivors at each cluster's calibrated κ: **39** (9+14+16), up from 20 (5+8+7) — nearly double,
and — the headline change — **Cluster 0 is no longer stuck at "insufficient even at κ=0."** This is
the actual input Phase 6's MCDM ranking now consumes, and every row in the regenerated
`mcdm_full_rankings.csv` (renamed 2026-09-08 from `mcdm_rankings_rajasthan.csv`) carries an updated `pcm_database_status` tag reflecting the 55-row
database (no longer `"PROVISIONAL — ~25-row..."`) — see `08_PHASE_6_AUDIT.md`.

A separate, dated bug fix remains documented in-code from before this re-run: the kappa-calibration
inequality direction was inverted in an earlier version ("FIXED 2026-08-11: an earlier version of this
loop had the inequality backwards, which counted candidates as 'admitted' at kappa values far above
their actual breakeven — caught by a direct contradiction in the output"). That fix was already in
place going into this re-run and required no further changes.

## Cross-phase provenance stamping (added 2026-08-11)

Both output files now carry an `upstream_cluster_profile_fingerprint` column (constant per file),
computed by `provenance_lib.file_fingerprint()`/`fingerprint_id()` (mtime+size+row_count of
`cluster_profiles_rajasthan.csv` at the moment this script reads it). This exists because Phase 7
caught a real bug: Phase 5's and Phase 6's outputs had been generated from two different on-disk
states of `cluster_profiles_rajasthan.csv` (different runs of `05_cluster_rajasthan.py`), causing
them to disagree cluster-by-cluster on which PCMs belonged to which `cluster_id` despite matching in
total row count. Phase 6 now reads this stamp and hard-fails (`SystemExit`, not a warning) if it
doesn't match the `cluster_profiles_rajasthan.csv` currently on disk — see `provenance_lib.py` and
`09_PHASE_7_AUDIT.md` ("Completion Report") for the full incident writeup, and `06_PHASE_4_AUDIT.md`
for the companion fix (canonical cluster relabeling) in the script that actually produces the labels.

## Corrosion veto — structurally inert on this run's data

In the pre-expansion 18/25-row database, only one row (`savE® HS36`) was salt-hydrate-typed, and it
was already excluded by constraints 1/2 regardless. **The 55-row expanded database does not change
this, confirmed by the 2026-08-14 re-run**: `Salt-hydrate-typed candidates in the database: 0` per the
script's own printed diagnostic — constraint 7 fired `not_applicable` for all 62 candidates in every
cluster (`excluded_c7_corrosion_veto=0` in all three clusters' summary rows). This constraint, while
correctly implemented, still cannot fire on Rajasthan's data. It will become meaningful only once the
database gains real salt-hydrate candidates (sodium acetate trihydrate, sodium thiosulfate
pentahydrate — a gap the 2026-08-12 expansion did not close) and/or once run against a more humid
state (Assam).

## Literature support

Framework doc §8 (Table 12) directly specifies all 8 constraints, including the three "new" ones —
the implementation matches the spec's structure closely. Avargani et al. (2021) underlies
`L_required`'s provenance (see Phase 3 audit). No independent literature source was found for the
specific κ=0.7 / cycling≥300 / supercooling≤8K numeric thresholds themselves beyond the framework
doc's own Table 12 — these read as engineering judgment calls documented in the project's own
methodology document, not independently peer-reviewed thresholds; state them as such in a write-up.

## Validation

Per-cluster audit trail (pass/fail/flag/relax status per constraint per candidate) is fully
persisted, which is itself the validation mechanism — nothing is silently dropped. The
"insufficient even at κ=0" cluster is explicitly flagged rather than silently omitted.

## Outputs

`feasibility_survivors_by_cluster.csv`, `feasibility_survivors_by_cluster_kappa_calibrated.csv`
(**renamed 2026-09-08** from `feasibility_survivors_rajasthan{,_kappa_calibrated}.csv` — Tamil
Nadu's `feasibility_survivors_by_cluster*` naming is now canonical for both states; the directory
stays flat at `era5-rajasthan/data/processed/`). `cluster_profiles_rajasthan.csv` (consumed, not
produced, here). All references in `08`–`11`, `10_recommendation_cards_rajasthan.py`,
`check_supercooling_K.py` and `check_supercooling_data.py` were updated; the `PLOTSV2/` plotting
scripts and `PLOTS_GUIDE.md` still carry the old names and need their path strings updated
separately (they are visualization scripts, excluded from the unification change).

## Dependencies

Requires Phase 4's cluster profiles (`Tm_target_C`, `Tm_target_capped_C`, `L_required_kJ_per_kg`,
`HSI_sunrise`) and the shared PCM database. Feeds Phase 6 directly and exclusively via the
κ-calibrated survivor set, and — since 2026-08-11 — Phase 6 verifies this handoff via the provenance
fingerprint stamp described above before trusting it.

## Problems / risks

- **⚠️ 2026-08-31 L_required methodology correction — Phase 5 re-run COMPLETE.** Phase 3's
  `L_required` was corrected to use `SHARE_PCM=0.5` (literature-anchored fractional share) instead of
  the all-latent assumption, halving it from ~608–626 kJ/kg to ~304–320 kJ/kg. Phase 5 has since been
  re-run against the updated signatures (fingerprint `2554_3_*`): κ reset to 0.5 / 0.6 / 0.5 (in the
  predicted 0.5–0.7 range) and the κ=0.7 primary run now returns 4 / 7 / 5 survivors. The current
  numbers are in the "✅ VALIDATED (2026-08-31 re-run complete)" table at the top of this file; the
  2026-08-14 sections below are the superseded pre-correction state. **Phases 6/7/8 re-run status is
  tracked in `08_PHASE_6_AUDIT.md`, `09_PHASE_7_AUDIT.md`, and `10_PHASE_8_AUDIT.md`.** See CLAUDE.md
  §3.1 for full methodology detail.

- **The database-size gap is closed (18/25 → 55 rows, inside the 40–60 target).** The κ=0.2–0.3
  calibrations in the 2026-08-14 sections below are pre-correction and superseded by the
  0.5 / 0.6 / 0.5 values in the "✅ VALIDATED" table above.
- Constraint 8 (safety) never excludes anything in practice given current data sparsity — flagged
  correctly by the code itself, but worth stating plainly in a write-up rather than implying safety
  screening is currently doing real work.
- No `encapsulation` column exists anywhere in the database yet — constraint 7's
  "unless encapsulated" branch is untestable until that field is populated.
- Two blocking bugs (path-nesting, missing `is_rt_line` column) had to be fixed before this re-run
  could execute at all — see the dedicated section above. Both are now fixed in
  `07_feasibility_filter.py` and `08_mcdm_ranking.py`; the underlying
  `PCM_data/PCM_data/` nested-folder layout on disk was left as-is (fixed via a non-destructive file
  copy instead), so a future contributor regenerating the detailed CSV from scratch must remember to
  copy it from `PCM_data/PCM_data/data/` to `PCM_data/data/` (or fix the path properly) before
  re-running Phase 5.

## Status

**COMPLETE as implemented. PCM database prerequisite COMPLETE (55 rows, inside the 40–60 target).
Phase 5 re-run against the 2026-08-31 corrected `L_required` is COMPLETE** — the current result is the
"✅ VALIDATED (2026-08-31 re-run complete)" table at the top of this file: κ=0.7 primary run returns
4 / 7 / 5 survivors, κ-calibration (0.5 / 0.6 / 0.5) yields 9 / 14 / 16 (n=39). The 2026-08-14
sections in the body are the superseded pre-correction (all-latent, 0-survivors-at-κ=0.7) state,
retained for the audit trail. Downstream Phase 6/7/8 re-run status and the physics-validation result
are tracked in `08_PHASE_6_AUDIT.md`, `09_PHASE_7_AUDIT.md`, and `10_PHASE_8_AUDIT.md` — each of
those still carries its own staleness banner for the 2026-08-31 correction.
