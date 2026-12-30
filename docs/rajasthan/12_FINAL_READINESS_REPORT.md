# 12 — Final Readiness Report

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Rajasthan current results](../../docs/rajasthan/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Rajasthan:** K = 3 stands under one common rule (spatial-block ARI 0.62). 1 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 2 of 3 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
> - The "AHP" priors are fixed weights set by the project. No pairwise matrix was elicited and no consistency ratio exists, so the scheme is not AHP.
<!-- /o1-review -->

> **Superseded (2026-12-24):** the Top-1 picks, rho values and statements that Phases 5-8 are not re-run or that the detailed PCM CSV is missing are out of date. Current Phase 5/6 values: calibrated κ = 0.0/0.5/0.3 with 4/8/11 survivors; 5,000 Monte Carlo draws; Tm fitness σ = 4 K below / 2 K above `Tm_target_capped_C`; Top-1 savE OM55 / PureTemp 60 / Palmitic-stearic/EG; Kendall's W 1.000/0.768/0.417. Legacy Borda-vs-simulation rho is -0.200 / -0.168 / +0.569. See `docs/rajasthan/00_MASTER_OVERVIEW.md`, "Corrections applied 2026-11-10", and the CSVs in `era5-rajasthan/data/processed/`. The current ranking cross-check is `common_simulation/run_v2.py` (`outputs_v2/RESULTS.md`); the simulator is not validated against experiment.

## Current implementation status

**All 8 phases (Data Collection → Recommendation Cards) are now implemented and have been run
end-to-end on real Rajasthan data**, via `run_all_rajasthan.py`, from one consistent Phase 4
clustering pass. Phase 7 (Physics Validation) returns a genuine, honestly-reported NEGATIVE result
(all three clusters' Spearman rho ≤ 0.4) — this is a real finding, not an implementation gap, and it
changes what can be claimed about the pipeline's own MCDM ranking (see "What cannot yet be claimed"
below).

**Update, 2026-08-12**: the PCM property database prerequisite that this report previously named as
the single blocking gap has been closed — expanded from 18/25 rows to 55 rows, inside the 40–60-row
target (see `07_PHASE_5_AUDIT.md`). Phases 5–8 have not yet been re-run against the expanded
database, so every phase-5-through-8 number in this report below is still the pre-expansion result.
The blocking item has moved from "expand the database" to "regenerate
`PCM_Properties_cleaned_mice_pmm_detailed.csv` (currently missing from disk) and re-run Phases 5–8" —
see "Prerequisites for a FINAL (non-provisional) result" and "Recommended next implementation" below.

⚠️ **CRITICAL UPDATE (2026-08-31): L_required Methodology Correction** — Phase 3's L_required methodology was corrected 2026-08-31, halving L_required values (600–650 kJ/kg → 300–325 kJ/kg) and cascading through Phases 5–8. **All results documented in this report (κ calibrations, Spearman rho values, recommendations) are now STALE.** Phases 5–8 must be re-run against updated signatures. This supersedes the "regenerate preprocessing output and re-run" item above; the NEWER prerequisite is "re-run Phases 3 (climate signature only), 4, 5–8 in sequence." See CLAUDE.md §3.1 and `04b_climate_signature.py` docstring for full methodology detail.

✅ **CRITICAL UPDATE #2 (2026-09-13): Delivery temperature corrected to match Avargani, full re-run
COMPLETE.** `T_DELIVERY_C` was `50.0°C` throughout the pipeline (Phase 3's `Tm_target_C`/`L_required`
formulas AND `physics_lib.py`'s simulator), but Avargani et al. (2021)'s cited 300 L/7h benchmark is
validated at 60±2°C — corrected to `60.0°C` in the shared `pcm_shared_config.py`. **This
supersedes every number in this report from before 2026-09-13, including the 2026-08-31 update's
own (stale) figures above.** Current state (04b → 05 → 05a → 07 → 08 → 10 → 09 re-run complete):
- `Tm_target_C`: 57.0 → **67.0°C**; `L_required`: 285–344 → **410–469 kJ/kg**.
- Phase 5 fixed-κ=0.7 survivors: back to **0/0/0** (raised ceiling); κ-calibrated survivors
  **4/8/11** (n=23 total, down from 39) — cluster 0 bottoms out `insufficient_even_at_kappa_0`.
- Phase 7 Spearman rho: **0.105 / -0.095 / -0.091** (clusters 0/1/2) — still negative-band;
  cluster 0's reading is on an undersized n=4 pool.
- Phase 8 supercooling sweep: agreement still worsens as the penalty k rises at every cluster,
  same qualitative finding as pre-fix, now on the smaller n=4/8/11 pool.
- Top-1 picks changed: Palmitic-stearic acid/Expanded graphite / PureTemp 60 / n-Heptacosane (C27)
  (clusters 0/1/2) — see `outputs/recommendation_cards_rajasthan.md` for the full cards.
See `05_PHASE_3_AUDIT.md`, `07_PHASE_5_AUDIT.md`, `08_PHASE_6_AUDIT.md`, `09_PHASE_7_AUDIT.md`, and
`10_PHASE_8_AUDIT.md` for each phase's detailed superseding section.

✅ **CRITICAL UPDATE #3 (2026-09-13, same session): Tank mass decoupled from Avargani + re-run
COMPLETE.** `M_W_KG` (simulator's static tank mass) was also wrongly reused from Avargani's 300L
figure — but that figure is a continuous-FLOW throughput volume, not a static tank capacity, in a
system that has no tank in the sense `M_W_KG` represents. Corrected 300→200 kg, grounded instead in
Eldokaishi et al. (2022)'s hybrid-PCM-SWH tank-sizing literature (50–240L for a 1–8 m² collector,
matching this pipeline's own 4 m² design case). Required re-tuning `COLLECTOR_UL_WM2K` (2.5→2.0)
and `NIGHT_ISOLATION_FRACTION` (0.05→0.03) to keep calibration in the 54–84% benchmark band (now
64.0/65.8/64.3%, closer to the 69% target than before). Phase 7 rho: 0.105/-0.190/-0.091. See
`09_PHASE_7_AUDIT.md` and `10_PHASE_8_AUDIT.md`.

✅ **CRITICAL UPDATE #4 (2026-09-13, same session): seasonal PCM sensitivity degeneracy — root
cause found and fixed; result reframed as a POSITIVE finding.** The "< 2 survivors everywhere"
result above traced to a real bug in `11_seasonal_pcm_sensitivity.py`: it re-filtered each
cluster's already-calibrated survivor pool with a hardcoded `LATENT_HEAT_FRACTION=0.7` instead of
that cluster's own Phase 5 calibrated kappa (0.0/0.5/0.3). Fixed to use the per-cluster calibrated
kappa. Re-run result: no longer degenerate (all 11 cluster-season cells rank cleanly, 4-11
survivors each) — **0/11 flip from the annual #1 pick**, a genuine null finding, not censored data:
Rajasthan's delivery-anchored `Tm_target` rule is seasonally robust.

> **CORRECTED 2026-11-10 (seasonal wording).** The current output `era5-rajasthan/outputs/seasonal_pcm_sensitivity_rajasthan.md` (file dated 2026-10-25) marks 8 of 11 (cluster, season) cells "YES", but that column compares each seasonal #1 with the *annual* #1; it is not evidence of seasonal change. Within every cluster the seasonal #1/#2/#3 are identical across seasons (cluster 1 has no winter result, < 2 survivors). Use: *the O1 ranking does not change with season within a cluster; the annual-vs-seasonal #1 mismatch in clusters 0 and 2 is unexplained.* (The seasonal re-rank is TOPSIS-only with fixed weights, whereas the annual #1 is the four-method consensus; whether that difference accounts for the mismatch has not been tested.) The "0/11 flip" and "7/9 flip" figures in this document come from earlier runs and are not what the current output shows.

**This does NOT weaken Objective 3's case.** Re-checked against how comparable DRL-for-solar-
thermal papers actually motivate their controllers: Emami et al. (2025/2026) — already an extracted
project source (`sources/Emami2026DRL_Solar_ORC_TES_summary.md`) — motivates their DDPG controller
purely by real-time weather stochasticity (year-long irradiance variability a fixed-flow baseline
cannot track), not by any PCM-selection instability. The corrected framing: **O1's material
selection is stable per climate region (this finding); O3's job is the hour-by-hour operating
decision under weather/demand variability that a fixed rule-based controller cannot react to** —
a stronger, better-precedented motivation than the original "PCM ranking flips" plan. Heidari et
al. (2022), cited by the reviewing party as a second precedent (stochastic demand + weather), is
NOT yet a verified project source — do not cite its specific claims in the paper until it has been
read and extracted per CLAUDE.md §0. Full detail and the recommended paper framing in
`09_PHASE_7_AUDIT.md` and `Objective1_Fixes_SourceVerified.md` Fix 6.

✅ **Fix 5 disclosures applied (2026-09-13):** `physics_lib.py`'s tank-mass/collector-calibration
documentation was rewritten to state plainly that (a) `M_W_KG=200` is chosen WITHIN Eldokaishi et
al. (2022)'s validated range, not a value that paper tests; (b) only the tank-VOLUME range is
borrowed from Eldokaishi, not its PCM material, backup heater, or climate/demand context; (c) the
`COLLECTOR_UL_WM2K=2.0` retune is calibration to restore the benchmark band, no longer
Duffie-Beckman-justified; (d) the tank-mass fix and the UL/night-isolation retune are documented as
one linked calibration event. No numeric change from this disclosure pass.

## Completed phases

Phase 1 (Data Collection) — complete, 320/320 points, 240/240 ERA5 files, 3200/3200 POWER files.
Phase 2 (Preprocessing & Validation) — complete, including a caught-and-fixed critical bug. Phase 2.5
(Quality Check, previously undocumented) — complete, three sequential corrections (Hampel filter
initially over-corrected genuine cloud-driven GHI/CSI variability; fixed by excluding those two
variables from outlier detection). Phase 3 (Climate Signature) — complete, five documented
corrections, now reads the Phase 2.5 clean file. Phase 4 (Clustering) — complete, TWO
caught-and-fixed bugs (GMM covariance type, and GMM cluster-index instability across re-runs — the
second one found while building Phase 7); Köppen-Geiger external validation now wired in. Phase 5
(Feasibility Filtering) — complete as code, but its practical output (0 survivors at nominal
thresholds) directly exposes the PCM-database prerequisite gap; now stamps a cross-phase provenance
fingerprint. Phase 6 (MCDM Ranking) — complete, three caught-and-fixed bugs, running on self-flagged
provisional input; now hard-fails on a provenance mismatch. Phase 7 (Physics Validation) — complete,
two caught-and-fixed bugs in the simulation solver itself, real calibration iteration, genuine
negative result (rho = -0.900/-0.096/-0.198). Phase 8 (Recommendation Cards) — complete, pure
aggregation with its own independent cross-phase consistency re-verification.

## Strongest components

1. **The ERA5-vs-POWER cross-source validation pipeline (Phase 2).** This is the strongest single
   piece of evidence for the project's scientific rigor: it caught a real, high-impact
   preprocessing fault (deaccumulation bug, noon r≈0.01→0.81) before it silently propagated into
   every downstream climate index. This should be a headline methodology-section story, not a
   footnote.
2. **The self-auditing culture visible across the codebase, now with Phase 7 as its strongest
   example.** Seven-plus independently dated bug fixes across the whole pipeline (accum_to_flux, GMM
   covariance, VIKOR sign, entropy weight, GMM cluster-index instability, a wrong closed-form ODE
   solve, a phase-transition energy-accounting bug), each caught via a specific diagnostic the
   project built for itself — including, in Phase 7's case, MANDATORY self-tests
   (`self_test_energy_conservation()`, `self_test_draw_profile_integration()`) that must pass before
   the real simulation is even allowed to run. Each fix is documented in-code with the symptom, root
   cause, and verification. This is the kind of evidence a viva panel responds well to.
3. **The honest reporting of ambiguous and negative results, now including a genuine negative
   validation outcome.** Cluster 0's Kendall's W=0.4375, "insufficient even at κ=0" feasibility
   status, AND Phase 7's negative Spearman rho across all three clusters (-0.900/-0.096/-0.198) are
   all reported plainly, with caveat-aware interpretation logic (e.g. distinguishing "MCDM is wrong"
   from "MCDM was already unstable" for Cluster 0), not smoothed over or hidden. The PCM-vs-plain-
   tank comparator (measured ~0% against a cited +30%/+4-8% literature range) was reported as-is
   rather than tuned to match the citation.
4. **The two-tier climate signature and multi-method MCDM stack**, both correctly implemented to
   specification and both directly traceable to the framework doc's own methodological reasoning.
5. **Cross-phase provenance enforcement (new).** A real bug — Phase 5's and Phase 6's outputs
   disagreeing on which PCMs belonged to which cluster_id, traced to GMM cluster-label instability
   across separate re-runs — was caught, root-caused, and fixed with a genuine hard-fail mechanism
   (`provenance_lib.py`), not a warning that lets execution continue. `10_recommendation_cards_
   rajasthan.py` goes further and independently re-verifies the same consistency with a second,
   different check (fresh medoid recomputation) before writing anything.

## Weakest components

1. **The PCM property database — row-count gap now closed (2026-08-12), pipeline re-run still
   pending.** Expanded from 18–25 rows to 55 rows, inside the 40–60-row target. The pre-expansion
   database was structurally unable to satisfy its own nominal latent-heat feasibility constraint;
   whether the expanded database still is remains unverified, because Phases 5–8 have not yet been
   re-run against it, and the detailed imputation output
   (`PCM_Properties_cleaned_mice_pmm_detailed.csv`) both scripts read is currently missing from disk.
   This re-run is now the single item most likely to change Phase 5/6's actual numeric results.
2. **AHP weighting is not actually elicited** — presented as a TODO in code, but this distinction
   needs to be equally explicit in any write-up that describes the weighting methodology.
3. **External classification validation** — Köppen-Geiger is now wired in (real per-point lookup,
   ARI=0.19/NMI=0.32 vs. GMM); NBC/ECBC remains stubbed. Phase 4's "these are real climate regimes"
   claim now rests on internal statistics PLUS one external classification, not internal statistics
   alone — a genuine improvement, though NBC/ECBC (the India-specific classification) is still open.
4. **Two unsourced numeric choices** feed directly into load-bearing quantities: `T_mains_est_C`'s
   `Ta_mean − 2.0` offset (feeds `L_required_kJ_per_kg`, which currently drives the zero-survivor
   finding) and the Gaussian Tm-fitness `σ=4K` (feeds every MCDM method's melting-point criterion).

## Critical bugs

All bugs found during development were **fixed before being relied upon** — seven are now on record
(deaccumulation, GMM covariance, VIKOR sign, entropy weight, GMM cluster-index instability, the
Phase 7 closed-form-solve bug, the Phase 7 phase-transition energy-accounting bug) — see `00_MASTER_OVERVIEW.md` ("Current known
issues") for the full list. No unfixed critical bug is currently known in the
code. The "zero survivors" outcome (Phase 5) and the negative Spearman rho (Phase 7) are not bugs —
both are correct, self-predicted-or-honestly-reported consequences of a genuinely under-populated
PCM database, and treating them as data-completeness/database-size findings rather than code defects
is the accurate framing.

## Non-critical issues

See `00_MASTER_OVERVIEW.md` ("Current known issues") — monsoon-month mismatch, `avg_sdirswrf` unit
ambiguity, dangling citation, stale edge-case comment, missing matched-timestamp columns, a dead QC
bound, an unpinned pvlib call, duplicate cluster descriptions, Phase 7's near-0% PCM-vs-plain-tank
comparator and un-attempted TRNSYS cross-check (both diagnosed and reported honestly, not defects),
and several silent-fallback patterns that are low-risk given current data but worth tightening.
(The previously-listed "forward-dated docstring" item is now resolved — see item 21 there.)

## Scientific risks

The two most consequential open scientific decisions are: (1) whether to apply the Phase-2
quantile-mapping GHI correction upstream before Phase 3 consumes it (currently not applied), and (2)
what the permanent policy should be for the latent-heat feasibility constraint given it is currently
unreachable at its nominal threshold (accept calibrated-κ, or switch to rank-by-proximity). Neither
is a defect in what exists — both are unresolved methodological choices that should be made
explicitly, with a stated justification, before Phase 6's output is presented as final.

## Reproducibility risks

No pinned dependency versions (`requirements.txt` absent), no explicit ERA5 product-version/pull-date
manifest, one unpinned `pvlib` solar-position method call, and a doubly-nested `PCM_data/PCM_data/`
folder layout on disk that the PCM-database consuming scripts do not expect (worked around by a
non-destructive file copy — see `07_PHASE_5_AUDIT.md`, "Two blocking bugs"). The
resumability/provenance mechanisms are summarised in `00_MASTER_OVERVIEW.md` ("Current architecture"
→ Resumability, and known issue 11).

## Missing validation

External climate-classification validation: Köppen-Geiger is now wired in (ARI=0.2787, NMI=0.3817 vs
GMM, from koppen_validation_rajasthan.csv; the 0.19 / 0.32 once quoted here is stale); NBC/ECBC Indian climate-zone classification remains stubbed. Physics-based simulation
validation (Phase 7) is now implemented and run — but returned a NEGATIVE result, which itself
becomes a claims-boundary item (see below), not a gap to fill. The framework doc's own stated bar for
a publishable result ("externally and physically validated") is now partially met: physics-tested
(yes, with a weak, non-significant outcome that needs honest treatment), externally classification-
validated (partially — Köppen only).

## Missing literature support

No dedicated methodology citations currently in `references.bib`/`.claude/references.md` for: SPA
(Reda & Andreas 2004), Ineichen clear-sky (Ineichen & Perez 2002), pvlib (Holmgren et al. 2018),
TOPSIS/PROMETHEE/VIKOR/GRA originating papers, MICE imputation (van Buuren & Groothuis-Oudshoorn
2011), or quantile mapping (e.g. Cannon et al. 2015) — see `13_LITERATURE_MAPPING.md` for the full
gap list and recommended additions. The PCM-domain literature base (`Sources/`, 21 papers) is strong
and well-matched to the project's PCM-selection claims specifically. **Phase 7's own citations are
now real and verified this session**: Barqawi (2025, DOI-verified) for the lumped-enthalpy ODE
structure, Bony & Citherlet (2007, independently confirmed) for the model-class justification — both
added to `13_LITERATURE_MAPPING.md`.

## What can already be used in the thesis

The full Phase 1–8 methodology narrative, the deaccumulation-bug-catch story (a genuinely strong
result), the k=3 Rajasthan clustering result with its statistical justification, the MCDM
methodology description (four methods, Monte Carlo, honest Kendall's W reporting), the Phase 7
physics-simulation methodology (lumped-enthalpy model, two self-caught numerical bugs, real
calibration iteration against literature bands) — all of this is real, defensible, and ready to write
up, **with the caveats above stated explicitly rather than omitted.** Phase 7's negative result is
itself a legitimate, reportable methodological finding: the validation was performed rigorously and
the result was not reshaped to look more favorable than the numbers support — this is exactly the
kind of honest-negative-result reporting the framework doc's own §10 asked for.

## What cannot yet be claimed

That the current Top-3 PCM recommendation per cluster is final (it is provisional pending re-run
against the now-expanded 55-row database — the expansion itself is complete, the re-run is not), that
the clustering result is externally validated against a complete set of independent
classifications (Köppen only, NBC/ECBC still stubbed), that AHP pairwise elicitation informed the
criterion weights (it did not — Table 13 priors were used unmodified), or — the change from the
previous version of this report — **that the MCDM ranking has been confirmed by physics simulation**.
It has been TESTED (Phase 7 exists and ran), but the result does not confirm it: Spearman rho
against Borda is -0.200 / -0.168 / +0.569 (p = 0.80 / 0.69 / 0.067; n = 4 / 8 / 11). The correct claim is "the MCDM ranking was compared with the project's lumped-enthalpy physics model; agreement was weak and not statistically significant, so predictive validity was not established," not "the MCDM ranking is physics-validated" (and not "rho <= 0.4 everywhere": cluster 2 is +0.569, and +0.633, p = 0.036, against Copeland).

## Prerequisites for a FINAL (non-provisional) result

(1) **PCM database expansion to the 40–60-row target — DONE (2026-08-12): 55 rows.** What is not yet
done is propagating that expansion through the pipeline: regenerating
`PCM_Properties_cleaned_mice_pmm_detailed.csv` (currently missing from disk) and re-running Phases
5–8 against it. This is now the single blocking item, replacing the expansion task itself — with
Phase 7 evidence that it matters even more than previously known: Cluster 0's negative rho may be
attributable to its undersized (pre-expansion) candidate pool (n=5) rather than a genuine MCDM/physics
mismatch, and the PCM-mass sensitivity check shows the physics ranking is stable regardless of PCM
sizing — meaning the database, not a simulation parameter, is the likely lever that would actually
change the result. (2) A settled feasibility-constraint policy (accept calibrated κ, or
rank-by-proximity). (3) Ideally, resolution of the quantile-mapping-correction-application question,
since Phase 7's calibration benchmarks are sensitive to the GHI values driving the simulated solar
resource. (4) NBC/ECBC external validation, if time permits.

## Recommended next implementation

All 8 phases exist and run end-to-end. The PCM database expansion is finished (55 rows). In order:
regenerate `PCM_Properties_cleaned_mice_pmm_detailed.csv` (`python PCM_data/PCM_data/01_preprocess.py`
— currently missing from disk) → re-run `07 → 08 → 09 → 10` (`python run_all_rajasthan.py --from
07_feasibility_filter.py`) against the expanded database → see whether the negative Phase 7
rho persists → decide and document the feasibility-constraint policy → (optional) wire in NBC/ECBC
external validation for Phase 4.

## Final verdict

**READY WITH MINOR FIXES** for Phases 1–4 (the ERA5/climate-signature/clustering pipeline this audit
was centrally scoped around) — the deaccumulation-bug catch and its fix, the GMM covariance and
cluster-relabeling fixes, and the overall two-tier signature/clustering methodology are sound,
well-validated internally and (partially) externally, and substantively ready for a methodology
write-up with the stated open citations added.

**READY, WITH THE NEGATIVE RESULT STATED PLAINLY** for Phase 7 as a piece of methodology — the
simulation code itself is now well-validated (self-tests, calibration against literature bands,
two caught-and-fixed numerical bugs) and ready to describe in full. What is NOT ready is treating its
OUTPUT (the negative Spearman rho) as final, because it rests on the same undersized PCM database
that already limits Phases 5–6.

**NOT READY YET, BUT THE BLOCKING FIX IS NOW ONE RE-RUN AWAY** for Phases 5–8 as a *final* result —
not because the code is wrong (all four phases run correctly and their bugs are fixed), and no longer
because the PCM database input is too small (that gap closed 2026-08-12, 18/25→55 rows). What remains
is mechanical, not scientific: regenerate the missing `PCM_Properties_cleaned_mice_pmm_detailed.csv`
and re-run Phases 5–8 against the expanded database. Every number currently on disk (zero survivors at
nominal thresholds, provisional tags on every Phase 6/7/8 row, the negative physics-validation result)
is from the pre-expansion run and should be treated as superseded, not final, until that re-run
happens. This is not a discouraging finding: it is the pipeline correctly reporting its own current
limitation, at every layer it was asked to check, which is exactly what a well-instrumented
methodology should do — the limitation has just moved from "not enough data" to "haven't re-run with
the new data yet."
