# Open issues and improvements (2026-12-24)

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Rajasthan:** K = 3 stands under one common rule (spatial-block ARI 0.62). 1 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 2 of 3 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - **Tamil Nadu:** K = 3 stands under one common rule (spatial-block ARI 0.48). 3 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 3 of 3 regimes. In the common plant the consensus Top-1 adds information over: random feasible, tm closest.
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
<!-- /o1-review -->

From a read-through of the source papers and project docs by parallel agents. **Checked** = confirmed against code or paper text. **Reported** = from an agent's reading, not re-verified. No code was changed for any of these.

## Fix first (affect reported results)
1. **Fixed 2026-12-24. Uttarakhand Monte Carlo noise bug** (`09b_monte_carlo_stability.py` added kelvin-scale noise to the 0-1 melting-point fitness). Re-run; the old output is kept as `monte_carlo_stability_pre_noisefix_2026-12-24.csv`. The nominal Top-1 is still fragile (Top-3 in 23-29% of draws), mainly because of cycling-score noise (`09c_monte_carlo_ablation.py`).
2. **Checked. The 60 C delivery basis rests on a misread source.** Avargani et al. (2021) give "about 300 L at 60 C" from a CFD study with water flowing from the collector over 7 h of operation. It is not a tested overnight discharge. The review shows 45, 50 and 60 °C (`OBJECTIVE1_REVIEW_RESPONSES.md`); existing outputs keep their basis. `pcm_shared_config.py` calls it validated; `T_DELIVERY_C`, `L_required` and `TM_target` depend on it. Re-basing changes rankings (a user decision).
3. **Checked. Collector input is horizontal irradiance.** The O2 `tank_model.py` files use `I_t = GHI_Wm2`. IS 12976:2023 cl. 4.1.2 sets the collector at a tilt. Add a tilted-plane model or state the limitation. A tilted case was run as a sensitivity in `common_simulation/v3_sim.py`; the O2 models are unchanged.
4. **Checked. Assam regimes C1 and C2 use identical weather.** NASA POWER files for ASP_0005 and ASP_0039 are identical (2016, 2020, 2025 compared). Their simulations are not independent.

## Code
5. **Checked. GRA has no normalisation step** (Rajasthan, Tamil Nadu, Assam `08_mcdm_ranking.py`; see `common_simulation/DISAGREEMENTS_v2.md` item 9).
6. **Checked. Tamil Nadu legacy settings:** `10_physics_validation.py` uses 50 C delivery (shared config 60); `11_seasonal_pcm_sensitivity.py` uses a fixed 0.7 fraction.
7. **Checked. DNI is computed as GHI/cos(SZA)** when no direct-beam field is present (Rajasthan shown), so DHI is zero. Do not use those columns.
8. **Checked in part. Radiation timing:** Assam aligns ERA5 and POWER to the hour intervals; Rajasthan `02_combine` computes solar position at the end label. Effect on rankings untested.
9. **Reported. `CCI`** (`era5-rajasthan/02b_build_daily_aggregates.py:251`) is a correlation, while the plan defines it as the longest cloudy run.
10. **Reported.** `CYCLING_MIN = 300` is under one year of daily cycles; test a higher threshold and 3-9 % latent-heat derating.
11. **Reported.** No `requirements.txt`; `run_all_assam_v2.py --from X` without `pipeline` runs nothing.

## Method and evidence
12. **Run 2026-12-24, failed.** The comparison with the Nallusamy data in Fetsov et al. (2023) section 4.3 did not meet 3 K and 10 % stored energy (`common_simulation/outputs_v3/nallusamy_errors.csv`). The simulator remains unvalidated.
13. **Storage size:** 100 L for 100 L/day is below the 1.5-2 x daily use in IS 12976:2023 cl. 4.2. Run 150-200 L or declare it.
14. **O2:** no cost or payback analysis found. **O3:** consider a differential or proportional-flow baseline. **O4:** the hold-time statement rests on melting data only; no freezing data.
15. **Citations:** do not use Abdelsalam 2020 to support `SHARE_PCM = 0.5`; do not quote Mohammed 2025 or Rajamurugu 2025 numbers without checking the primary source. Several `.claude/Sources/*_summary.md` files contain claims their papers do not support.

## O3 and forecasting (added after the last agent reported; in `solar-pcm-control--Objective3`)
16. **Reported. The forecaster did not pass its release test** (`rajasthan/results/forecast/anen_release.json`: skill against smart persistence -0.129 to +0.082 at t+1..t+6, lower bounds below 0). The effective fallback is smart persistence; say so wherever AnEn is described.
17. **Reported.** Tamil Nadu O3 used one training seed (`tamilnadu/docs/METHODOLOGY_AND_FINDINGS.md`). Use at least three.
18. **Reported.** `docs/Literature Review.md` line on Biemann: the algorithms compared were SAC, TD3, PPO and TRPO.
19. **Reported.** The Nems et al. (2025) PDF in `.claude/Sources` is corrupt; download it again before citing it further.
