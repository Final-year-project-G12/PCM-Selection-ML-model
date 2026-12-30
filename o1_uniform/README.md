# Objective 1: the uniform pipeline (2026-12-30)

This folder is the current Objective 1 selection pipeline for all four states. The per-state `07`, `08`,
`09` and `10` scripts and their outputs are **legacy**: kept unchanged for comparison and for Paper 1087,
which is frozen on the old results. Phases 1-5 (download, preprocessing, signatures, clustering) still come
from the per-state folders, except Uttarakhand's features and regimes, which are built here.

## Run

    python uk_regimes.py            # Uttarakhand features and K rule
    python run.py <state> <deliveryC>   # filter, ranking, Monte Carlo
    python simulate.py              # common-plant simulation (SIM_PROTOCOL.md)
    python compare.py               # outputs/BEFORE_AFTER.md
    python make_docs.py             # docs/<state>/OBJECTIVE1_CURRENT.md, banners on older docs

Current results per state: [Rajasthan](../docs/rajasthan/OBJECTIVE1_CURRENT.md), [Tamil Nadu](../docs/tamilnadu/OBJECTIVE1_CURRENT.md), [Uttarakhand](../docs/uttarakhand/OBJECTIVE1_CURRENT.md), [Assam](../docs/assam/OBJECTIVE1_CURRENT.md).

Settings: `o1_config.py`. Results: `outputs/`. Before/after report: `outputs/BEFORE_AFTER.md`.
Old results snapshot: `../_baseline_2026-12-30/`.

## Common method

| Item | Value |
|---|---|
| Melting target | delivery + 7 K, capped by worst-month clearness |
| Draw, PCM mass, PCM share | 175 L/day, 30 kg, 0.5 |
| Mains water | equal to daily air temperature |
| Database | 58 materials (55 manufacturer + 3 literature) |
| Filter | melting window, 42-70 C band, charging cap, latent floor (kappa 0.7 stepped down until 8 pass, never below 100 kJ/kg) |
| Criteria | 7: melting fitness (4 K below / 2 K above), latent heat, volumetric latent heat, conductivity, cycling, supercooling, corrosion |
| Ranking | TOPSIS, PROMETHEE II, VIKOR, GRA (min-max first), Borda |
| Monte Carlo | 5000 draws, concentration 25, latent 5 %, conductivity 10 %, melting 1 K |

## Remaining differences between states

| Difference | Values | Why it is kept | Evidence |
|---|---|---|---|
| Delivery temperature | RJ, TN 60 C; UK, AS 50 C | **User decision.** Climate supports it only partly | Worst-month charging ceiling at 60 C delivery: RJ 55.5-61.1, TN 61.1-61.9, AS 58.1-58.5, UK 54.3-58.3 C (target 67). The ranges overlap, so this is not a clean climate split |
| Number of regimes | RJ 3, TN 3, UK 2, AS 4 | Data | Same rule in all four (PREREGISTRATION_v3 section 4) |
| Climate values, mains temperature, capped target, required latent heat | per regime | Physics and data | `outputs/<state>/d*/design_basis_and_pool.csv` |
| Latent-floor kappa actually reached | 0.4-0.6 at headline; 0.0 in several regimes at 45 C | Same rule, different candidate supply | same files |
| Signature definitions used for RJ, TN, AS clustering | built with each state's old design values (AS 50 C and 6 K) | Clustering was not re-run; labels unchanged | only Uttarakhand was rebuilt |
| State extras (mains sensitivity, quality checks, seasonal analysis, cards) | per state, legacy | Not part of the ranking | |

**Cross-state comparisons between the 60 C states and the 50 C states are not like for like.**

## Limits

- **No literature source** for: 7 K approach, 30 kg PCM, 175 L/day, latent-floor rule, mains rule, dropping thermal margin.
  The 175 L/day figure was derived as a 45 C equivalent; at 60 and 50 C it is just a heavier load.
- 60 C rests on Chopra 2023 (evacuated tubes, design assumption). 45 C rests on Zhou 2022 (China). 55 C on a worked example and simulation set-points.
- The simulator is **unvalidated**. All PCM gains are 1.4-3.8 % of demand at headline, and every
  new-versus-old Top-1 difference is under 1 % of demand, so the protocol reads them as no meaningful difference.
- The new rank 1 is the simulation-best of the new Top-3 in 7 of 12 regimes.
- Supercooling changes a gain by up to 31 kWh/yr (comparable with the gains); no gain turned negative.
- Uttarakhand regime 0 rank 1 is unstable (in the Monte Carlo Top-3 in 47 % of draws).
- Not run: recommendation cards, seasonal analysis.
- Objectives 2-4 still use the **old** shortlists. They differ for RJ regimes 0 and 2, every TN and AS regime, and all of Uttarakhand.

## Mains water sensitivity

    python run.py <state> <deliveryC> <K>   # K = -6 or 2, writes d<delivery>_mains<K>/
    python simulate.py <K>                  # writes outputs/sim_mains<K>/

- Mains water sensitivity (air − 6 °C and air + 2 °C, headline delivery): rank 1 is unchanged in 20 of 24 regime cases. All four Assam regimes keep the same Top-3.
- Rank 1 changes in Rajasthan regime 0 (PureTemp 53 to RT54HC, both offsets), Tamil Nadu regime 2 at + 2 °C (n-Heptacosane to PureTemp 60) and Uttarakhand regime 0 at + 2 °C (savE OM49 to savE OM46). Tamil Nadu regimes 0 and 2 keep only one of three at + 2 °C.
- Simulated PCM saving for the new Top-3 is 0.9–2.9 % of demand at air − 6 °C and 1.5–4.2 % at air + 2 °C; no case turns negative.

Per-state tables are in `docs/<state>/OBJECTIVE1_CURRENT.md`.
