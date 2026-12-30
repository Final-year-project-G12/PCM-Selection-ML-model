# 07 — Phase 5 Audit: Curated PCM Property Database

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

> **Superseded (2026-12-24):** this file describes an earlier Assam chain. Current Assam Objective 1 is K = 4 on 80 points: see `era5-assam/README.md` and `era5-assam/docs/`. Rank-agreement values here are legacy; current cross-check: `common_simulation/outputs_v2/RESULTS.md` (simulator not validated). Kept as a historical record.

**Script**: `06_build_pcm_database_final.py` (writes `pcm_database_final.csv`, 58 rows; the
non-final `06_build_pcm_database.py` writes the separate, superseded `pcm_database_assam.csv` and
still crashes with `KeyError: 'is_rt_line'` on the current source CSV, which has no `is_rt_line`
column — it is not the script that produces the final database described below)

**Status**: COMPLETE (Authoritative Final)

---

## Final Curated PCM Database (`pcm_database_final.csv`)

Phase 5 establishes the authoritative material property repository for latent thermal energy storage (LTES). While initial exploratory runs utilized an early 25-row prototype (`pcm_database_assam.csv`), the production repository was expanded, deduplicated, and audited into **`pcm_database_final.csv`**.

### Database Architecture & Verification
- **Total Records**: **58 deduplicated PCM records**
- **Property Columns**: **41 properties** capturing thermodynamic, chemical, kinetic, safety, and physical behavior
- **Material Families**:
  - *Organic Paraffins*: Commercial Rubitherm RT series, pure alkanes ($C_{20}–C_{30}$)
  - *Bio-based Organics*: PLUSS savE OM series, fatty acids (myristic, palmitic, stearic)
  - *Eutectic Mixtures*: Binary organic eutectics (e.g. Myristic-Palmitic 58/42)

**Correction:** the database contains **zero** inorganic entries. Every `pcm_type` value in the
55-row detailed source CSV and the 3 unique literature additions is some form of "Organic…"
(`Organic (RT-line)`, `Organic n-alkane`, `Organic fatty acid`, `Organic blend`, `Organic PCM`,
`Organic bio-based PCM`, `Organic/polymer blend`, `Organic/eutectic composite`,
`Organic commercial PCM`, plus the literature "Organic eutectic"/"Organic paraffin" rows). No
"Inorganic Salt Hydrates" family exists in `pcm_database_final.csv` — `is_inorganic` (computed as
`"Inorganic" in pcm_type`) is `False` for all 58 rows, so the corrosion veto described in Phase 6
below can never fire regardless of a cluster's HSI/RH. This is the same structural finding
documented for the earlier non-final database and it still holds for the final one; do not
present "corrosion screening of inorganic candidates" as an active Assam differentiator unless
genuinely inorganic PCMs (e.g. salt hydrates) are added to the source data.

---

## Strict Provenance & Uncertainty Framework

To eliminate scientific ambiguity, every numerical entry in `pcm_database_final.csv` carries strict origin tracking across two dedicated provenance dimensions:

1. **Source Attribution (`source_type`)**:
   - `Manufacturer_Datasheet`: Directly transcribed from certified technical datasheets (Rubitherm GmbH, PLUSS Advanced Technologies).
   - `Literature_Primary`: Peer-reviewed experimental studies (e.g., Singh et al. 2025).
   - `Imputed_Model`: Statistically imputed thermodynamic values.

2. **Data Integrity Status (`value_status`)**:
   - **`Reported`**: Experimentally measured and manufacturer-verified parameter.
   - **`Imputed`**: Derived via validated MICE-RF-PMM predictive imputation (only for non-critical secondary properties).
   - **`Missing`**: Explicitly unpopulated when neither measured nor imputable without violating physical laws.

---

## Specific Heat Capacity ($C_p$) Policy

A critical audit finding across early PCM databases was the "silent fallback" bug, where missing liquid-phase heat capacity ($C_{p,\text{liquid}}$) caused code to silently substitute solid-phase capacity ($C_{p,\text{solid}}$) as the average.

Under `pcm_database_final.csv`:
- **Strict Dual-Phase Requirement**:
  $$C_{p,\text{avg}} = \frac{C_{p,\text{solid}} + C_{p,\text{liquid}}}{2}$$
- **Zero Fallback Policy**: If either phase-specific capacity is missing, $C_{p,\text{avg}}$ remains **uncomputed (`NaN`)** rather than falling back to a single phase. Downstream models handle this missingness explicitly without biasing energy calculations.

---

## Comparison: Final Database vs. Historical Prototype

| Feature | Historical Prototype (`pcm_database_assam.csv`) | Final Production Database (`pcm_database_final.csv`) |
|---|---|---|
| **Row Count** | 25 rows (preliminary exploration) | **58 deduplicated rows** (authoritative repository) |
| **Column Count** | 24 columns | **41 columns** |
| **Provenance Tracking** | Ad-hoc source string | Cell-level `source_type` and `value_status` tracking |
| **$C_p$ Averaging** | Occasional silent single-phase fallback | **Strict dual-phase requirement (zero silent fallback)** |
| **Pipeline Role** | **Historical artifact**; fed preliminary $K=4$ run | **Final locked database**; evaluated in final $K=3$ governance |
