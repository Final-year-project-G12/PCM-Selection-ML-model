"""
06_prepare_phase4_inputs_assam.py  (O1-v2, 2026-11-26)
=============================================================================
PHASE 4 STEP 4.0 - apply the ASSAM design basis to the cluster profile written
by the Rajasthan-reference 05_cluster_assam.py, before Phase 5 fingerprints it.

The reference 05 computes L_required_kJ_per_kg with the Rajasthan mains rule
(T_mains = Ta_mean - 2). Assam's locked basis (docs/06 of the earlier Assam repository,
also used by the Assam O2/O3 work) is T_mains = max(5, Ta_mean - 6) with
300 L/day, 50 C delivery, SHARE_PCM 0.5, 50 kg PCM. This script:
  * recomputes L_required_kJ_per_kg per cluster as the POPULATION-WEIGHTED mean
    over the cluster's points (same weighting the reference profile uses),
  * keeps the reference value as L_required_kJ_per_kg_ref_Ta_minus_2 (audit),
  * adds T_mains_est_C and L_required_kWh_per_day,
  * reports the medoid of each cluster (physics_lib.find_medoid method, in the
    35-column *_z clustering space).
Nothing else in the profile is changed.

Run:  python 06_prepare_phase4_inputs_assam.py
"""
import sys

import numpy as np
import pandas as pd

from config import (PROCESSED_DIR, T_DELIVERY_C, DRAW_VOLUME_L_PER_DAY, SHARE_PCM,
                    ASSUMED_PCM_MASS_KG)

sys.stdout.reconfigure(encoding="utf-8")
CP_WATER_KJ = 4.186

prof_f = PROCESSED_DIR / "cluster_profiles_assam.csv"
sig_f = PROCESSED_DIR / "climate_signature_assam.csv"
ass_f = PROCESSED_DIR / "cluster_assignments_assam_levelA.csv"

prof = pd.read_csv(prof_f)
sig = pd.read_csv(sig_f)
ass = pd.read_csv(ass_f)
if "L_required_kJ_per_kg_ref_Ta_minus_2" in prof.columns:
    raise SystemExit("Profile already adapted - re-run 05_cluster_assam.py first.")

pts = sig.merge(ass[["point_id", "cluster_id"]], on="point_id", suffixes=("", "_a"))
pts["T_mains_est_C"] = np.maximum(5.0, pts["Ta_mean"] - 6.0)
q_night_kJ = DRAW_VOLUME_L_PER_DAY * CP_WATER_KJ * (T_DELIVERY_C - pts["T_mains_est_C"])
pts["L_req_kJkg"] = SHARE_PCM * q_night_kJ / ASSUMED_PCM_MASS_KG

rows = []
for cid, g in pts.groupby("cluster_id"):
    w = g["population"].clip(lower=0).values
    w = w if w.sum() > 0 else np.ones(len(g))
    rows.append({"cluster_id": cid,
                 "T_mains_est_C": float(np.average(g["T_mains_est_C"], weights=w)),
                 "L_required_kJ_per_kg_assam": float(np.average(g["L_req_kJkg"], weights=w))})
basis = pd.DataFrame(rows)

prof = prof.merge(basis, on="cluster_id", how="left")
prof["L_required_kJ_per_kg_ref_Ta_minus_2"] = prof["L_required_kJ_per_kg"]
prof["L_required_kJ_per_kg"] = prof["L_required_kJ_per_kg_assam"]
prof["L_required_kWh_per_day"] = prof["L_required_kJ_per_kg"] * ASSUMED_PCM_MASS_KG / 3600.0
prof = prof.drop(columns=["L_required_kJ_per_kg_assam"])
prof.to_csv(prof_f, index=False)

z_cols = [c for c in sig.columns if c.endswith("_z")]
s = sig.set_index("point_id")
medoids = {}
for cid, g in ass.groupby("cluster_id"):
    X = s.loc[g["point_id"], z_cols]
    X = X.fillna(X.median()).values
    d = np.sqrt(((X - X.mean(axis=0)) ** 2).sum(axis=1))
    medoids[int(cid)] = g["point_id"].iloc[int(np.argmin(d))]

print(prof[["cluster_id", "n_points", "Ta_mean", "T_mains_est_C", "Tm_target_C", "Tm_target_capped_C",
            "L_required_kJ_per_kg", "L_required_kJ_per_kg_ref_Ta_minus_2", "HSI_sunrise"]]
      .round(2).to_string(index=False))
print(f"Medoids ({len(z_cols)}-column z space): {medoids}")
pd.Series(medoids, name="medoid_point").rename_axis("cluster_id").to_csv(PROCESSED_DIR / "cluster_medoids_assam.csv")
print(f"Saved {prof_f.name} (Assam basis) and cluster_medoids_assam.csv")
