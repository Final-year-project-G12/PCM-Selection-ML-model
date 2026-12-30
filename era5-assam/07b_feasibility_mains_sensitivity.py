"""
07b_feasibility_mains_sensitivity.py
=============================================================================
PHASE 5 SENSITIVITY: mains-water rule.
The Assam design basis uses T_mains = max(5, Ta_mean - 6) for L_required
(06_prepare_phase4_inputs_assam.py). The Rajasthan reference code uses
T_mains = Ta_mean - 2. This script reruns the UNCHANGED 07_feasibility_filter.py
with the reference rule. It writes the cluster profile's audit column
L_required_kJ_per_kg_ref_Ta_minus_2 into L_required_kJ_per_kg, inside a
temporary folder, so the real Phase-5 outputs and their provenance fingerprints
are never touched.

INPUT : data/processed/cluster_profiles_assam.csv (+ assignments, signature, PCM_data)
OUTPUT: data/processed/feasibility_survivors_assam_precorrection.csv
        (read by PLOTSV2/comparison_phase5_lrequired_before_after.py)
Run   : python 07b_feasibility_mains_sensitivity.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROC = HERE / "data" / "processed"
OUT = PROC / "feasibility_survivors_assam_precorrection.csv"

with tempfile.TemporaryDirectory(dir=HERE / "outputs") as tmp:
    T = Path(tmp)
    for f in ("07_feasibility_filter.py", "config.py", "provenance_lib.py"):
        shutil.copy2(HERE / f, T / f)
    shutil.copytree(HERE / "PCM_data", T / "PCM_data")
    (T / "data" / "processed").mkdir(parents=True)
    for f in ("cluster_assignments_assam_levelA.csv", "climate_signature_assam.csv"):
        shutil.copy2(PROC / f, T / "data" / "processed" / f)
    prof = pd.read_csv(PROC / "cluster_profiles_assam.csv")
    prof["L_required_kJ_per_kg"] = prof["L_required_kJ_per_kg_ref_Ta_minus_2"]
    prof.to_csv(T / "data" / "processed" / "cluster_profiles_assam.csv", index=False)
    r = subprocess.run([sys.executable, "07_feasibility_filter.py"], cwd=T, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("07_feasibility_filter.py failed on the Ta-2 profile")
    res = T / "data" / "processed" / "feasibility_survivors_by_cluster_kappa_calibrated.csv"
    shutil.copy2(res, OUT)

d = pd.read_csv(OUT)
print("Reference mains rule (T_mains = Ta - 2):")
print("  L_required:", prof.set_index("cluster_id")["L_required_kJ_per_kg"].round(1).to_dict())
print("  calibrated kappa:", d.groupby("cluster_id")["calibrated_kappa"].first().to_dict())
print("  survivors:", d.groupby("cluster_id")["survives_all"].sum().to_dict())
print(f"Saved: {OUT}")
