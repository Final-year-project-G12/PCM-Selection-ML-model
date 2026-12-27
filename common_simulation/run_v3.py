"""Rebuild every Objective 1 v3 output: python run_v3.py  (about an hour, mostly v3_sim.py)."""
import subprocess
import sys
from pathlib import Path

STEPS = ["v3_regimes.py", "v3_clusters.py", "v3_mcdm.py", "v3_datasheets.py", "v3_storage.py",
         "v3_nallusamy.py", "v3_sim.py", "v3_results_table.py"]

for step in STEPS:
    print(f"== {step}", flush=True)
    subprocess.run([sys.executable, step], cwd=Path(__file__).resolve().parent, check=True)
