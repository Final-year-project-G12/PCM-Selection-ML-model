"""
01e_download_nasapower_medoids_2006_2010.py - Objective 2/3 confirmatory test years
=============================================================================
The Unified O2+O3 Rebuild Plan (rule R3) uses 2006-2010 as the single one-shot
confirmatory test for Objective 2 and Objective 3. Downloads hourly NASA POWER
2006-2010 for the four K=4 medoids (read from data/processed/cluster_medoids_assam.csv):
20 requests, same downloader, parameters, endpoint and time standard (UTC) as
01b/01c/01d. Public API; only point coordinates are sent. Existing files are skipped.
Approved by the user on 2026-11-29 (these years exist nowhere else on disk).
"""
import importlib.util
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dl01b", BASE / "01b_download_nasapower.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)
MEDOIDS = pd.read_csv(BASE / "data" / "processed" / "cluster_medoids_assam.csv")["medoid_point"].tolist()
YEARS = [str(y) for y in range(2006, 2011)]


def main():
    pts = pd.read_csv(dl.POPULATION_GRID_FILE).set_index("point_id")
    tracker = dl.StatusTracker(dl.STATUS_FILE)
    s = requests.Session()
    s.headers.update({"User-Agent": "AssamClimatePipeline/1.0"})
    for pid in MEDOIDS:
        lat, lon = float(pts.loc[pid, "lat"]), float(pts.loc[pid, "lon"])
        print(f"-- {pid} lat={lat:.3f} lon={lon:.3f}")
        for yr in YEARS:
            out = Path(dl.OUTPUT_DIR) / f"power_{pid}_{yr}.json"
            if out.exists() and out.stat().st_size > 100_000:
                print(f"   [SKIP] {out.name} exists")
                continue
            dl.download_one(s, pid, yr, lat, lon, str(out), tracker)
    print(tracker.summary())


if __name__ == "__main__":
    main()
