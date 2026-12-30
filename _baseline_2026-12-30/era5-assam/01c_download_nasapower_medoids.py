"""
01c_download_nasapower_medoids.py - Assam Phase 9 data requirement
=============================================================================
The Phase 9/10 physics simulation (physics_lib.py) is driven by the full HOURLY
NASA POWER series of each cluster's medoid point. The raw hourly cache
(data/raw/nasapower/) is git-ignored and is not part of the clean repository,
and only the 3 medoids are needed (not all 80 points), so this script
re-downloads exactly those 3 points x 2016-2025 (30 requests) with the SAME
downloader, parameters and endpoint as 01b_download_nasapower.py (public NASA
POWER API, no credentials; only the point coordinates are sent).

Medoids (locked, Phase 3): ASP_0003 (cluster 0), ASP_0036 (1), ASP_0080 (2).

Run:  python 01c_download_nasapower_medoids.py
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


def main():
    pts = pd.read_csv(dl.POPULATION_GRID_FILE).set_index("point_id")
    tracker = dl.StatusTracker(dl.STATUS_FILE)
    session = requests.Session()
    session.headers.update({"User-Agent": "AssamClimatePipeline/1.0"})
    for pid in MEDOIDS:
        lat, lon = float(pts.loc[pid, "lat"]), float(pts.loc[pid, "lon"])
        print(f"-- {pid} lat={lat:.3f} lon={lon:.3f}")
        for yr in dl.YEARS:
            dl.download_one(session, pid, yr, lat, lon,
                            str(Path(dl.OUTPUT_DIR) / f"power_{pid}_{yr}.json"), tracker)
    print(tracker.summary())


if __name__ == "__main__":
    main()
