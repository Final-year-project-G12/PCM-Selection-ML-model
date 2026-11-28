"""
01d_download_nasapower_medoids_2011_2015.py - Objective 2 held-out test years
=============================================================================
Objective 2 reserves 2011-2015 as a held-out test window that is used exactly once (same protocol as the Rajasthan run).
Downloads hourly NASA POWER for the three medoids for 2011-2015 (15 requests; same downloader, parameters and
endpoint as 01b/01c; public API, only coordinates are sent).
"""
import importlib.util
from pathlib import Path
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dl01b", BASE / "01b_download_nasapower.py")
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
MEDOIDS = ["ASP_0003", "ASP_0036", "ASP_0080"]
YEARS = [str(y) for y in range(2011, 2016)]

def main():
    pts = pd.read_csv(dl.POPULATION_GRID_FILE).set_index("point_id")
    tracker = dl.StatusTracker(dl.STATUS_FILE)
    s = requests.Session(); s.headers.update({"User-Agent": "AssamClimatePipeline/1.0"})
    for pid in MEDOIDS:
        lat, lon = float(pts.loc[pid, "lat"]), float(pts.loc[pid, "lon"])
        for yr in YEARS:
            dl.download_one(s, pid, yr, lat, lon, str(Path(dl.OUTPUT_DIR) / f"power_{pid}_{yr}.json"), tracker)
    print(tracker.summary())

if __name__ == "__main__":
    main()
