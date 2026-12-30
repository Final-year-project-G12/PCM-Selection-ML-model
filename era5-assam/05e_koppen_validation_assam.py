"""
05e_koppen_validation_assam.py
External check of the Level-A GMM regimes against the Koppen-Geiger classes
(Beck et al. 2018, doi:10.1038/sdata.2018.214, present-day 1-km map).
Same method as the check in era5-rajasthan/05_cluster_rajasthan.py. It only
reads the saved cluster labels, so no clustering or ranking result changes.

Needs Beck_KG_V1_present_0p0083.tif and legend.txt (from Beck_KG_V1.zip,
https://ndownloader.figshare.com/files/12407516) in data/raw/koppen/.
"""
import re

import pandas as pd
import rasterio
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from config import DATA_DIR, PROCESSED_DIR

KOPPEN_DIR = DATA_DIR / "raw" / "koppen"
if not (KOPPEN_DIR / "legend.txt").exists():   # the map is stored once, under Rajasthan
    KOPPEN_DIR = DATA_DIR.parent.parent / "era5-rajasthan" / "data" / "raw" / "koppen"

legend = {}
for line in (KOPPEN_DIR / "legend.txt").read_text(errors="ignore").splitlines():
    m = re.match(r"^\s*(\d+):\s+(\S+)\s+", line)
    if m:
        legend[int(m.group(1))] = m.group(2)

pts = pd.read_csv(PROCESSED_DIR / "cluster_assignments_assam_levelA.csv")
with rasterio.open(KOPPEN_DIR / "Beck_KG_V1_present_0p0083.tif") as src:
    codes = [int(v[0]) for v in src.sample(zip(pts["lon"], pts["lat"]))]
pts["koppen_class"] = [legend.get(c, f"UNKNOWN_{c}") for c in codes]

table = pd.crosstab(pts["cluster_id"], pts["koppen_class"])
table.to_csv(PROCESSED_DIR / "koppen_validation_assam.csv")

print(table.to_string())
print(f"\nPoints: {len(pts)}")
print(f"Largest Koppen class share: {pts['koppen_class'].value_counts(normalize=True).iloc[0]:.1%}")
print(f"ARI = {adjusted_rand_score(pts['koppen_class'], pts['cluster_id']):.4f}")
print(f"NMI = {normalized_mutual_info_score(pts['koppen_class'], pts['cluster_id']):.4f}")
