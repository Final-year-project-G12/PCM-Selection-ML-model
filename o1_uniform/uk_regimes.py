"""Uttarakhand on the common 35-feature set, with the pre-registered K rule.

Test, fixed before running (audit plan section 5.1): move to the 35 features unless the spatial-block
ARI at the rule's K falls more than 0.05 below the current set's, or no K keeps every cluster >= 3 points.
Rankings are not looked at."""
import runpy
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UK = ROOT / "era5-uttarakhand" / "data"
TN = ROOT / "era5-tamilnadu"
OUT = HERE / "outputs" / "uttarakhand" / "regimes"
SIG = OUT / "work" / "signatures" / "climate_signature_uttarakhand.csv"


def build_signature():
    """Run the Tamil Nadu signature script (same data layout) on Uttarakhand inputs, writing to OUT only."""
    work = OUT / "work"
    (work / "plots").mkdir(parents=True, exist_ok=True)
    tier2 = pd.read_csv(UK / "processed" / "tier2_signature_uttarakhand.csv")
    years = tier2.n_days_used / 365.25
    for c in ("HDD18_true", "CDD24_true"):
        tier2[c] = tier2[c] / years      # the Uttarakhand file holds multi-year totals
    tier2.to_csv(work / "tier2_signature_uttarakhand.csv", index=False)
    shutil.copy(UK / "processed" / "daily_aggregates_uttarakhand.csv", work)
    shim = types.ModuleType("config")
    shim.__dict__.update(
        PREPROCESSED_DIR=work / "pre", PROCESSED_DIR=work, SUNTIMES_FILE=UK / "processed" / "suntimes.csv",
        POPULATION_GRID_FILE=UK / "processed" / "population_grid_points.csv", OUTPUTS_DIR=work,
        SIGNATURE_PLOTS_DIR=work / "plots", ensure_data_dirs=lambda: None,
        # same definition basis as the saved RJ/TN signatures, so the features mean the same thing
        T_DELIVERY_C=60.0, DT_APPROACH_C=7.0, TM_TARGET_C=67.0, ASSUMED_PCM_MASS_KG=50.0, SHARE_PCM=0.5,
        PCA_N_COMPONENTS=4, T_MAINS_EST_C_TODO="")
    (work / "pre").mkdir(exist_ok=True)
    shutil.copy(UK / "preprocessed" / "uttarakhand_cleaned_physical.csv",
                work / "pre" / "uttarakhand_cleaned_physical.csv")
    src = (TN / "04b_climate_signature.py").read_text(encoding="utf-8")
    src = src.replace('STATE_NAME = "tamilnadu"', 'STATE_NAME = "uttarakhand"')
    (work / "sig_script.py").write_text(src, encoding="utf-8")
    sys.modules["config"] = shim
    sys.path.insert(0, str(TN))
    runpy.run_path(str(work / "sig_script.py"), run_name="__main__")
    del sys.modules["config"]


def main():
    build_signature()
    sys.path.insert(0, str(ROOT / "common_simulation"))
    import v3_clusters as v
    import v3_common as c

    out_rows, fits_by = [], {}
    pos = c.population_points("uttarakhand").set_index("point_id")
    for label, sig in (("current_24", c.signature("uttarakhand")),
                       ("common_35", pd.read_csv(SIG).rename(columns={"Unnamed: 0": "point_id"}))):
        z = [x for x in sig.columns if x.endswith("_z")]
        X = sig[z].fillna(sig[z].median()).values
        p = pos.reindex(sig.point_id)
        block = np.floor(p.lat.values).astype(int) * 1000 + np.floor(p.lon.values).astype(int)
        t, fits = v.table("uttarakhand", X, block)
        t.insert(0, "features", label)
        k = v.rule(t)
        row = t[t.k == k].iloc[0]
        out_rows.append(dict(features=label, n_features=len(z), rule_k=k, spatial_block_ari=row.spatial_block_ari,
                             smallest_cluster=int(row.smallest_cluster)))
        fits_by[label] = (sig.point_id.values, fits[k][0], fits[k][1], k)
        t.to_csv(OUT / f"k_metrics_{label}.csv", index=False)
    res = pd.DataFrame(out_rows)
    cur, new = res.iloc[0], res.iloc[1]
    adopt = bool(new.spatial_block_ari >= cur.spatial_block_ari - 0.05)
    res["adopted"] = [not adopt, adopt]
    res.to_csv(OUT / "feature_test.csv", index=False)
    print(res.to_string(index=False))

    ids, lab, post, k = fits_by["common_35" if adopt else "current_24"]
    pd.DataFrame(dict(point_id=ids, cluster_id=lab, max_membership_prob=post.max(axis=1))).to_csv(
        OUT / "cluster_assignments.csv", index=False)
    if not adopt:
        shutil.copy(UK / "processed" / "signatures" / "climate_signature_uttarakhand.csv", SIG)


if __name__ == "__main__":
    main()
