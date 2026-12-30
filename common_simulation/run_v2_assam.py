"""Rerun the v2 simulation and statistics for Assam only, after the Assam GRA correction.

The other states' rows in outputs_v2/ are kept as they are (their input files are not needed).

    python common_simulation/run_v2_assam.py --check OLD_RANKINGS.csv   (compare only, writes nothing)
    python common_simulation/run_v2_assam.py                            (simulate, merge, analyse)
"""
import sys

import numpy as np
import pandas as pd

import run_v2 as r

STATE = "assam"
KEYS = ["state", "cluster_id", "design", "variant", "pcm"]


def simulate(rank_file=None):
    props = r.v1run.pcm_props()
    datasheet = pd.read_csv(r.v1run.MANUF).drop_duplicates("product").set_index("product")
    cand = r.load_candidates(STATE, props, datasheet, rank_file)
    frames, points = [], []
    for cid, pts in r.regime_points(STATE, sorted(cand.cluster_id.unique())).items():
        jobs = r.build_jobs(STATE, cid, cand)
        P = np.array([j[3] for j in jobs])
        draw = np.array([j[4] for j in jobs])
        meta = pd.DataFrame([j[:3] for j in jobs], columns=["design", "variant", "pcm"])
        for ip, pt in enumerate(pts):
            used = 0
            for y in r.YEARS:
                w = r.load_year(STATE, pt, y)
                if w is None:
                    print(f"  skipped {pt} {y}")
                    continue
                used += 1
                o = r.s2.run_batch(*w, draw, P)
                m = meta.copy()
                m["state"], m["cluster_id"], m["point"], m["year"] = STATE, cid, pt, y
                m["aux_kWh"] = o[:, r.s2.O_AUX] / 3.6e6
                m["demand_kWh"] = o[:, r.s2.O_DEM] / 3.6e6
                m["night_hours"] = o[:, r.s2.O_NIGHT]
                m["evening_T_C"] = o[:, r.s2.O_EVKGT] / np.maximum(o[:, r.s2.O_EVKG], 1e-9)
                m["latent_kWh"] = o[:, r.s2.O_LAT] / 3.6e6
                m["residual"] = o[:, r.s2.O_RESID]
                frames.append(m)
            points.append(dict(state=STATE, cluster_id=cid, point=pt, medoid=ip == 0, n_years=used))
        print(f"{STATE} regime {cid}: {len(jobs)} jobs x {len(pts)} points done", flush=True)
    runs = pd.concat(frames, ignore_index=True)
    summ = runs.groupby(KEYS, sort=False)[["aux_kWh", "demand_kWh", "night_hours", "evening_T_C",
                                           "latent_kWh"]].mean().reset_index()
    summ["solar_fraction"] = 1.0 - summ.aux_kWh / summ.demand_kWh
    print(f"max energy-balance residual: {runs.residual.abs().max():.2e}")
    main = runs[runs.variant == "main"][KEYS + ["point", "year", "aux_kWh"]]
    return cand.assign(ranking="canonical"), summ, main, pd.DataFrame(points)


def merge(name, new):
    """Replace the Assam rows of outputs_v2/name, keeping the state order of the file."""
    old = pd.read_csv(r.OUT / name)
    parts = []
    for s in dict.fromkeys(old.state):
        parts.append(new.reindex(columns=old.columns) if s == STATE else old[old.state == s])
    pd.concat(parts, ignore_index=True).to_csv(r.OUT / name, index=False)


def datasheet_rerun():
    """Redo the Assam rows of outputs_v3/datasheet_rerun_rankings.csv (same steps as v3_datasheets.py)."""
    import v3_datasheets as v

    path = v.c.OUT / "datasheet_rerun_rankings.csv"
    saved = pd.read_csv(path)
    rows = []
    for cid in sorted(saved[saved.state == STATE].cluster_id):
        base = v.m.Regime(STATE, int(cid), "canonical")
        new = v.m.Regime(STATE, int(cid), "canonical", overrides=v.overrides_for(base))
        old_names, old_r, _ = base.rank(base.file_weights(), fixed_gra=True)
        names, res, _ = new.rank(base.file_weights(), fixed_gra=True)
        a, b = v.m.tops(old_names, old_r["consensus"][0], 3), v.m.tops(names, res["consensus"][0], 3)
        rows.append(dict(state=STATE, cluster_id=int(cid), ranking="canonical",
                         top1_database="; ".join(sorted(v.m.tops(old_names, old_r["consensus"][0], 1))),
                         top1_datasheet="; ".join(sorted(v.m.tops(names, res["consensus"][0], 1))),
                         top3_database="; ".join(sorted(a)), top3_datasheet="; ".join(sorted(b)),
                         top3_changed=a != b))
    parts = [pd.DataFrame(rows) if s == STATE else saved[saved.state == s] for s in dict.fromkeys(saved.state)]
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    canon = out[out.ranking == "canonical"]
    print(f"Top-3 changed: {int(canon.top3_changed.sum())} of {len(canon)} regimes, "
          f"{int(out.top3_changed.sum())} of {len(out)} rankings")


if __name__ == "__main__":
    if "--datasheet" in sys.argv:
        datasheet_rerun()
        sys.exit()
    if "--check" in sys.argv:
        _, summ, _, _ = simulate(sys.argv[sys.argv.index("--check") + 1])
        old = pd.read_csv(r.OUT / "summary.csv")
        j = summ.merge(old[old.state == STATE], on=KEYS, suffixes=("_new", "_old"))
        print(f"rows compared: {len(j)} of {len(summ)}; max |E_aux difference| = "
              f"{(j.aux_kWh_new - j.aux_kWh_old).abs().max():.2e} kWh/yr")
        sys.exit()

    cand, summ, main, points = simulate()
    merge("summary.csv", summ)
    merge("runs_main.csv.gz", main)
    merge("candidates.csv", cand)
    merge("points.csv", points)

    # The other states' melting-point targets come from the saved sweep table.
    saved = pd.read_csv(r.OUT / "sweep.csv")
    own_targets = r.targets
    r.targets = lambda s, f=None: (own_targets(s) if s == STATE else
                                   saved[saved.state == s].groupby("cluster_id").Tm_target_C.first().to_dict())
    sys.modules["run_v2"] = r
    import analyse_v2
    analyse_v2.main()
