"""PREREGISTRATION_v3 section 3: regimes as places and seasons."""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import v3_common as c

VARS = {"ghi": "Global irradiance (kWh/m2/day)", "ta": "Air temperature (C)",
        "rh": "Relative humidity (%)", "kt": "Clearness index (-)"}
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJAS", 7: "JJAS", 8: "JJAS", 9: "JJAS", 10: "ON", 11: "ON"}


def districts():
    g = gpd.read_file(c.OUT / "boundaries" / "geoBoundaries-IND-ADM2_simplified.geojson")
    return g[["shapeName", "geometry"]].rename(columns={"shapeName": "district"})


def locate(state, dist):
    pts = c.population_points(state).merge(c.assignments(state)[["point_id", "cluster_id"]], on="point_id")
    g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs=dist.crs)
    j = gpd.sjoin(g, dist, how="left", predicate="within")
    j = j[~j.index.duplicated()].drop(columns="index_right")
    j["district_by_nearest"] = j.district.isna()
    miss = j.index[j.district.isna()]
    if len(miss):
        m = dist.to_crs(7755)
        for i in miss:
            p = g.loc[[i]].to_crs(7755).geometry.iloc[0]
            j.loc[i, "district"] = m.district.iloc[int(np.argmin(m.distance(p).values))]
    j["state"] = state
    return pd.DataFrame(j.drop(columns="geometry"))


def level(v, lo, hi, words):
    return words[0] if v <= lo else words[2] if v >= hi else words[1]


def main():
    dist = districts()
    pts = pd.concat([locate(s, dist) for s in c.STATES], ignore_index=True)
    adm1 = gpd.read_file(c.ROOT / "era5-rajasthan/data/raw/boundary/gadm41_IND_1.json")
    state_poly = {s: adm1[adm1.NAME_1.str.replace(" ", "").str.lower() == s].geometry.union_all()
                  for s in c.STATES}
    pts["outside_state"] = [not gpd.points_from_xy([x], [y])[0].within(state_poly[s])
                            for x, y, s in zip(pts.lon, pts.lat, pts.state)]
    pts["regime"] = [c.regime_id(s, k) for s, k in zip(pts.state, pts.cluster_id)]
    pts.to_csv(c.OUT / "point_districts.csv", index=False)

    rows, drows, monthly, seasonal = [], [], [], []
    for state in c.STATES:
        d = c.daily(state).merge(pts.loc[pts.state == state, ["point_id", "regime"]], on="point_id")
        d["month"], d["year"] = d.date.dt.month, d.date.dt.year
        pm = d.groupby(["regime", "point_id", "year", "month"])[list(VARS)].mean().reset_index()
        for v in VARS:
            q = pm.groupby(["regime", "month"])[v].quantile([0.1, 0.5, 0.9]).unstack()
            q.columns = ["p10", "median", "p90"]
            monthly.append(q.reset_index().assign(state=state, variable=v))
        pm["season"] = pm.month.map(SEASONS)
        q = pm.groupby(["regime", "season"])[list(VARS)].median().reset_index()
        seasonal.append(q.assign(state=state))
    monthly = pd.concat(monthly, ignore_index=True)
    seasonal = pd.concat(seasonal, ignore_index=True)
    monthly.to_csv(c.OUT / "regime_monthly_profiles.csv", index=False)
    seasonal.to_csv(c.OUT / "regime_seasonal_profiles.csv", index=False)

    stab = []
    for state in c.STATES:
        for v in VARS:
            t = monthly[(monthly.state == state) & (monthly.variable == v)].pivot(
                index="month", columns="regime", values="median")
            orders = t.apply(lambda r: " > ".join(r.sort_values(ascending=False).index), axis=1)
            top = orders.value_counts()
            stab.append(dict(state=state, variable=v, most_common_order=top.index[0],
                             months_with_that_order=int(top.iloc[0]),
                             verdict="stable" if top.iloc[0] >= 10 else "seasonal",
                             max_monthly_spread=float((t.max(axis=1) - t.min(axis=1)).max()),
                             min_monthly_spread=float((t.max(axis=1) - t.min(axis=1)).min())))
    pd.DataFrame(stab).to_csv(c.OUT / "regime_contrast_stability.csv", index=False)

    for (state, reg), g in pts.groupby(["state", "regime"], sort=False):
        tot = pts.loc[pts.state == state, "weight"].sum()
        dd = g.groupby("district").agg(points=("point_id", "size"), weight=("weight", "sum"))
        dd = dd.sort_values("weight", ascending=False)
        for name, r in dd.iterrows():
            drows.append(dict(state=state, regime=reg, district=name, points=int(r.points),
                              share_of_state_covered_population=r.weight / tot))
        m = monthly[(monthly.regime == reg)].groupby("variable")["median"]
        rows.append(dict(state=state, regime=reg, cluster_id=int(g.cluster_id.iloc[0]), n_points=len(g),
                         population_share_of_state=g.weight.sum() / tot, n_districts=len(dd),
                         main_districts="; ".join(dd.index[:4]),
                         elev_min_m=g.elevation_m.min(), elev_median_m=g.elevation_m.median(),
                         elev_max_m=g.elevation_m.max(), points_by_nearest=int(g.district_by_nearest.sum()),
                         points_outside_state=int(g.outside_state.sum()),
                         outside_share_of_regime_weight=g.weight[g.outside_state].sum() / g.weight.sum(),
                         **{f"{v}_annual": float(m.mean()[v]) for v in VARS},
                         **{f"{v}_month_min": float(m.min()[v]) for v in VARS},
                         **{f"{v}_month_max": float(m.max()[v]) for v in VARS}))
    r = pd.DataFrame(rows)

    # names: thirds of the 14 regimes on annual values, plus elevation
    cuts = {v: r[f"{v}_annual"].quantile([1 / 3, 2 / 3]).values for v in VARS}
    names = []
    for _, x in r.iterrows():
        elev = ("mountain" if x.elev_median_m >= 1000 else "hill/foothill" if x.elev_median_m >= 500
                else "upland" if x.elev_median_m >= 200 else "low-lying")
        names.append(", ".join([
            level(x.ta_annual, *cuts["ta"], ("cooler", "mild", "warm")),
            level(x.rh_annual, *cuts["rh"], ("dry", "moderate humidity", "humid")),
            level(x.kt_annual, *cuts["kt"], ("cloudier", "moderately clear", "clear-sky")),
            elev]))
    r["name"] = names
    for state, g in r.groupby("state"):
        for nm, h in g.groupby("name"):
            if len(h) > 1:
                for rank, i in enumerate(h.sort_values("ghi_annual", ascending=False).index):
                    r.loc[i, "name"] = f"{nm} ({'higher' if rank == 0 else 'lower'} irradiance)"
    r["dominant_conditions"] = [
        f"GHI {x.ghi_annual:.1f} kWh/m2/d; Ta {x.ta_month_min:.0f} to {x.ta_month_max:.0f} C; "
        f"RH {x.rh_annual:.0f} %; kt {x.kt_month_min:.2f} to {x.kt_month_max:.2f}" for _, x in r.iterrows()]
    r.to_csv(c.OUT / "regime_table.csv", index=False)
    pd.DataFrame(drows).to_csv(c.OUT / "regime_districts.csv", index=False)

    fig, axs = plt.subplots(2, 2, figsize=(11, 10))
    for ax, state in zip(axs.ravel(), c.STATES):
        g = pts[pts.state == state]
        x0, x1, y0, y1 = g.lon.min() - .8, g.lon.max() + .8, g.lat.min() - .8, g.lat.max() + .8
        dist.cx[x0:x1, y0:y1].boundary.plot(ax=ax, color="0.8", linewidth=0.5)
        for (reg, h), mk in zip(g.groupby("regime"), "os^D"):
            ax.scatter(h.lon, h.lat, s=14, marker=mk, label=f"{reg}: {r.loc[r.regime == reg, 'name'].iloc[0]}")
        ax.set(xlim=(x0, x1), ylim=(y0, y1), title=state.title())
        ax.set_aspect(1 / np.cos(np.radians(g.lat.mean())))
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, 0.005, "Boundaries: geoBoundaries IND ADM2 (ODbL). Points are population grid points.",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(c.OUT / "regime_map.png", dpi=170)
    plt.close(fig)

    for v, label in VARS.items():
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
        for ax, state in zip(axs, c.STATES):
            for reg, h in monthly[(monthly.state == state) & (monthly.variable == v)].groupby("regime"):
                line, = ax.plot(h.month, h["median"], label=reg)
                ax.fill_between(h.month, h.p10, h.p90, alpha=0.15, color=line.get_color())
            ax.set(title=state.title(), xlabel="month", xticks=range(1, 13))
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)
        axs[0].set_ylabel(label)
        fig.tight_layout()
        fig.savefig(c.OUT / f"profile_{v}.png", dpi=150)
        plt.close(fig)
    print(r[["regime", "name", "n_points", "population_share_of_state", "n_districts", "main_districts",
             "elev_median_m", "points_by_nearest"]].to_string(index=False))
    print(pd.DataFrame(stab)[["state", "variable", "months_with_that_order", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
