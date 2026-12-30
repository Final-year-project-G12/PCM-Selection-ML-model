"""
plot12_tank_simulated_assam.py  (O1-v2, 2026-11-26)
Replaces the ported Rajasthan plot 12, which drew an ILLUSTRATIVE sine-curve
schematic with a hardcoded Rajasthan-like ambient (28 +/- 14 C) and labelled
the charging ceiling as "PCM Tm". Here every curve is SIMULATION OUTPUT of the
same physics model used in Phase 9-10 (physics_lib.simulate_pcm_swh_year with
return_series=True): each cluster's medoid, real NASA POWER hourly weather
(the year 10_physics_validation.py uses), its consensus #1 PCM.

Two representative days per cluster (local time):
  * clear winter day  - the Dec-Feb day with the median daily GHI among the
                        top-quartile GHI days of that season
  * typical monsoon day - the Jun-Sep day with the median daily GHI
Writes data/plots/objective1/12_tank_temperature_melt_fraction.png (+ _interactive.html).
"""
import importlib.util
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, BASE)
os.chdir(BASE)
sys.stdout.reconfigure(encoding="utf-8")

import physics_lib as pl  # noqa: E402
from config import RAW_POWER_DIR  # noqa: E402

spec = importlib.util.spec_from_file_location("phys10", os.path.join(BASE, "10_physics_validation.py"))
phys10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phys10)

OUT = os.path.join(BASE, "data", "plots", "objective1")
os.makedirs(OUT, exist_ok=True)

mcdm, pcm_table, assign, sig, _ = phys10.load_inputs()
z_cols = [c for c in sig.columns if c.endswith("_z")]
prof = pd.read_csv(os.path.join(BASE, "data", "processed", "cluster_profiles_assam.csv")).set_index("cluster_id")
topk = pd.read_csv(os.path.join(BASE, "data", "processed", "mcdm_topk_by_cluster.csv"))

panels = []
for cid in sorted(assign["cluster_id"].unique()):
    pid = pl.find_medoid(cid, assign, sig, z_cols)
    top1 = topk[(topk.cluster_id == cid) & (topk.consensus_rank == 1)].iloc[0]
    row = pcm_table[(pcm_table.cluster_id == cid) & (pcm_table.pcm_id == top1.pcm_id)].iloc[0]
    wx = pl.load_nasapower_hourly_year(pid, RAW_POWER_DIR)
    res = pl.simulate_pcm_swh_year(wx, row, return_series=True)
    s = res["series"]
    df = wx.copy()
    assert len(s["Tw"]) == len(df) and len(s["melt_fraction"]) == len(df), "series/weather length mismatch"
    df["Tw"] = np.asarray(s["Tw"], dtype=float)
    df["melt_frac"] = np.asarray(s["melt_fraction"], dtype=float)
    df["local_hour"] = df["local_hour"].astype(float)
    df["local_date"] = pd.to_datetime(df["local_date"])
    daily = df.groupby("local_date")["GHI_Wm2"].sum()
    month = daily.index.month
    win = daily[np.isin(month, [12, 1, 2])]
    win = win[win >= win.quantile(0.75)]
    d_win = win.index[np.argsort(win.values)[len(win) // 2]]
    mon = daily[np.isin(month, [6, 7, 8, 9])]
    d_mon = mon.index[np.argsort(mon.values)[len(mon) // 2]]
    name = str(top1["name"]).replace("�", "").replace("®", "")
    for label, d in [("clear winter day", d_win), ("typical monsoon day", d_mon)]:
        day = df[df["local_date"] == d].sort_values("local_hour")
        panels.append(dict(cid=cid, pid=pid, pcm=name, Tm=float(row.Tm_C), cap=float(prof.loc[cid, "Tm_target_capped_C"]),
                           label=label, date=d.date(), day=day, sf=res["annual_solar_fraction"]))
    print(f"  C{cid} {pid} {name}: SF={res['annual_solar_fraction']:.3f}, days {d_win.date()} / {d_mon.date()}")

ncl = len(panels) // 2
fig, axes = plt.subplots(ncl, 2, figsize=(15, 3.9 * ncl), squeeze=False)
for i, p in enumerate(panels):
    a1 = axes[i // 2, i % 2]
    a2 = a1.twinx()
    d = p["day"]
    a1.plot(d.local_hour, d.Tw, color="#e07b39", lw=2, label="Tank water T (sim.)")
    a1.plot(d.local_hour, d.T_amb_C, color="gray", lw=1.2, ls="--", label="Ambient T (NASA POWER)")
    a1.axhline(p["Tm"], color="#e07b39", ls=":", lw=1.2, label=f"PCM melting point {p['Tm']:.1f} C")
    a1.axhline(p["cap"], color="#7a3ea0", ls="-.", lw=1, alpha=0.7, label=f"Charging ceiling {p['cap']:.1f} C")
    a2.fill_between(d.local_hour, d.melt_frac, color="#3b7dd8", alpha=0.22)
    a2.plot(d.local_hour, d.melt_frac, color="#3b7dd8", lw=1.5, label="PCM melt fraction (sim.)")
    a2.set_ylim(0, 1.15); a2.set_ylabel("Melt fraction", color="#3b7dd8")
    a1.set_xlim(0, 23); a1.set_xticks(range(0, 24, 2)); a1.set_xlabel("Local hour (IST)")
    a1.set_ylabel("Temperature (C)", color="#e07b39"); a1.grid(alpha=0.25)
    a1.set_title(f"Cluster {p['cid']} ({p['pid']}), {p['pcm']} - {p['label']} {p['date']}", fontsize=10, fontweight="bold")
    if i == 0:
        h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
        a1.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
fig.suptitle("Assam - Simulated tank temperature and PCM melt fraction on representative days\n"
             "(physics_lib lumped model, medoid NASA POWER weather, consensus #1 PCM per cluster)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])
png = os.path.join(OUT, "12_tank_temperature_melt_fraction.png")
fig.savefig(png, dpi=150); plt.close(fig)
print("  Saved", png)

fi = make_subplots(rows=ncl, cols=2, specs=[[{"secondary_y": True}] * 2] * ncl,
                   subplot_titles=[f"C{p['cid']} {p['pcm']} - {p['label']} {p['date']}" for p in panels])
for i, p in enumerate(panels):
    r, c = i // 2 + 1, i % 2 + 1
    d = p["day"]
    fi.add_trace(go.Scatter(x=d.local_hour, y=d.Tw, name="Tank T", line=dict(color="#e07b39"), showlegend=i == 0), r, c)
    fi.add_trace(go.Scatter(x=d.local_hour, y=d.T_amb_C, name="Ambient T", line=dict(color="gray", dash="dash"), showlegend=i == 0), r, c)
    fi.add_trace(go.Scatter(x=d.local_hour, y=d.melt_frac, name="Melt fraction", line=dict(color="#3b7dd8"), fill="tozeroy", showlegend=i == 0), r, c, secondary_y=True)
fi.update_layout(height=330 * ncl, template="plotly_white",
                 title="Assam - Simulated tank temperature and PCM melt fraction (representative days)")
html = os.path.join(OUT, "12_tank_temperature_melt_fraction_interactive.html")
fi.write_html(html)
print("  Saved", html)
