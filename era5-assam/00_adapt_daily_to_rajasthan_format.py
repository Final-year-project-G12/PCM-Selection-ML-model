"""
Adapter: Assam daily_aggregates_assam.csv (NASA POWER true-daily, 80 pts x
3652 days) -> the column names the Rajasthan reference 04b expects, plus the
per-point Tier-2 summary built with Rajasthan's OWN build_summary()
definitions (copied verbatim from era5-rajasthan/02b_build_daily_aggregates.py:
CLOUDY_KT_THRESHOLD 0.3, SAI == kt_daily_mean, CCI = corr(GHI, GHI_clearsky),
annualised HDD18/CDD24 from daily-mean T2M, monsoon_index = Jun-Sep GHI /
annual GHI).

Only difference: Assam's daily GHI integral was built by Assam's 02b (hourly
sum) rather than Rajasthan's trapezoid -- the raw hourly POWER files for all
80 Assam points are not on disk, so the integral cannot be rebuilt here.
"""
import numpy as np
import pandas as pd
from config import PROCESSED_DIR, DAILY_AGGREGATES_FILE, DAILY_AGGREGATES_SUMMARY_FILE

CLOUDY_KT_THRESHOLD = 0.3
MONSOON_MONTHS = [6, 7, 8, 9]


def build_summary(daily_df):  # verbatim from era5-rajasthan/02b_build_daily_aggregates.py
    rows = []
    for point_id, g in daily_df.groupby("point_id"):
        g = g.copy()
        g["month"] = pd.to_datetime(g["date"]).dt.month
        ghi = g["GHI_Wh_m2"].dropna()
        kt = g["kt_daily"].dropna()
        GHI_daily_kWh = (ghi / 1000.0).mean() if not ghi.empty else np.nan
        kt_daily_mean = kt.mean() if not kt.empty else np.nan
        kt_daily_std = kt.std() if not kt.empty else np.nan
        SAI = kt_daily_mean
        cloudy_frac = (kt < CLOUDY_KT_THRESHOLD).mean() if not kt.empty else np.nan
        gg = g.dropna(subset=["GHI_Wh_m2", "GHI_clearsky_Wh_m2"])
        CCI = gg["GHI_Wh_m2"].corr(gg["GHI_clearsky_Wh_m2"]) if len(gg) >= 3 else np.nan
        t_mean = g["T2M_mean"].dropna()
        n_years_spanned = max(pd.to_datetime(g["date"]).dt.year.nunique(), 1)
        HDD18 = (18.0 - t_mean).clip(lower=0).sum() / n_years_spanned if not t_mean.empty else np.nan
        CDD24 = (t_mean - 24.0).clip(lower=0).sum() / n_years_spanned if not t_mean.empty else np.nan
        dtr = (g["T2M_max"] - g["T2M_min"]).dropna()
        DTR_true = dtr.mean() if not dtr.empty else np.nan
        monthly_mean_ghi = g.dropna(subset=["GHI_Wh_m2"]).groupby("month")["GHI_Wh_m2"].mean()
        seasonality = (monthly_mean_ghi.std() / monthly_mean_ghi.mean()
                       if len(monthly_mean_ghi) >= 2 and monthly_mean_ghi.mean() else np.nan)
        annual_mean = ghi.mean() if not ghi.empty else np.nan
        monsoon_mean = g.loc[g["month"].isin(MONSOON_MONTHS), "GHI_Wh_m2"].dropna().mean()
        monsoon_index = (monsoon_mean / annual_mean
                         if annual_mean and not np.isnan(annual_mean) else np.nan)
        rows.append({"point_id": point_id, "n_days": len(g), "GHI_daily_kWh": GHI_daily_kWh,
                     "SAI": SAI, "kt_daily_mean": kt_daily_mean, "kt_daily_std": kt_daily_std,
                     "cloudy_frac": cloudy_frac, "CCI": CCI, "HDD18": HDD18, "CDD24": CDD24,
                     "DTR_true": DTR_true, "seasonality": seasonality,
                     "monsoon_index": monsoon_index})
    return pd.DataFrame(rows)


src = PROCESSED_DIR / "daily_aggregates_assam_src.csv"
d = pd.read_csv(src)
out = pd.DataFrame({
    "point_id": d["point_id"], "date": d["date"],
    "GHI_Wh_m2": d["GHI_daily_kWh"] * 1000.0,
    "GHI_clearsky_Wh_m2": d["GHIcs_daily_kWh"] * 1000.0,
    "kt_daily": d["kt_daily"],
    "T2M_min": d["Ta_min_true"], "T2M_max": d["Ta_max_true"], "T2M_mean": d["Ta_mean_true"],
    "RH2M_mean": d["RH_mean_true"], "WS10M_mean": d["wind_mean_true"],
})
out.to_csv(DAILY_AGGREGATES_FILE, index=False)
summ = build_summary(out)
summ.to_csv(DAILY_AGGREGATES_SUMMARY_FILE, index=False)
print(f"daily rows {len(out):,}, points {out.point_id.nunique()}; summary rows {len(summ)}")
print(summ.describe().T[["mean", "min", "max"]].round(3).to_string())
