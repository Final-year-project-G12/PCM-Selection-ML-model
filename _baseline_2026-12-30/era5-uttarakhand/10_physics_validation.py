# SUPERSEDED (2026-12-23): legacy rank check, kept for history. Do not quote its rho values.
# Current check: common_simulation/run_v2.py (plan: common_simulation/PREREGISTRATION.md).
"""
10_physics_validation.py
============================
PHASE 7 — PHYSICS-BASED VALIDATION (Objective 1 plan v3.0, Section 10)

NOT deferred to future work. The plan is explicit about why this can't be
skipped: "Everything up to [MCDM] produces a preference ordering. Nothing
in it establishes that a higher-ranked PCM actually performs better...
this phase makes the claim falsifiable." Independent MCDM methods agreeing
with each other is close to a tautology if they're all fed the same
matrix — this script is the independent check.

TOOL CHOICE (matches plan v3.0 Section 10.1 exactly)
--------------------------------------------------------
Python grey-box lumped-enthalpy tank model — the plan's own PRIMARY
choice, explicitly over EnergyPlus (rejected: "no supported path to place
a latent-heat PCM inside the tank node network") and CFD (rejected: "out
of scope and unnecessary... a well-calibrated lumped model validated
against published experiment is appropriate").

MODEL (3-phase, adapted from Barqawi2025's ODE structure — already
extracted in your Sources/Barqawi2025DynamicSimulationPCM_SWH_summary.md
Eqs. 1-16 — combined with the collector-coupling form used there)
--------------------------------------------------------------------------
Two coupled lumped nodes: tank water (Tw) and PCM (Tp or melt fraction f
during the isothermal plateau at Tm). Three phases per the PCM's thermal
state (pre-melt sensible, isothermal melting, post-melt sensible), driven
hour-by-hour for a full REAL year of the cluster's medoid point's actual
daily GHI/temperature data (data/processed/daily_aggregates_uttarakhand.csv
from 02b — this is real measured/reanalysis-derived data, not synthetic).

Each hourly step is solved with BACKWARD EULER (implicit), not forward
Euler — the water-tank time constant here (~minutes, given a
well-coupled coil) is short relative to an hourly step, so forward Euler
would be numerically unstable; backward Euler is unconditionally stable
for this linear system and is a single closed-form 2x2 solve per step, no
iterative solver needed.

STATED ASSUMPTIONS — all of these are documented choices, not measured
values, exactly like every other stated assumption elsewhere in this
pipeline. Report them as such if you cite results from this script.
--------------------------------------------------------------------------
  RECONCILED (2026-09) — tank mass, PCM mass, collector area, and the
  draw schedule used to be sized independently from Barqawi2025's own
  "mid-configuration" (150kg tank, 2.5m^2 collector, 28kg PCM, 2x75kg/day
  draws), which is a SMALLER household than the one
  04b_climate_signature.py actually sized the MCDM's L_required criterion
  for (300kg/day draw, 150kg PCM). That mismatch meant this script was
  physics-testing a different system than the one the PCM ranking was
  built around. Quantified in two steps:
    1. With the old 28kg PCM, latent storage covered only ~25% of one
       day's draw energy -- fixed by resizing PCM mass to 150kg (below),
       which covers ~137%, plausibly sufficient on its own.
    2. That alone barely moved the result (still ~16-19% solar fraction),
       because a SECOND inconsistency was exposed: Barqawi2025's 2.5 m^2
       collector was sized for THEIR 150kg tank, not this project's 300kg
       one. At Uttarakhand's typical ~4.8 kWh/m^2/day insolation, a 2.5 m^2
       collector at 70% efficiency delivers ~8.4 kWh/day against a
       ~12.2 kWh/day demand for a 300kg draw -- only ~69% coverage even
       under ideal (100%-coupling, no-loss) conditions, before accounting
       for rate-limited charging and overnight ambient loss. Fixed by
       scaling the collector area by Barqawi2025's OWN collector-to-tank
       ratio (2.5 m^2 / 150 kg) applied to the 300kg tank -- the same
       "scale up their reference design, don't invent a new number"
       principle used for the PCM volume/area below, completed
       consistently across every household-scale component instead of
       reconciling only some of them and leaving others inconsistent.
  hc, hp, and COLLECTOR_EFF (all per-unit-area or intrinsic properties,
  not overall system size) are UNCHANGED throughout.
  Tank water mass Mw          300 kg   (matches 04b's DRAW_MASS_KG=300 —
                                         the water mass this project's own
                                         L_required criterion assumes gets
                                         heated from mains to delivery temp)
  Collector-tank coil area Ac  5.0 m^2  (scaled from Barqawi2025's
                                         2.5 m^2 / 150 kg ratio, applied to
                                         the 300kg tank above -- not an
                                         independent guess)
  Water-coil HTC hc            1500 W/m^2K  (Barqawi2025 — unchanged)
  Collector efficiency eff     0.70     (mid-range of Al-Mamun2023's cited
                                         45-73% FPC efficiency band — unchanged)
  PCM volume                   0.1705 m^3  (sized so PCM mass = 150 kg at
                                         this database's own median solid
                                         density, 880 kg/m^3 — matching
                                         04b's ASSUMED_PCM_MASS_KG=150,
                                         not Barqawi2025's smaller example)
  PCM-water HTC hp             800 W/m^2K  (Barqawi2025 — unchanged; a
                                         property of contact/flow quality,
                                         not overall system size)
  PCM surface area Ap          17.05 m^2  (scaled from Barqawi2025's
                                         3.5 m^2 / 0.035 m^3 to preserve
                                         the SAME specific surface area,
                                         100 m^2 per m^3 of PCM — i.e.
                                         geometric similarity for a scaled-
                                         up encapsulated-PCM heat exchanger,
                                         not an independent guess)
  Draws                        2/day, 150 kg each, 07:00 and 19:00 local
                                         (IST) — same schedule/times as
                                         before, mass doubled so the two
                                         draws total 300kg/day, matching
                                         04b's DRAW_VOLUME_L=300
  Target delivery temperature  50 C      (same T_delivery used throughout
                                         this pipeline's Tm_target rule)
  Ambient temp                 daily sinusoid built from that day's real
                                         Ta_min_true/Ta_max_true, peak 17:00
                                         local, trough 05:00 local — a
                                         standard diurnal-cycle assumption
                                         (a single sinusoid can't hit both a
                                         05:00 trough and a 14:00 peak; 05:00
                                         was kept as the better-justified
                                         anchor, see simulate_pcm_swh_year's
                                         inline comment)

CALIBRATION CHECK (plan v3.0 Table 16)
------------------------------------------
Annual solar fraction is expected to land in the 54-84% published range
for SWH systems (Table 16). This script reports where every simulated
result falls relative to that band — if results are systematically
outside it, that's a signal to revisit the tank/collector parameters
above before trusting the Spearman rho, not something to silently accept.

OUTPUT INTERPRETATION (plan v3.0 Table 17 — all three outcomes are
publishable, decide now that you'll report whichever one you get)
--------------------------------------------------------------------------
  rho > 0.8       : MCDM ranking predicts physical performance (strong)
  0.4 < rho < 0.8 : partial agreement (the most likely outcome, still good —
                    identify which criterion is driving disagreement)
  rho < 0.4       : MCDM ranking doesn't predict performance — diagnose
                    which criterion/weight is wrong, report before/after

INPUT  : data/processed/daily_aggregates_uttarakhand.csv   (02b's output)
         data/processed/suntimes.csv                       (00b's output)
         data/processed/clustering/cluster_assignments_uttarakhand.csv
         data/processed/pcm/mcdm_full_scores_by_cluster.csv
           (confirmed to exist, ~115 rows = 4 clusters x 27-30 survivors)

         IMPORTANT CONTEXT this file's rows will carry into this script:
         with K=4 the clusters' Tm_target values sit within ~2C of each
         other (55.2-57.0C), so the 27-30 feasibility survivors per
         cluster overlap heavily and the #1 consensus PCM is shared by
         most clusters. That means the candidate lists going into
         this script are near-identical — any differentiation between clusters
         this script finds has to come purely from each cluster's own
         GHI/temperature driving data, not from different PCMs being
         simulated. That is exactly the role this phase is meant to play
         per your own 08_mcdm_ranking.py's diagnostic note: "differentiation
         would need to show up in Phase 7 physics simulation (solar
         fraction per regime), not in the candidate list itself." This
         script is not a formality here — it is the last remaining place
         your project's core "different regimes need different PCMs"
         claim can still be demonstrated.

         Also worth carrying into how you interpret this script's Spearman
         rho: your audited TOPSIS-vs-GRA correlation is rho = -0.930 —
         i.e. the two methods actively DISAGREE, not just weakly agree.
         The consensus_rank this script validates against is a Borda
         compromise between two opposed rankings, not a well-agreed-upon
         signal. A weak Spearman rho here (physics vs. consensus) could
         mean the physics doesn't support the ranking — or it could mean
         the ranking itself was never well-defined to begin with. Report
         both possibilities; don't assume the physics model is at fault
         if rho comes out low.

OUTPUT : data/processed/pcm/physics_validation_results.csv
           one row per (cluster_id, pcm_name): simulated annual solar
           fraction, hours/year delivery target met, complete cycles/year
         data/processed/pcm/physics_validation_spearman.csv
           one row per cluster: Spearman rho vs. MCDM consensus rank

HOW TO RUN:
  python 10_physics_validation.py

This can take a few minutes (full year, hourly steps, every feasibility
survivor in every cluster) — that's expected, not a hang.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import PROCESSED_DIR, SUNTIMES_FILE

DAILY_FILE = PROCESSED_DIR / "daily_aggregates_uttarakhand.csv"
ASSIGN_FILE = PROCESSED_DIR / "clustering" / "cluster_assignments_uttarakhand.csv"
SCORES_FILE = PROCESSED_DIR / "pcm" / "mcdm_full_scores_by_cluster.csv"
OUT_RESULTS = PROCESSED_DIR / "pcm" / "physics_validation_results.csv"
OUT_SPEARMAN = PROCESSED_DIR / "pcm" / "physics_validation_spearman.csv"

# ─── Stated tank/collector assumptions (see docstring) ──────────────────
# M_W_KG, A_C_M2, V_PCM_M3, A_P_M2 reconciled 2026-09 to
# 04b_climate_signature.py's own household sizing (300kg draw, 150kg PCM)
# -- see docstring for why, including why the collector needed scaling too.
M_W_KG = 300.0
C_W_JKGK = 4186.0
A_C_M2 = 5.0
H_C_WM2K = 1500.0
COLLECTOR_EFF = 0.70

V_PCM_M3 = 0.1705
H_P_WM2K = 800.0
A_P_M2 = 17.05
DEFAULT_PCM_DENSITY_KG_M3 = 800.0
DEFAULT_CP_JKGK = 2000.0
# Your pcm_database_uttarakhand.csv DOES carry density_* / Cp_* columns
# (confirmed by direct inspection, not just a truncated terminal preview —
# an earlier version of this comment incorrectly said otherwise). These
# defaults are a genuine per-row fallback only, used via .get() below
# whenever a specific candidate's density/Cp is NaN — likely the
# literature-added rows (which your earlier terminal output showed
# without TC_W_mK either), not the full database. Worth a quick check of
# how many of your 55 candidates actually hit this fallback before citing
# results, since the manufacturer-sourced rows should mostly have real values.

# ─── Ambient tank heat-loss term (BUG FIX v3.1, kept — this is a real
# physics fix, not state-specific) ────────────────────────────────────
# The original model omitted tank-to-ambient losses.  Without this term the
# tank stays at delivery temperature all night, producing solar fractions of
# 90-99% and 0-1 complete PCM freeze-melt cycles per year — both outside the
# published 54-84% SF benchmark band (plan v3.0 Table 16) and physically
# unrealistic for a domestic solar water heater.
#
# UA_TANK_W_K represents the total conductance of the tank shell to ambient
# air.  For a well-insulated 300 L stainless-steel tank (resized 2026-09
# from the original 150 L example to match this project's own 300kg draw
# sizing -- see the M_W_KG note above) with 50 mm mineral wool insulation
# (k ~ 0.04 W/m*K): geometric similarity scales outer area by 2^(2/3) from
# the original ~1.5 m^2 at 150 L to ~2.4 m^2 at 300 L; with the same
# effective U-value ~0.8 W/m^2*K, UA ~ 1.9 W/K -- close enough to the
# already-used 2.0 W/K conservative estimate that no change is needed here.
# Uttarakhand note: if you're modeling a high-altitude installation
# (colder nights, more wind exposure than a plains installation), this
# constant is arguably too low, not too high — 2.0 W/K is a plains/
# moderate-climate estimate. Consider raising it for high-Himalaya
# clusters specifically if you want a more climate-appropriate loss term.
UA_TANK_W_K = 2.0   # W/K  tank-to-ambient conductance (stated assumption)

DRAW_HOURS_LOCAL = [7, 19]
DRAW_MASS_KG = 150.0   # 2 draws x 150kg = 300kg/day, matching 04b's
                       # DRAW_VOLUME_L=300 (resized 2026-09 from 75kg)
# NOTE (2026-11-10): state-specific 50 C delivery basis. pcm_shared_config.py (Rajasthan / Tamil Nadu) uses 60 C.
# Decided 2026-11: Uttarakhand keeps this 50 C basis (Tm_target 57 C). See docs/uttarakhand/00_MASTER_OVERVIEW.md,
# section 'Delivery and melting-target basis'.
T_DELIVERY_C = 50.0

MAX_PCMS_PER_CLUSTER = 20      # safety cap. Your audited database has 55
                                # total candidates, but every cluster's
                                # feasibility survivor count is 29
                                # (27-30 across the 4 clusters — see
                                # the docstring note above on why). 20 < 29,
                                # so THIS CAP DOES BIND for you, unlike
                                # what an earlier version of this comment
                                # assumed. Raise this to >=29 if you want
                                # every survivor simulated rather than just
                                # the top 20 by consensus_rank.
BENCHMARK_SF_LOW, BENCHMARK_SF_HIGH = 0.54, 0.84   # plan v3.0 Table 16

# Fallback ambient temperature used only if a hour's Tamb array is somehow
# unavailable (should not normally trigger). The original Tamil Nadu
# version of this script used 30.0C (a tropical coastal-plain mean) as
# its fallback — inappropriate for Uttarakhand, which spans a cooler,
# more continental/mountainous climate. 20.0C is a rough Uttarakhand
# annual-mean approximation, not a measured value; this only matters if
# the fallback path actually triggers, which would itself indicate a
# data problem worth investigating rather than silently absorbing.
FALLBACK_TAMB_C = 20.0


def _require_columns(df, cols, file_label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"\n  ERROR: {file_label} is missing required column(s): {missing}")
        print(f"  Columns actually present: {list(df.columns)}")
        print("  Fix the upstream script that produces this file, or adjust "
              "this script's column names to match, before continuing.")
        raise SystemExit(1)


def pick_medoid_point(assign_df, cluster_id):
    sub = assign_df[assign_df["cluster_id"] == cluster_id]
    # NOTE: your soft-membership audit found max_membership_prob has
    # collapsed to 1.000 for every point (i.e. the GMM is behaving like a
    # hard clustering in practice, not a genuinely soft/probabilistic
    # one). That means idxmax() below is very likely just picking the
    # FIRST point in this cluster whenever there's a tie at 1.000 —
    # effectively arbitrary, not a real "most representative point"
    # selection. This is a different medoid definition than
    # 09_recommendation_cards.py uses (nearest to the cluster's lat/lon
    # centroid) — the two scripts may not agree on which point represents
    # a given cluster. Worth deciding which definition you actually want
    # and using it consistently in both places before citing "the medoid
    # point" in your writeup.
    return sub.loc[sub["max_membership_prob"].idxmax(), "point_id"]


def pick_representative_year(daily_point_df):
    daily_point_df = daily_point_df.copy()
    daily_point_df["year"] = pd.to_datetime(daily_point_df["date"]).dt.year
    counts = daily_point_df.groupby("year").size()
    best_year = counts.idxmax()
    return daily_point_df[daily_point_df["year"] == best_year].sort_values("date").reset_index(drop=True)


def build_hourly_drivers(year_df, sun_df, point_id):
    """Returns hourly arrays (len = 24*n_days):
      Tc        — collector coil temperature driving the tank [C]
      T_mains   — mains water temperature (constant within a day) [C]
      hour_of_day — local hour 0-23
      Tamb      — raw ambient air temperature [C] (needed by tank loss term)
    """
    sun_local = sun_df[sun_df["point_id"] == point_id].copy()
    sun_local["date"] = pd.to_datetime(sun_local["date"]).dt.date
    sun_local["time_utc"] = pd.to_datetime(sun_local["time_utc"], utc=True)
    sun_pivot = sun_local.pivot_table(index="date", columns="event", values="time_utc", aggfunc="first")

    Tc_all, Tmains_all, hour_all, Tamb_all = [], [], [], []

    for _, day in year_df.iterrows():
        d = pd.to_datetime(day["date"]).date()
        ta_mean = day["Ta_mean_true"]
        ta_min = day.get("Ta_min_true", ta_mean - 4)
        ta_max = day.get("Ta_max_true", ta_mean + 4)
        ghi_kwh = day["GHI_daily_kWh"]
        # T_mains estimate: same unsourced Ta_mean-2.0 approximation used
        # elsewhere in this pipeline. The Objective 1 hardening plan flags
        # replacing this with a Kusuda-Achenbach ground-temperature model
        # as a Person-A task — that fix, if made, should be applied here
        # too for consistency, not just in the main pipeline's L_required
        # calculation.
        t_mains = ta_mean - 2.0

        if d in sun_pivot.index and pd.notna(sun_pivot.loc[d].get("sunrise", pd.NaT)) \
                and pd.notna(sun_pivot.loc[d].get("sunset", pd.NaT)):
            sr = sun_pivot.loc[d, "sunrise"] + pd.Timedelta(hours=5, minutes=30)
            ss = sun_pivot.loc[d, "sunset"] + pd.Timedelta(hours=5, minutes=30)
            sunrise_hr = sr.hour + sr.minute / 60.0
            sunset_hr = ss.hour + ss.minute / 60.0
        else:
            # fallback: annual-average sunrise/sunset. Average annual
            # daylength is close to 12h at essentially any latitude by
            # symmetry, so this fallback pair (unlike FALLBACK_TAMB_C
            # above) needs little state-specific adjustment.
            sunrise_hr, sunset_hr = 6.25, 18.25

        daylen_hr = max(sunset_hr - sunrise_hr, 1.0)
        imax_kw = (ghi_kwh * np.pi) / (2.0 * daylen_hr) if ghi_kwh == ghi_kwh else 0.0
        imax_wm2 = max(imax_kw, 0.0) * 1000.0

        for h in range(24):
            if sunrise_hr <= h <= sunset_hr:
                isolar = imax_wm2 * np.sin(np.pi * (h - sunrise_hr) / daylen_hr)
            else:
                isolar = 0.0
            # diurnal ambient sinusoid: trough 05:00 local (well-justified —
            # pre-dawn minimum). A single sinusoid's peak is then
            # necessarily 12h later, at 17:00, not 14:00 as an earlier
            # version of this comment claimed — that combination is
            # mathematically impossible for one sinusoid (peak-to-trough
            # must be exactly half the period). 17:00 is itself a
            # physically defensible afternoon-thermal-lag peak, especially
            # for valley/mountainous terrain, so the trough anchor (05:00)
            # was kept and the comment corrected instead of forcing an
            # unrealistic ~02:00 trough to hit a 14:00 peak.
            tamb = (ta_min + ta_max) / 2 + (ta_max - ta_min) / 2 * np.sin(
                2 * np.pi * (h - 5) / 24 - np.pi / 2) if (ta_max == ta_max and ta_min == ta_min) else ta_mean
            tc = tamb + COLLECTOR_EFF * isolar / 20.0    # Barqawi2025 Eq. 3 form
            Tc_all.append(tc)
            Tmains_all.append(t_mains)
            hour_all.append(h)
            Tamb_all.append(tamb)   # <-- raw ambient temp, separate from Tc

    return np.array(Tc_all), np.array(Tmains_all), np.array(hour_all), np.array(Tamb_all)


def simulate_pcm_swh_year(Tc, T_mains, hour_of_day, pcm_row, tamb_arr=None, dt=3600.0):
    Tm = pcm_row["Tm_C"]
    Hf = pcm_row["latent_heat_kJ_kg"] * 1000.0   # J/kg
    density = pcm_row.get("density_solid_kg_m3", np.nan)
    if not (density == density):
        density = DEFAULT_PCM_DENSITY_KG_M3
    Mp = density * V_PCM_M3

    Cp_s = pcm_row.get("Cp_solid_kJ_kgK", np.nan)
    Cp_l = pcm_row.get("Cp_liquid_kJ_kgK", np.nan)
    Cp_s = Cp_s * 1000.0 if Cp_s == Cp_s else DEFAULT_CP_JKGK
    Cp_l = Cp_l * 1000.0 if Cp_l == Cp_l else DEFAULT_CP_JKGK

    a = 1.0 / (M_W_KG * C_W_JKGK / (H_C_WM2K * A_C_M2))     # 1/tau_w
    eta = (H_P_WM2K * A_P_M2) / (H_C_WM2K * A_C_M2)
    b = a * eta
    tau_ps = Mp * Cp_s / (H_P_WM2K * A_P_M2)
    tau_pl = Mp * Cp_l / (H_P_WM2K * A_P_M2)
    Qp_max = Hf * Mp

    Tw = T_mains[0] + 10.0
    Tp = Tw
    phase = 1
    Qp = 0.0
    n_complete_cycles = 0
    was_liquid_this_day = False

    solar_delivered_total = 0.0
    demand_total = 0.0
    hours_target_met = 0

    for i in range(len(Tc)):
        tc, tmains, h = Tc[i], T_mains[i], hour_of_day[i]
        tamb = tamb_arr[i] if tamb_arr is not None else FALLBACK_TAMB_C

        # Tank-to-ambient heat loss [J] this step:  Q_loss = UA * (Tw - tamb) * dt
        # Incorporated into the backward-Euler denominator to maintain
        # unconditional stability (treats loss as linear in Tw at step end).
        loss_coeff = UA_TANK_W_K * dt / (M_W_KG * C_W_JKGK)   # dimensionless

        if phase == 1:
            # Backward-Euler solve of the coupled tank/PCM-sensible system:
            #   Tw_new = Tw + dt*[a*(tc-Tw_new) - loss*(Tw_new-tamb) + b*(Tp_new-Tw_new)]
            #   Tp_new = Tp + dt*c*(Tw_new-Tp_new)  ->  Tp_new = (Tp + dt*c*Tw_new)/(1+dt*c)
            # Substituting Tp_new into the first equation and solving for
            # Tw_new gives a numerator term of dt*b*Tp alone (Tp at the OLD
            # step, since it enters only via the Tp_new substitution above).
            # An earlier version added a spurious extra dt*b*dt*c*Tw term
            # here (verified by hand-deriving the 2x2 linear solve and by
            # direct numerical comparison: for Tw=45, Tp=44, Tc=60, Tamb=20,
            # 1hr step, the erroneous formula gave Tw_new=91.0C against the
            # correct 59.3C) — fixed 2026-09.
            c = 1.0 / tau_ps
            denom1 = 1 + dt * a + dt * b + loss_coeff
            Tw_new = ((Tw + dt * a * tc + loss_coeff * tamb) * (1 + dt * c)
                      + dt * b * Tp) / \
                     (denom1 * (1 + dt * c) - dt * b * dt * c)
            Tp_new = (Tp + dt * c * Tw_new) / (1 + dt * c)
            Tw, Tp = Tw_new, Tp_new
            if Tp >= Tm:
                phase, Tp, Qp = 2, Tm, 0.0
        elif phase == 2:
            denom = 1 + dt * a + dt * b + loss_coeff
            Tw_new = (Tw + dt * a * tc + dt * b * Tm + loss_coeff * tamb) / denom
            # Signed exchange with the melting-plateau reservoir: Tw>Tm
            # melts more PCM (Qp rises), Tw<Tm (e.g. overnight) refreezes
            # already-melted PCM and releases stored latent heat back into
            # the tank (Qp falls). An earlier version clamped this to
            # max(0, ...), so Qp only ever rose — the tank could draw heat
            # from the PCM node every night without the tracked stored
            # energy ever depleting, and there was no way back to phase 1
            # for a PCM that started melting but never fully melted in a
            # day. Fixed 2026-09.
            dQ = H_P_WM2K * A_P_M2 * (Tw_new - Tm) * dt
            Qp += dQ
            Tw = Tw_new
            if Qp >= Qp_max:
                phase = 3
                Tp = Tm + max(0.0, Qp - Qp_max) / (Mp * Cp_l + 1e-9)
                was_liquid_this_day = True
            elif Qp <= 0.0:
                # Gave back all stored latent heat without ever finishing
                # melting — PCM has fully refrozen; hand off to phase 1's
                # sensible-solid model, carrying over any "excess" cooling
                # below Tm the same way phase 2->3 carries over excess
                # heating above Tm.
                phase = 1
                Tp = Tm - max(0.0, -Qp) / (Mp * Cp_s + 1e-9)
                Qp = 0.0
        else:  # phase 3
            # Same backward-Euler system as phase 1, with tau_pl (liquid)
            # instead of tau_ps (solid) — see phase 1's comment for the
            # numerator fix (dt*b*Tp alone, not dt*b*(Tp + dt*c*Tw)).
            c = 1.0 / tau_pl
            denom1 = 1 + dt * a + dt * b + loss_coeff
            Tw_new = ((Tw + dt * a * tc + loss_coeff * tamb) * (1 + dt * c)
                      + dt * b * Tp) / \
                     (denom1 * (1 + dt * c) - dt * b * dt * c)
            Tp_new = (Tp + dt * c * Tw_new) / (1 + dt * c)
            Tw, Tp = Tw_new, Tp_new
            if Tp < Tm:
                phase = 1
                if was_liquid_this_day:
                    n_complete_cycles += 1
                    was_liquid_this_day = False

        if Tw >= T_DELIVERY_C:
            hours_target_met += 1

        if h in DRAW_HOURS_LOCAL:
            demand_energy = DRAW_MASS_KG * C_W_JKGK * max(0.0, T_DELIVERY_C - tmains)
            solar_energy = DRAW_MASS_KG * C_W_JKGK * max(0.0, min(Tw, T_DELIVERY_C) - tmains)
            demand_total += demand_energy
            solar_delivered_total += solar_energy
            Tw = (Tw * (M_W_KG - DRAW_MASS_KG) + tmains * DRAW_MASS_KG) / M_W_KG

    solar_fraction = solar_delivered_total / demand_total if demand_total > 0 else np.nan
    return {
        "annual_solar_fraction": solar_fraction,
        "hours_target_met_per_year": hours_target_met,
        "complete_cycles_per_year": n_complete_cycles,
    }


def main():
    print("=" * 68)
    print("  Phase 7 — Grey-Box Physics Validation — Uttarakhand")
    print("=" * 68)

    for f in (DAILY_FILE, SUNTIMES_FILE, ASSIGN_FILE, SCORES_FILE):
        if not f.exists():
            print(f"\n  ERROR: {f} not found.")
            return

    daily_all = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    sun_df = pd.read_csv(SUNTIMES_FILE)
    assign_df = pd.read_csv(ASSIGN_FILE)
    scores_df = pd.read_csv(SCORES_FILE)

    _require_columns(scores_df, ["cluster_id", "consensus_rank", "name", "Tm_C", "latent_heat_kJ_kg"],
                      "mcdm_full_scores_by_cluster.csv")
    _require_columns(daily_all, ["point_id", "date", "Ta_mean_true", "GHI_daily_kWh"],
                      "daily_aggregates_uttarakhand.csv")

    all_results, spearman_rows = [], []

    for cid in sorted(assign_df["cluster_id"].unique()):
        medoid = pick_medoid_point(assign_df, cid)
        year_df = pick_representative_year(daily_all[daily_all["point_id"] == medoid])
        if len(year_df) < 300:
            print(f"\n  Cluster {int(cid)}: medoid {medoid} has only {len(year_df)} usable days "
                  f"in its best year — skipping (need a more complete year).")
            continue

        Tc, T_mains, hour_of_day, Tamb = build_hourly_drivers(year_df, sun_df, medoid)
        print(f"\n  Cluster {int(cid)}  medoid={medoid}  "
              f"year={pd.to_datetime(year_df['date']).dt.year.iloc[0]}  "
              f"({len(year_df)} days, {len(Tc)} hourly steps)  "
              f"[UA_TANK={UA_TANK_W_K} W/K ambient loss active]")

        candidates = scores_df[scores_df["cluster_id"] == cid].sort_values("consensus_rank")
        candidates = candidates.head(MAX_PCMS_PER_CLUSTER)

        for _, pcm_row in candidates.iterrows():
            sim = simulate_pcm_swh_year(Tc, T_mains, hour_of_day, pcm_row, tamb_arr=Tamb)
            in_band = BENCHMARK_SF_LOW <= sim["annual_solar_fraction"] <= BENCHMARK_SF_HIGH
            all_results.append({
                "cluster_id": cid, "medoid_point": medoid, "name": pcm_row["name"],
                "consensus_rank": pcm_row["consensus_rank"],
                "annual_solar_fraction": sim["annual_solar_fraction"],
                "in_benchmark_band_54_84pct": in_band,
                "hours_target_met_per_year": sim["hours_target_met_per_year"],
                "complete_cycles_per_year": sim["complete_cycles_per_year"],
            })
            print(f"    {pcm_row['name']:35s}  rank={int(pcm_row['consensus_rank'])}  "
                  f"SF={sim['annual_solar_fraction']*100:5.1f}%  "
                  f"{'[in band]' if in_band else '[OUT OF BAND]'}  "
                  f"cycles/yr={sim['complete_cycles_per_year']}")

        if len(candidates) >= 3:
            rho, pval = spearmanr(candidates["consensus_rank"],
                                   [r["annual_solar_fraction"] for r in all_results[-len(candidates):]])
            # consensus_rank: 1=best; solar_fraction: higher=better -> expect NEGATIVE rho
            # for good agreement. Report the sign-corrected rho (positive = agreement).
            rho_agreement = -rho if rho == rho else np.nan
            interp = ("strong agreement" if rho_agreement > 0.8 else
                      "partial agreement" if rho_agreement > 0.4 else
                      "weak agreement — diagnose before trusting the MCDM ranking here")
            spearman_rows.append({"cluster_id": cid, "n_candidates": len(candidates),
                                   "spearman_rho": rho_agreement, "p_value": pval,
                                   "interpretation": interp})
            print(f"    Spearman rho (MCDM rank vs. simulated solar fraction): "
                  f"{rho_agreement:.3f}  ({interp})")
        else:
            print(f"    [SKIP] <3 candidates — Spearman rho not meaningful for this cluster.")

    results_df = pd.DataFrame(all_results)
    spearman_df = pd.DataFrame(spearman_rows)
    results_df.to_csv(OUT_RESULTS, index=False)
    spearman_df.to_csv(OUT_SPEARMAN, index=False)

    print("\n" + "=" * 68)
    print("  DONE")
    print(f"  Saved: {OUT_RESULTS}")
    print(f"  Saved: {OUT_SPEARMAN}")
    if len(results_df):
        pct_in_band = results_df["in_benchmark_band_54_84pct"].mean() * 100
        print(f"\n  {pct_in_band:.0f}% of all simulations landed in the published "
              f"54-84% solar-fraction benchmark band (plan v3.0 Table 16).")
        if pct_in_band < 50:
            print("  [NOTE] Less than half in-band. This was already investigated (2026-09):")
            print("    M_W_KG/A_C_M2/V_PCM_M3/A_P_M2/draw schedule were reconciled to")
            print("    04b_climate_signature.py's own household sizing (300kg draw, 150kg")
            print("    PCM), scaling the collector by Barqawi2025's own collector-to-tank")
            print("    ratio -- solar fraction barely moved (proportional scaling doesn't")
            print("    change a ratio-based metric like solar fraction; confirmed by the")
            print("    near-zero mean Spearman rho before AND after). The low result now")
            print("    looks like a genuine climate-vs-design-ratio finding for Uttarakhand,")
            print("    not a remaining sizing inconsistency. Further raising these numbers")
            print("    without a new external justification would be tuning toward a")
            print("    target, not fixing a bug -- don't do that.")
    if len(spearman_df):
        print(f"\n  Mean Spearman rho across clusters: {spearman_df['spearman_rho'].mean():.3f}")
        print("  Report per plan v3.0 Table 17 — ALL THREE outcome bands are publishable")
        print("  if diagnosed; don't chase a specific number.")
    print("=" * 68)


if __name__ == "__main__":
    main()