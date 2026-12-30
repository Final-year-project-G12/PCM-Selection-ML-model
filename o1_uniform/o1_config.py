"""Shared Objective 1 settings. A state differs from COMMON only through STATE_OVERRIDES,
and every override carries its reason."""

COMMON = dict(
    delivery_C=60.0,          # headline; Chopra 2023 (Indian household study)
    sensitivity_C=(45.0, 55.0),
    approach_K=7.0,           # project choice, no literature source
    daily_draw_L=175.0,       # project choice (O2 RJ/TN declared deviation)
    pcm_mass_kg=30.0,         # project choice, no literature source
    pcm_share=0.5,            # pcm_shared_config.SHARE_PCM
    cp_water=4.186,
    mains_offset_K=0.0,       # T_mains = Ta; no sourced rule exists
    window_low=-5.0, window_high=8.0, relax_step_K=2.0, max_relax=4, min_after_window=5,
    band_C=(42.0, 70.0),
    kappa_start=0.7, kappa_step=0.1, min_survivors=8, latent_floor_kJ_kg=100.0,
    mc_draws=5000,
    criteria=["Tm_fitness", "latent_heat", "vol_latent_heat", "thermal_conductivity",
              "cycling", "supercooling", "corrosion"],
)

# state -> {setting: (value, reason)}
STATE_OVERRIDES = {
    "rajasthan": {},
    "tamilnadu": {},
    "uttarakhand": {"delivery_C": (50.0, "User decision 2026-12-30. Partly climate: cloudier, so lower worst-month "
                                         "charging ceiling (at 60 C: 54-58 C against RJ 56-61, TN 61-62).")},
    "assam": {"delivery_C": (50.0, "User decision 2026-12-30. Partly climate: at 60 C the charging ceiling would be "
                                   "about 58 C, below TN (61-62) but not below every RJ regime (56-61).")},
}

# Literature PCMs kept: only the three that do not duplicate a manufacturer row.
LITERATURE_KEEP = ["Myristic-Palmitic eutectic (58/42)", "Palmitic-Stearic eutectic (64.2/35.8)",
                   "Paraffin wax (generic)"]

STATES = list(STATE_OVERRIDES)


def settings(state):
    s = dict(COMMON)
    s.update({k: v for k, (v, _) in STATE_OVERRIDES[state].items()})
    return s
