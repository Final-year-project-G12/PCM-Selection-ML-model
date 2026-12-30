# Common-plant simulation protocol (written 2026-12-30, before the first run)

The frozen preregistrations in `common_simulation/` are not edited. This run has its own protocol.

- **Simulator:** `common_simulation/sim_v2.py` (capsule heat transfer), unchanged. It failed its one
  experiment comparison, so it is **unvalidated**: read differences between PCMs, not absolute values.
- **Plant, all states:** 100 L tank, 2.0 m² collector, 175 L/day, bimodal draw, 30 kg PCM, mains = air
  temperature (daily mean).
- **Delivery:** state headline (60 °C RJ and TN, 50 °C UK and AS) plus 45 and 55 °C.
- **Weather:** NASA POWER 2016-2025, the regime medoid and 4 other points (seed 20261223).
- **Cases:** water-only tank, the new Top-3, and (RJ, TN, AS, where regimes are unchanged) the old Top-1.
- **Supercooling check:** every PCM case again with freezing hysteresis (datasheet value, else 3 K), all states.
- **Measure:** annual auxiliary energy. Gain = water-only minus PCM (positive = PCM helps).
- **Reading rule:** a gain or a new-versus-old difference under 1 % of annual demand is reported as
  "no meaningful difference". Rankings are **not** changed from these results.
