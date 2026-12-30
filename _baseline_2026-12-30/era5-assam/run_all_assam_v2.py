"""
run_all_assam_v2.py  (O1-v2)
Runs the whole Assam Objective-1 v2 pipeline in dependency order, each stage
in its own process, stopping at the first failure (later stages read earlier
outputs). Mirrors era5-rajasthan/run_all_rajasthan.py.

    python run_all_assam_v2.py            # pipeline + all figures
    python run_all_assam_v2.py pipeline   # pipeline only
    python run_all_assam_v2.py plots      # figures only (pipeline outputs must exist)

    python run_all_assam_v2.py pipeline --from 03b_agreement_analysis.py   # resume

Raw ERA5 NetCDF + NASA POWER JSON for all 80 points are in data/raw/ (copied
from PCM-Selection-ML-model/era5-assam/data/raw, values verified identical).
Not run here: 00a grid (data/processed/population_grid_points.csv - the verified
80-point grid, kept as the fixed input), 00c elevation, 00_unzip / 01 / 01b / 01c /
01d downloads (raw files already in data/raw). Everything else is regenerated
from data/raw by this script.
01c (medoid hourly weather, public NASA POWER API) runs automatically only if
a medoid's files are missing.
"""
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PY = sys.executable

PIPELINE = [
    "00b_build_suntimes.py --force",   # sun-event times (pvlib SPA) for the 80 points
    "02b_build_daily_aggregates_assam.py",  # NASA POWER hourly -> IST daily table (*_src.csv)
    "02_combine_assam.py",          # O1-v2: raw ERA5 + POWER -> sun-event table (timestamp fix)
    "00_adapt_daily_to_rajasthan_format.py",
    "03b_agreement_analysis.py",
    "04_preprocess_assam.py",
    "04b_climate_signature_assam.py",
    "05_cluster_assam.py",
    "06_prepare_phase4_inputs_assam.py",
    "@medoid_weather",
    "05a_level_b_regime_shift_assam.py",
    "07_feasibility_filter.py",
    "07_feasibility_filter.py --anchor nominal",
    "07b_feasibility_mains_sensitivity.py",
    "08_mcdm_ranking.py",
    "10_physics_validation.py",
    "08_phase8_supercooling_sweep.py",
    "11_seasonal_pcm_sensitivity.py",
    "09_recommendation_cards.py",
]
PLOTS = [
    "00d_population_grid_viz.py",
    "03_plots_raw.py",
    "03b_interactive_raw_qa.py",
    "04c_postprocess_plots.py",
    "04c_interactive_postprocess_qc.py",
    "05b_cluster_interactive.py",
    "05d_plots_comprehensive.py",
    "PLOTSV2/phase1_data_collection_assam.py",
    "PLOTSV2/phase3_climate_signature_assam.py",
    "PLOTSV2/generate_assam_plots.py",
    "PLOTSV2/plot12_tank_simulated_assam.py",
    "PLOTSV2/verify_01_preprocessing_assam.py",
    "PLOTSV2/verify_02_clustering_assam.py",
    "PLOTSV2/verify_03_feasibility_assam.py",
    "PLOTSV2/verify_04_ranking_assam.py",
    "PLOTSV2/comparison_plots_assam.py",
    "PLOTSV2/09_mcdm_vs_physics_agreement.py",
    "PLOTSV2/comparison_phase3_tmcap_old_vs_new.py",
    "PLOTSV2/comparison_phase5_lrequired_before_after.py",
    "PLOTSV2/build_plots_folder_assam.py",
]


def medoid_weather_ok():
    med = pd.read_csv(HERE / "data/processed/cluster_medoids_assam.csv")["medoid_point"]
    raw = HERE / "data/raw/nasapower"
    return all(len(list(raw.glob(f"power_{m}_20*.json"))) >= 10 for m in med)


def run(step, stop_on_fail):
    if step == "@medoid_weather":
        if medoid_weather_ok():
            print("  [OK] medoid hourly weather already on disk")
            return True
        step = "01c_download_nasapower_medoids.py"
    parts = step.split()
    script = HERE / parts[0]
    log = HERE / "outputs" / "plotlogs" / f"{script.stem}{'_' + parts[1].strip('-') if len(parts) > 1 else ''}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([PY, script.name] + parts[1:], cwd=script.parent, stdout=fh, stderr=subprocess.STDOUT,
                            env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}).returncode
    print(f"  [{'OK' if rc == 0 else 'FAILED'}] {step}  ({time.time() - t0:.0f}s)  log: {log.relative_to(HERE)}")
    if rc != 0 and stop_on_fail:
        sys.exit(f"Stopped at {step}")
    return rc == 0


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = PIPELINE
    if "--from" in sys.argv:
        start = sys.argv[sys.argv.index("--from") + 1]
        steps = PIPELINE[[s.split()[0] for s in PIPELINE].index(start):]
    if which in ("all", "pipeline"):
        print("== PIPELINE"); [run(s, True) for s in steps]
    if which in ("all", "plots"):
        print("== FIGURES"); res = [run(s, False) for s in PLOTS]
        print(f"  figures: {sum(res)}/{len(res)} scripts OK")
