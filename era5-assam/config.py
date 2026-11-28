"""
Shared paths and CDS API settings for the ERA5 Assam pipeline.

All paths are anchored to this folder, so scripts work regardless of the
current working directory.

CDS credentials are read from the local .cdsapirc file, with environment
variable fallback for convenience.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_ERA5_DIR = DATA_DIR / "raw" / "era5"
RAW_GRID_DIR = RAW_ERA5_DIR / "grid"
DOWNLOAD_STATUS_FILE = RAW_ERA5_DIR / "download_status.csv"

# Population-weighted points pipeline
RAW_POINTS_DIR = RAW_ERA5_DIR / "points"
POINTS_DOWNLOAD_STATUS_FILE = RAW_ERA5_DIR / "download_status_points.csv"

RAW_POPULATION_DIR = DATA_DIR / "raw" / "population"
RAW_BOUNDARY_DIR = DATA_DIR / "raw" / "boundary"
RAW_POWER_DIR = DATA_DIR / "raw" / "nasapower"
POWER_DOWNLOAD_STATUS_FILE = RAW_POWER_DIR / "download_status_power.csv"

PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_NAMED_DIR = PROCESSED_DIR / "by_location"
PROCESSED_GRID_DIR = PROCESSED_DIR / "grid"
CLIMATE_COMBINED_FILE = PROCESSED_DIR / "climate_assam_all.csv"

POPULATION_GRID_FILE = PROCESSED_DIR / "population_grid_points.csv"
SUNTIMES_FILE = PROCESSED_DIR / "suntimes.csv"
COMBINED_POINTS_FILE = PROCESSED_DIR / "climate_assam_points.csv"

PREPROCESSED_DIR = DATA_DIR / "preprocessed"
PLOTS_DIR = DATA_DIR / "plots"   # O1-v2: Rajasthan layout (data/plots/)
# Figure folders shared by all four states - see ../docs/PLOT_NAMING.md.
QC_PLOTS_DIR = PLOTS_DIR / "qc"
PREPROCESS_PLOTS_DIR = PLOTS_DIR / "preprocess"
SIGNATURE_PLOTS_DIR = PLOTS_DIR / "signatures"
CLUSTER_PLOTS_DIR = PLOTS_DIR / "clustering"
for _plot_dir in (QC_PLOTS_DIR, PREPROCESS_PLOTS_DIR, SIGNATURE_PLOTS_DIR, CLUSTER_PLOTS_DIR):
    _plot_dir.mkdir(parents=True, exist_ok=True)

CDSAPI_RC = BASE_DIR / ".cdsapirc"

# ---------------------------------------------------------------------------
# Phase 4+ (added 2026-11-15 for the Assam Objective-1 redo).
# Design-basis constants are the LOCKED Phase-3 values used by
# 04b_climate_signature.py / 04c_charging_ceiling_assam.py (300 L/day, 50 C
# delivery, 6 K approach, SHARE_PCM 0.5, 50 kg PCM bed). They are restated
# here so Phase 4-10 scripts import one source of truth; 04b/04c keep their
# own (identical) literals and are not modified. See docs/06_PHASE_4_DESIGN_BASIS.md.
# ---------------------------------------------------------------------------
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
CLIMATE_SIGNATURE_FILE = PROCESSED_DIR / "climate_signature_assam.csv"
PCM_DB_CSV = BASE_DIR / "PCM_data" / "data" / "PCM_Properties_cleaned_mice_pmm_detailed.csv"

T_DELIVERY_C = 50.0
DT_APPROACH_C = 6.0
TM_TARGET_C = T_DELIVERY_C + DT_APPROACH_C      # 56.0
DRAW_VOLUME_L_PER_DAY = 300.0   # cross-state design draw (was 100 until 2026-11-15)
SHARE_PCM = 0.5
ASSUMED_PCM_MASS_KG = 50.0


def ensure_data_dirs():
    for directory in (
        RAW_GRID_DIR,
        RAW_POINTS_DIR,
        RAW_POPULATION_DIR,
        RAW_BOUNDARY_DIR,
        RAW_POWER_DIR,
        PROCESSED_NAMED_DIR,
        PROCESSED_GRID_DIR,
        PREPROCESSED_DIR,
        PLOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_cds_credentials():
    """Read url and key from .cdsapirc or environment variables."""
    import os

    env_url = os.getenv("CDSAPI_URL")
    env_key = os.getenv("CDSAPI_KEY")
    if env_url and env_key:
        return env_url.strip(), env_key.strip()

    if not CDSAPI_RC.is_file():
        raise FileNotFoundError(
            f"CDS API config not found: {CDSAPI_RC}\n"
            "Add a .cdsapirc file in the pipeline folder, or set CDSAPI_URL and CDSAPI_KEY."
        )

    text = CDSAPI_RC.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(
            f"CDS config file is empty: {CDSAPI_RC}\n"
            "Copy the contents of .cdsapirc.example into this file, or set CDSAPI_URL and CDSAPI_KEY."
        )

    url = None
    key = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("url:"):
            url = line.split(":", 1)[1].strip()
        elif line.startswith("key:"):
            key = line.split(":", 1)[1].strip()

    if not url or not key:
        raise ValueError(
            f"Invalid or incomplete CDS config: {CDSAPI_RC}\n"
            "Expected two lines or set CDSAPI_URL and CDSAPI_KEY:\n"
            "  url: https://cds.climate.copernicus.eu/api\n"
            "  key: <your-copernicus-api-key>"
        )

    return url, key


def get_cdsapi_client():
    import cdsapi

    url, key = load_cds_credentials()
    return cdsapi.Client(url=url, key=key)


# ---------------------------------------------------------------------------
# O1-v2 (2026-11-26): names required by the Rajasthan REFERENCE Phase 2.5-4
# scripts (04_preprocess_assam.py / 04b_climate_signature_assam.py /
# 05_cluster_assam.py are those reference scripts, run on Assam data).
# Design basis stays ASSAM's (50 C delivery, 6 K approach, 300 L/day, 50 kg,
# SHARE_PCM 0.5); PCA_N_COMPONENTS = 4 as in pcm_shared_config.py.
# ---------------------------------------------------------------------------
T_DELIVERY_C = 50.0
DT_APPROACH_C = 6.0
TM_TARGET_C = T_DELIVERY_C + DT_APPROACH_C
PCA_N_COMPONENTS = 4
COVERAGE_TARGET = 0.875
MAX_MATCH_HOURS = 3
T_MAINS_EST_C_TODO = ("Reference 04b uses T_mains = Ta_mean - 2 for its own L_required column; "
                      "the Assam basis max(5, Ta_mean - 6) is applied to the cluster profile "
                      "by 06_prepare_phase4_inputs_assam.py.")
DAILY_AGGREGATES_FILE = PROCESSED_DIR / "daily_aggregates_assam.csv"
DAILY_AGGREGATES_SUMMARY_FILE = PROCESSED_DIR / "daily_aggregates_assam_summary.csv"
RAW_KOPPEN_DIR = DATA_DIR / "raw" / "koppen"
KOPPEN_RASTER_FILE = RAW_KOPPEN_DIR / "Beck_KG_V1_present_0p0083.tif"
KOPPEN_LEGEND_FILE = RAW_KOPPEN_DIR / "legend.txt"
