from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_VERSION = "phase1-v1"
MODEL_PATH = PROJECT_ROOT / "artifacts" / MODEL_VERSION / "pipeline.joblib"
FEATURE_COLUMNS = (
    "AGE_DIFF",
    "HEIGHT_DIFF",
    "REACH_DIFF",
    "PRIOR_FIGHTS_DIFF",
    "PRIOR_WIN_RATE_DIFF",
    "DAYS_SINCE_LAST_FIGHT_DIFF",
)
