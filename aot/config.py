"""Settings read from .env. One place, so every module agrees."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CH_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CH_USER = os.getenv("CLICKHOUSE_USER", "default")
CH_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "")
CH_DB = os.getenv("CLICKHOUSE_DATABASE", "aot")
CH_SECURE = os.getenv("CLICKHOUSE_SECURE", "1") == "1"
CH_PORT = int(os.getenv("CLICKHOUSE_PORT", "8443" if CH_SECURE else "8123"))

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
# Orchestrator and sub-agent models. Override in .env if the ids change.
MODEL_ORCHESTRATOR = os.getenv("MODEL_ORCHESTRATOR", "mistral-large-latest")
MODEL_SUBAGENT = os.getenv("MODEL_SUBAGENT", "mistral-small-latest")
MODEL_CRITIC = os.getenv("MODEL_CRITIC", "mistral-medium-latest")

DATA_RAW = ROOT / "data_raw" / "m5"

# M5 day d_1 is 2011-01-29. The public files end at d_1941 (2016-05-22).
M5_START = "2011-01-29"
M5_LAST_OBSERVED = "2016-05-22"

# Default backtest cutoff: the last 28 days of the public data are hidden from the model.
BACKTEST_CUTOFF = "2016-04-24"
HORIZON = 28
CONTEXT_DAYS = int(os.getenv("CONTEXT_DAYS", "730"))
