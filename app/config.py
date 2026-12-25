"""Central configuration. Everything is read from environment variables (or a .env file)."""
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ---- Data source -----------------------------------------------------------
# "mock"   -> reads data/seed_project.json (+ local simulated updates). No accounts needed.
# "github" -> reads live GitHub Issues from GITHUB_REPO using GITHUB_TOKEN.
DATA_SOURCE = os.getenv("DATA_SOURCE", "mock").lower()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO = os.getenv("GITHUB_REPO", "")  # e.g. "your-username/atlas-project"
SEED_FILE = ROOT / "data" / "seed_project.json"

# ---- LLM -------------------------------------------------------------------
# Any provider supported by langchain's init_chat_model: google_genai, groq, openai, ...
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google_genai")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
# Leave unset for newer models with fixed sampling; set e.g. LLM_TEMPERATURE=0 for older ones.
_temp = os.getenv("LLM_TEMPERATURE", "").strip()
LLM_TEMPERATURE = float(_temp) if _temp else None

# ---- Embeddings ------------------------------------------------------------
# "default" -> Chroma's built-in all-MiniLM-L6-v2 (runs locally, ~80 MB download on first use)
# "hash"    -> tiny dependency-free embedding used only for offline tests/CI
EMBEDDINGS = os.getenv("EMBEDDINGS", "default")

# ---- Agent limits (keep low for free-tier rate limits) ----------------------
MAX_SUBQUESTIONS = int(os.getenv("MAX_SUBQUESTIONS", "4"))
MAX_TOOL_STEPS = int(os.getenv("MAX_TOOL_STEPS", "3"))
SHORT_TERM_TURNS = int(os.getenv("SHORT_TERM_TURNS", "6"))

# ---- Storage ---------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / ".data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR = DATA_DIR / "chroma"
MEMORY_DB = Path(os.getenv("MEMORY_DB", DATA_DIR / "memory.db"))
MOCK_UPDATES_FILE = DATA_DIR / "mock_updates.json"
SYNC_STATE_FILE = DATA_DIR / "sync_state.json"


def today() -> datetime:
    """'Now' for the agent. Override with AS_OF=2026-12-20 to make demos reproducible."""
    as_of = os.getenv("AS_OF")
    if as_of:
        return datetime.fromisoformat(as_of).replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)
