"""Configuration and environment loading for the AI Support Ticket Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODULES_DIR = REPO_ROOT / "data" / "modules"
DEFAULT_PAST_TICKETS = REPO_ROOT / "data" / "tickets" / "past_tickets.json"
DEFAULT_INDEX_DIR = REPO_ROOT / "index"
DEFAULT_INDEX_FILE = DEFAULT_INDEX_DIR / "kb_index.json"

VALID_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")
VALID_ROLES = ("client", "support", "functional", "developer")


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader (no external dependency required)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    index_dir: Path
    modules_dir: Path
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str
    llm_timeout_seconds: float
    llm_input_cost_per_1m: float
    llm_output_cost_per_1m: float
    candidate_name: str
    cache_enabled: bool


def load_settings() -> Settings:
    _load_dotenv(REPO_ROOT / ".env")
    index_dir = Path(os.getenv("INDEX_DIR", str(DEFAULT_INDEX_DIR)))
    if not index_dir.is_absolute():
        index_dir = REPO_ROOT / index_dir
    modules_dir = Path(os.getenv("MODULES_DIR", str(DEFAULT_MODULES_DIR)))
    if not modules_dir.is_absolute():
        modules_dir = REPO_ROOT / modules_dir

    provider = os.getenv("LLM_PROVIDER", "none").strip().lower() or "none"
    model = os.getenv("LLM_MODEL", "hybrid-local-v1").strip() or "hybrid-local-v1"

    return Settings(
        index_dir=index_dir,
        modules_dir=modules_dir,
        llm_provider=provider,
        llm_model=model,
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "10")),
        llm_input_cost_per_1m=float(os.getenv("LLM_INPUT_COST_PER_1M", "0.0")),
        llm_output_cost_per_1m=float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0.0")),
        candidate_name=os.getenv("CANDIDATE_NAME", "Your Name").strip() or "Your Name",
        cache_enabled=os.getenv("ENABLE_CACHE", "true").strip().lower() in ("1", "true", "yes"),
    )
