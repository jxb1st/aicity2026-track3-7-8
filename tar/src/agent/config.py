"""Runtime config — env-var loading, model names, defaults.

Usage:
    from src.agent.config import CFG, require_gemini_key

The .env file (gitignored) lives at the project root and must define
GEMINI_API_KEY before any Gemini call. vLLM server URL is read from the env
var AGENTIC_VLLM_URL (or written by the SLURM script to a file the runner
discovers).
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            os.environ.setdefault(k, v)


_load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Config:
    vllm_url: str = os.environ.get("AGENTIC_VLLM_URL", "http://localhost:8000/v1")
    vllm_model: str = os.environ.get(
        "AGENTIC_VLLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct"
    )
    gemini_api_key: str | None = os.environ.get("GEMINI_API_KEY")
    gemini_flash_model: str = "gemini-2.5-flash"
    gemini_pro_model: str = "gemini-2.5-pro"
    num_frames: int = 16
    # 4096 — val_100 showed 7 temporal_localization items still hit
    # MAX_TOKENS at 2048 because Pro's thinking is voracious on temporal-
    # reasoning prompts. Gemini bills for actual tokens used, so the upper
    # cap only costs more on items that truly need it (~$0.025 → $0.05 per
    # such item, totalling pennies).
    max_new_tokens: int = 4096
    budget_usd_default: float = 500.0
    concurrency_default: int = 8
    hf_home: str = os.environ.get("HF_HOME", "./.cache/huggingface")


CFG = Config()
os.environ.setdefault("HF_HOME", CFG.hf_home)


def require_gemini_key() -> str:
    if not CFG.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not set. Add it to .env at project root or export "
            f"it. Project root: {PROJECT_ROOT}"
        )
    return CFG.gemini_api_key


def vllm_server_status_file() -> Path:
    """Where the vLLM SLURM script writes the live server URL."""
    return PROJECT_ROOT / "outputs" / "agentic_v1" / "vllm_server.txt"


def read_vllm_url() -> str:
    """Read live vLLM URL from the status file the SLURM script writes.

    Falls back to env-var / default if the file doesn't exist (handy for local
    dev). Raises loud if the file exists but is empty (server died mid-run).
    """
    p = vllm_server_status_file()
    if p.is_file():
        text = p.read_text().strip()
        if not text:
            raise RuntimeError(
                f"vLLM status file {p} is empty — server likely died. "
                f"Check slurm_logs/ for the latest vllm_qwen3vl_8b_server-*.out"
            )
        return text
    return CFG.vllm_url
