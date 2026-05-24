"""Configuration loaded from environment variables / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the agent."""

    nebius_api_key: str = os.getenv("NEBIUS_API_KEY", "")
    nebius_base_url: str = os.getenv(
        "NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/"
    )
    # Main reasoning / tool-calling model. gpt-oss-120b is an open-weight
    # agentic model on Nebius Token Factory with configurable reasoning,
    # full CoT visibility and strong OpenAI-compatible tool use -- ideal
    # for a LangGraph ReAct loop.
    agent_model: str = os.getenv(
        "AGENT_MODEL", "openai/gpt-oss-120b"
    )
    # Tiny / fast model for the router, summariser and profile-updater roles.
    # Gemma-2-2b-it is the cheapest text model on the catalog (same price as
    # Llama-3.1-8B but ~2.7x faster: 80 Tok/s vs 30 Tok/s) and is more than
    # enough for one-shot JSON classification and short prose distillation.
    router_model: str = os.getenv(
        "ROUTER_MODEL", "google/gemma-3-27b-it"
    )

    data_dir: Path = Path(__file__).resolve().parent.parent / "data"
    state_dir: Path = Path(__file__).resolve().parent.parent / "state"
    checkpoint_db: Path = state_dir / "checkpoints.sqlite"
    profiles_dir: Path = state_dir / "profiles"

    max_iterations: int = 12


settings = Settings()
settings.state_dir.mkdir(parents=True, exist_ok=True)
settings.profiles_dir.mkdir(parents=True, exist_ok=True)
settings.data_dir.mkdir(parents=True, exist_ok=True)
