"""Per-user profile memory.

Profiles are stored as JSON files inside ``state/profiles/<user_id>.json``.
The profile is a small dictionary of distilled facts (name, interests,
preferences) – *not* a replay of the conversation history.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .config import settings
from .llm import build_llm

_DEFAULT_PROFILE: Dict[str, Any] = {
    "name": None,
    "interests": [],
    "preferences": {},
    "notes": [],
}


def _profile_path(user_id: str) -> Path:
    safe = "".join(c for c in user_id if c.isalnum() or c in "-_") or "default"
    return settings.profiles_dir / f"{safe}.json"


def load_profile(user_id: str) -> Dict[str, Any]:
    """Load the user's profile, returning the default skeleton if absent."""
    path = _profile_path(user_id)
    if not path.exists():
        return dict(_DEFAULT_PROFILE)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(_DEFAULT_PROFILE)


def save_profile(user_id: str, profile: Dict[str, Any]) -> None:
    """Persist ``profile`` to disk."""
    _profile_path(user_id).write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )


_UPDATE_PROMPT = """You maintain a small JSON profile of facts the assistant
should remember about the user across sessions. Only record stable,
high-signal facts (name, recurring interests, stated preferences). Never
copy raw conversation turns. Keep lists short (<= 8 items) and deduplicate.

Existing profile (JSON):
{profile}

Latest user message:
\"\"\"{user_message}\"\"\"

Latest assistant reply (for context, do NOT store verbatim):
\"\"\"{assistant_message}\"\"\"

Return ONLY a JSON object with the SAME schema as the existing profile
(keys: name, interests, preferences, notes). If nothing new is worth
recording, return the existing profile unchanged.
"""


def update_profile(
    user_id: str, user_message: str, assistant_message: str
) -> Dict[str, Any]:
    """Ask the small LLM to distil new facts into the profile and persist it."""
    current = load_profile(user_id)
    llm = build_llm(role="router")
    prompt = _UPDATE_PROMPT.format(
        profile=json.dumps(current, ensure_ascii=False),
        user_message=user_message[:1000],
        assistant_message=assistant_message[:1000],
    )
    try:
        result = llm.invoke(prompt)
        text = getattr(result, "content", str(result)).strip()
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            updated = json.loads(text[start : end + 1])
            # Defensive: keep only known keys.
            merged = {k: updated.get(k, current.get(k)) for k in _DEFAULT_PROFILE}
            save_profile(user_id, merged)
            return merged
    except Exception:
        pass
    return current


def render_profile(user_id: str) -> str:
    """Return a short human-readable rendering of the profile."""
    p = load_profile(user_id)
    return json.dumps(p, ensure_ascii=False, indent=2)
