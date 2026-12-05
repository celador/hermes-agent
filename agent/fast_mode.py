"""Bounded fast-mode windows (``/fast auto`` and ``/fast cold``).

``agent.service_tier``: ``None`` (normal), ``"priority"`` / ``"ultrafast"`` (static tiers,
pinned into ``agent.request_overrides`` at build time), ``"auto"`` (every user turn opens a
window of ``agent.fast_auto_seconds``) or ``"cold"`` (only a session's first turn,
no prior history, opens it). The provider's fast override is layered onto request
kwargs only while the window is open; only per-request params (``service_tier`` /
``speed``) vary, so the request body stays byte-identical. Anthropic keeps a separate
prompt cache per speed, so each Anthropic window boundary re-writes the prefix at the
new speed.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from typing import Any

BOUNDED_MODES = frozenset({"auto", "cold"})
DEFAULT_WINDOW_SECONDS = 60
# Documented fast-mode rate-limit headers; a limit of 0 means the organization has no fast
# capacity for the model (https://platform.claude.com/docs/en/build-with-claude/fast-mode).
_FAST_LIMIT_HEADERS = ("anthropic-fast-input-tokens-limit", "anthropic-fast-output-tokens-limit")
# Fast mode bills usage credits only; a Claude subscription (OAuth) without them gets this 429
# (``rate_limit_error``) with no fast-limit headers. It is an entitlement answer, not a throttle.
_FAST_CREDITS_PHRASE = "usage credits are required for fast mode"
#: ``status_callback`` kind of the one notice a fast refusal shows (API clients turn Fast off on it).
FAST_UNAVAILABLE_STATUS_KIND = "fast_unavailable"
FAST_CREDITS_NOTICE = "Fast mode needs Claude usage credits — continued at normal speed."
# How long a credential's fast refusal is remembered across agents (API turns rebuild the agent per
# request). Bought credits take effect after this, or after a gateway restart.
NO_FAST_TTL_SECONDS = 3600.0
# (provider, credential) -> (expiry on the monotonic clock, models; "*" = every model).
_NO_FAST_CREDENTIALS: dict[tuple[str, str], tuple[float, frozenset[str]]] = {}
_NO_FAST_LOCK = threading.Lock()
logger = logging.getLogger(__name__)
#: Tiers sent on every request of the session (OpenAI ``service_tier`` values; ``priority`` also
#: selects Anthropic/xAI fast mode). Ultrafast is OpenAI-only and gated per model.
STATIC_TIERS = frozenset({"priority", "ultrafast"})
# Codex app-server names for wire tiers it accepts (turn/start.serviceTier); a tier missing here is not sent.
CODEX_TIER_WORDS: dict[str, str] = {"priority": "fast"}
NORMAL_TIER_WORDS = frozenset({"", "normal", "default", "standard", "off", "none"})
# User/config word -> agent.service_tier. The single table every surface (config loaders, /fast
# on CLI / gateway / TUI) parses through, so a new tier is one edit.
SERVICE_TIER_WORDS: dict[str, str] = {
    "fast": "priority", "priority": "priority", "on": "priority",
    "ultrafast": "ultrafast", "ultra": "ultrafast", "auto": "auto", "cold": "cold",
}
# Typed /fast shorthands -> canonical /fast word (pickers always send the canonical value).
FAST_ARG_ALIASES: dict[str, str] = {"ultra": "ultrafast"}


def parse_service_tier(raw: Any) -> str | None:
    """``agent.service_tier`` for a user/config word; None for normal and for unknown words."""
    value = str(raw or "").strip().lower()
    return None if value in NORMAL_TIER_WORDS else SERVICE_TIER_WORDS.get(value)


def parse_exact_service_tier(raw: Any) -> str:
    """Strict :func:`parse_service_tier` for an explicit client pick: ``""`` pins normal, an unknown
    word raises ``ValueError`` instead of silently reading as normal."""
    value = str(raw or "").strip().lower()
    if value not in NORMAL_TIER_WORDS and value not in SERVICE_TIER_WORDS:
        raise ValueError(f"unknown service tier: {value}")
    return parse_service_tier(value) or ""


def service_tier_word(tier: Any) -> str:
    """The user-facing word for a stored tier (``priority`` -> ``fast``, None/"" -> ``normal``)."""
    return {"priority": "fast", None: "normal", "": "normal"}.get(tier, tier)


def begin_turn(agent: Any, conversation_history: Any) -> None:
    """Open (or refuse) the fast window at a user-turn boundary."""
    mode = getattr(agent, "service_tier", None)
    agent._fast_until = 0.0
    if mode not in BOUNDED_MODES:
        return
    if mode == "cold" and any(
        isinstance(m, dict) and m.get("role") in ("user", "assistant", "tool")
        for m in (conversation_history or ())
    ):
        return
    try:
        window = float(getattr(agent, "fast_auto_seconds", DEFAULT_WINDOW_SECONDS))
    except (TypeError, ValueError):
        window = DEFAULT_WINDOW_SECONDS
    agent._fast_until = time.monotonic() + max(window, 0.0)


def effective_request_overrides(agent: Any) -> dict[str, Any]:
    """``agent.request_overrides`` plus the fast override while the window is open, minus
    ``speed`` for a model this session learned has no fast capacity."""
    overrides = dict(getattr(agent, "request_overrides", None) or {})
    if getattr(agent, "service_tier", None) in BOUNDED_MODES and time.monotonic() < getattr(agent, "_fast_until", 0.0):
        from hermes_cli.models import resolve_fast_mode_overrides
        base_url = getattr(agent, "base_url", None)
        if getattr(agent, "api_mode", None) == "anthropic_messages":
            base_url = getattr(agent, "_anthropic_base_url", None) or base_url
        overrides.update(
            resolve_fast_mode_overrides(getattr(agent, "model", None), provider=getattr(agent, "provider", None), base_url=base_url) or {}
        )
    if "speed" in overrides and fast_mode_refused(agent):
        overrides.pop("speed", None)
    from agent.codex_service_tiers import apply_daybreak, negotiate_request_tier
    negotiate_request_tier(agent, overrides)
    apply_daybreak(agent, overrides)
    return overrides


def _error_text(api_error: Any) -> str:
    body = getattr(api_error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error")
        message = inner.get("message") if isinstance(inner, dict) else body.get("message")
        if isinstance(message, str):
            return message
    return str(getattr(api_error, "message", None) or api_error or "")


# LOCAL PATCH (fast-mode credits 429 retries at normal speed; fallback events name the served route, t_5a782be8)
def fast_mode_refusal(api_error: Any, api_kwargs: Any) -> str | None:
    """Why a 429 says fast speed can never work here, else None: ``"credits"`` (the account has no
    usage credits, which fast mode bills), ``"capacity"`` (a ``speed: "fast"`` request whose
    fast-mode limit header is 0). Neither is a rate limit: waiting, rotating keys or falling back to
    another model cannot help, while the same request at standard speed can."""
    if getattr(api_error, "status_code", None) != 429:
        return None
    if _FAST_CREDITS_PHRASE in _error_text(api_error).lower():
        return "credits"
    if not isinstance(api_kwargs, dict) or (api_kwargs.get("extra_body") or {}).get("speed") != "fast":
        return None
    headers = getattr(getattr(api_error, "response", None), "headers", None)
    if headers is None:
        return None
    return "capacity" if any(str(headers.get(name, "")).strip() == "0" for name in _FAST_LIMIT_HEADERS) else None


def _credential_key(agent: Any) -> tuple[str, str] | None:
    """``(provider, credential)`` for the key this agent sends: the pool entry id when the key is
    pooled (stable across OAuth refreshes), else a digest of the key. None without a key."""
    provider = str(getattr(agent, "provider", "") or "").strip().lower()
    entry_id = getattr(agent, "_credential_pool_entry_id", None)
    api_key = getattr(agent, "api_key", None) or getattr(agent, "_anthropic_api_key", None)
    if not (isinstance(entry_id, str) and entry_id):
        pool = getattr(agent, "_credential_pool", None)
        lookup = getattr(pool, "entry_id_for_api_key", None)
        try:
            entry_id = lookup(api_key) if lookup and api_key else None
        except Exception:  # health: allow BLE001 -- an unreadable pool falls back to the key digest
            entry_id = None
    if isinstance(entry_id, str) and entry_id:
        return provider, f"id:{entry_id}"
    if isinstance(api_key, str) and api_key:
        return provider, "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
    return None


def fast_mode_refused(agent: Any) -> bool:
    """True when ``speed`` must not be sent: this session learned the model has no fast capacity,
    or the credential in use was refused fast mode within :data:`NO_FAST_TTL_SECONDS`."""
    model = getattr(agent, "model", None)
    if model in (getattr(agent, "_fast_mode_unavailable_models", None) or ()):
        return True
    key = _credential_key(agent)
    if key is None:
        return False
    with _NO_FAST_LOCK:
        entry = _NO_FAST_CREDENTIALS.get(key)
        if entry is None:
            return False
        if entry[0] <= time.monotonic():
            _NO_FAST_CREDENTIALS.pop(key, None)
            return False
        return "*" in entry[1] or model in entry[1]


def mark_fast_mode_unavailable(agent: Any, *, credential_wide: bool = False) -> bool:
    """Stop sending ``speed`` for the current model for the rest of the session, and remember the
    refusal for this credential (every model when ``credential_wide``: no usage credits) so the
    next agent built for it does not ask again. False when the model was already marked, so the
    caller retries at most once per model."""
    model = getattr(agent, "model", None)
    unavailable = getattr(agent, "_fast_mode_unavailable_models", None)
    if not isinstance(unavailable, set):
        unavailable = agent._fast_mode_unavailable_models = set()
    if not model or model in unavailable:
        return False
    unavailable.add(model)
    key = _credential_key(agent)
    if key is not None:
        with _NO_FAST_LOCK:
            expiry, models = _NO_FAST_CREDENTIALS.get(key, (0.0, frozenset()))
            if expiry <= time.monotonic():
                models = frozenset()
            _NO_FAST_CREDENTIALS[key] = (
                time.monotonic() + NO_FAST_TTL_SECONDS, models | {"*" if credential_wide else model})
    return True


def announce_fast_mode_unavailable(agent: Any, reason: str) -> None:
    """One status line, shown now (not buffered with retry chatter): the turn goes on at normal speed.
    ``/v1/runs`` streams it as a ``provider.status`` ``fast_unavailable`` event, which an app reads to
    switch its Fast toggle off."""
    from agent.status_output import StatusText, with_provider_status
    model = str(getattr(agent, "model", "") or "")
    message = (FAST_CREDITS_NOTICE if reason == "credits"
               else f"Fast mode isn't available for {model} on this Anthropic organization — continued at normal speed.")
    text = with_provider_status(StatusText(message), FAST_UNAVAILABLE_STATUS_KIND, provider=str(
        getattr(agent, "provider", "") or ""), model=model, reason=reason, message=message)
    logger.warning(
        "%sFast mode refused for %s (%s); standard speed from here", getattr(agent, "log_prefix", ""), model, reason)
    agent._emit_status_kind(FAST_UNAVAILABLE_STATUS_KIND, text, origin="fast_mode_refusal")
