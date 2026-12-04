"""Anthropic's "Usage credits are required for fast mode." 429 is a fast-mode refusal, not a rate limit.

A Claude subscription (OAuth) has no usage credits, and fast mode bills credits only. The 429 carries
``rate_limit_error`` and no fast-limit headers, so it used to take the rate-limit path: three retries,
a rotation to the second pooled Anthropic account (same answer), both accounts benched for the model,
the session refused Opus and fell back to another provider. The request must instead go again on the
same credential at normal speed, leave the pool alone, say so once, and later agents built for that
credential (API turns rebuild the agent per request) must not ask for fast speed again.

Real ``anthropic`` errors, the real turn error handler and a real ``CredentialPool``.
"""
from __future__ import annotations

import time

import anthropic
import httpx
import pytest

from agent import fast_mode
from agent.agent_runtime_helpers import extract_api_error_context, recover_with_credential_pool
from agent.credential_pool import STATUS_EXHAUSTED, CredentialPool, PooledCredential
from agent.error_classifier import classify_api_error
from agent.status_output import PROVIDER_STATUS_ATTR
from agent.turn_api_error import handle_api_error
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState

_CREDITS_MSG = "Usage credits are required for fast mode."
_FAST_KWARGS = {"model": "claude-opus-5-5", "extra_body": {"speed": "fast"}}


@pytest.fixture(autouse=True)
def _fresh_registry():
    fast_mode._NO_FAST_CREDENTIALS.clear()
    yield
    fast_mode._NO_FAST_CREDENTIALS.clear()


def _entry(entry_id: str, priority: int) -> PooledCredential:
    return PooledCredential.from_dict("anthropic", {
        "id": entry_id, "label": entry_id, "auth_type": "oauth", "priority": priority,
        "access_token": f"***{entry_id}", "refresh_token": f"rt-{entry_id}",
        "base_url": "https://api.anthropic.com", "source": "manual",
        "expires_at_ms": int((time.time() + 30 * 86400) * 1000),
    })


def _429(message: str, *, retry_after=None) -> anthropic.RateLimitError:
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": message}}
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
                              json=body, headers=headers)
    return anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


class _Agent:
    log_prefix, provider, api_mode = "", "anthropic", "anthropic_messages"
    base_url, model = "https://api.anthropic.com", "claude-opus-5-5"
    service_tier, thinking_callback = "priority", None
    _fallback_activated = False

    def __init__(self, pool: CredentialPool, entry_id: str | None = None):
        self._credential_pool = pool
        entry = next(e for e in pool.entries() if e.id == entry_id) if entry_id else pool.select()
        self._credential_pool_entry_id, self.api_key = entry.id, entry.runtime_api_key
        self.request_overrides = {"speed": "fast"}  # a static /fast tier, pinned at build time
        self._fast_mode_unavailable_models: set = set()
        self.statuses: list = []

    def _emit_status_kind(self, kind, message, *, origin):
        self.statuses.append((kind, message))

    def _recover_with_credential_pool(self, **kwargs):
        return recover_with_credential_pool(self, **kwargs)

    def _swap_credential(self, entry):
        self._credential_pool_entry_id, self.api_key = entry.id, entry.runtime_api_key
        return True

    def __getattr__(self, name):  # rungs this error never reaches are no-ops here
        return lambda *args, **kwargs: None


def _handle(agent, error, retry_count=0):
    return handle_api_error(
        agent, api_error=error, _retry=TurnRetryState(), thinking_spinner=None, messages=[], api_messages=[],
        api_kwargs=dict(_FAST_KWARGS), system_message=None, active_system_prompt="sys", conversation_history=[],
        approx_tokens=0, retry_count=retry_count, max_retries=3, compression_attempts=0,
        max_compression_attempts=3, api_call_count=1, api_request_id="req", api_start_time=time.time(),
        effective_task_id="task", turn_id="turn")


def test_credits_429_retries_now_on_the_same_credential_at_normal_speed_and_leaves_the_pool_alone():
    pool = CredentialPool(provider="anthropic", entries=[_entry("acct1", 0), _entry("acct2", 1)])
    agent = _Agent(pool)
    assert fast_mode.effective_request_overrides(agent) == {"speed": "fast"}

    verdict = _handle(agent, _429(_CREDITS_MSG))

    assert (verdict.action, verdict.retry_count) == ("continue", 0)  # the retry is immediate, not a backoff
    assert agent._credential_pool_entry_id == "acct1"  # same credential: no rotation
    assert [e.id for e in pool.entries() if e.last_status == STATUS_EXHAUSTED] == []  # nothing benched
    assert getattr(pool.select(model=agent.model), "id", None) == "acct1"
    assert "speed" not in fast_mode.effective_request_overrides(agent)  # the retry goes at normal speed
    [(kind, line)] = agent.statuses  # one notice, shown now
    assert kind == fast_mode.FAST_UNAVAILABLE_STATUS_KIND
    assert line == fast_mode.FAST_CREDITS_NOTICE
    assert getattr(line, PROVIDER_STATUS_ATTR) == {
        "kind": "fast_unavailable", "provider": "anthropic", "model": "claude-opus-5-5", "reason": "credits",
        "message": fast_mode.FAST_CREDITS_NOTICE}


def test_the_next_agent_on_that_credential_never_asks_for_fast_and_another_credential_still_does():
    pool = CredentialPool(provider="anthropic", entries=[_entry("acct1", 0), _entry("acct2", 1)])
    _handle(_Agent(pool, "acct1"), _429(_CREDITS_MSG))

    # API turns build a new agent per request: the refusal belongs to the credential, for every model.
    rebuilt = _Agent(pool, "acct1")
    rebuilt.model = "claude-fable-5-2"
    assert "speed" not in fast_mode.effective_request_overrides(rebuilt)
    assert fast_mode.effective_request_overrides(_Agent(pool, "acct2")) == {"speed": "fast"}


def test_the_refusal_is_forgotten_after_its_ttl(monkeypatch):
    pool = CredentialPool(provider="anthropic", entries=[_entry("acct1", 0)])
    _handle(_Agent(pool), _429(_CREDITS_MSG))
    later = time.monotonic() + fast_mode.NO_FAST_TTL_SECONDS + 1
    monkeypatch.setattr(fast_mode.time, "monotonic", lambda: later)
    assert fast_mode.effective_request_overrides(_Agent(pool)) == {"speed": "fast"}


def test_a_repeat_refusal_on_the_same_model_falls_through_to_normal_handling():
    """One immediate retry per model: a second credits 429 (nothing left to drop) is not swallowed."""
    agent = _Agent(CredentialPool(provider="anthropic", entries=[_entry("acct1", 0)]))
    assert fast_mode.mark_fast_mode_unavailable(agent, credential_wide=True) is True
    assert fast_mode.mark_fast_mode_unavailable(agent, credential_wide=True) is False


def test_a_true_rate_limit_429_still_takes_the_rate_limit_path():
    pool = CredentialPool(provider="anthropic", entries=[_entry("acct1", 0), _entry("acct2", 1)])
    agent = _Agent(pool)
    error = _429("This request would exceed your account's rate limit. Please try again later.", retry_after=524)
    assert fast_mode.fast_mode_refusal(error, _FAST_KWARGS) is None

    retry_now, rotated = recover_after_classification(
        agent, error, classify_api_error(error, provider=agent.provider, model=agent.model), TurnRetryState(),
        status_code=429, error_context=extract_api_error_context(error), messages=[], api_messages=[],
    )

    assert (retry_now, rotated, agent._credential_pool_entry_id) == (True, True, "acct2")
    assert agent.statuses == []
    assert fast_mode.effective_request_overrides(agent) == {"speed": "fast"}


def test_refusal_reasons():
    assert fast_mode.fast_mode_refusal(_429(_CREDITS_MSG), {}) == "credits"
    assert fast_mode.fast_mode_refusal(_429("Rate limit reached."), _FAST_KWARGS) is None
    assert fast_mode.fast_mode_refusal(RuntimeError(_CREDITS_MSG), _FAST_KWARGS) is None
