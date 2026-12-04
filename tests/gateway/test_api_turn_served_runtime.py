"""An API turn on the canonical path reports the runtime that answered, lock or no lock.

``/v1/runs`` reads the served pair for ``run.completed.runtime`` from the turn's usage. Only confirmed
model locks recorded it, so an unlocked turn that fell back (Antigravity Opus out of quota -> gemini-4-neon)
reported an empty runtime and the app kept naming the model it had asked for.
"""
from types import SimpleNamespace

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run_turn_runner import _settle_api_runtime_lock
from gateway.session_api_turn import api_execution

_AGY = "antigravity-subscription-directsdk"


def _settle(agent, settings):
    token = api_execution.set({"adapter": APIServerAdapter(PlatformConfig(enabled=True)), "settings": settings})
    try:
        captured, result = {"usage": {}}, {"final_response": "done"}
        _settle_api_runtime_lock(agent, result, captured)
        return result, captured["usage"].get("runtime")
    finally:
        api_execution.reset(token)


def test_unlocked_turn_records_the_fallback_that_answered():
    agent = SimpleNamespace(provider=_AGY, model="gemini-4-neon",
                            _hermes_api_runtime={"provider": _AGY, "model": "claude-opus-5-5"})
    result, runtime = _settle(agent, {"requested_runtime": {"provider": _AGY, "model": "claude-opus-5-5"},
                                      "route_source": "raw_request"})

    assert result["final_response"] == "done"  # an unlocked turn is never failed for falling back
    assert (runtime["provider"], runtime["model"]) == (_AGY, "gemini-4-neon")
    assert runtime["requested"] == {"provider": _AGY, "model": "claude-opus-5-5"}
    assert "model_lock" not in runtime


def test_a_confirmed_lock_still_fails_a_turn_served_by_another_runtime():
    agent = SimpleNamespace(provider=_AGY, model="gemini-4-neon",
                            _hermes_api_runtime={"provider": _AGY, "model": "claude-opus-5-5"})
    result, _ = _settle(agent, {"requested_runtime": {"provider": _AGY, "model": "claude-opus-5-5"},
                                "route_source": "session_model_lock", "confirmed_runtime_lock": True})

    assert result["failed"] is True and "confirmed model lock runtime mismatch" in result["error"]


def test_a_turn_outside_the_api_path_records_nothing():
    captured = {"usage": {}}
    _settle_api_runtime_lock(SimpleNamespace(provider="anthropic", model="claude-opus-5-5"), {}, captured)
    assert captured == {"usage": {}}
