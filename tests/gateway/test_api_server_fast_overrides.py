"""LOCAL PATCH (Irios Fast toggle on /v1/runs): ``model_options {"fast": true}`` must reach the
provider as request params, not only as ``agent.service_tier``. The messaging gateway resolves a
static tier into ``request_overrides`` (gateway/run_turn_prepare.py); /v1/runs did not, so a fast
run was billed and served at normal speed.
"""
import pytest

import run_agent  # noqa: F401
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


@pytest.fixture
def adapter_and_capture(monkeypatch):
    captured = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.clear()
            captured.update(kwargs)

    monkeypatch.setattr("run_agent.AIAgent", FakeAgent)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs",
                        lambda: {"provider": "anthropic", "base_url": "https://api.anthropic.com",
                                 "request_overrides": {"extra_body": {"keep": 1}}})
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "claude-opus-5-5")
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {})
    monkeypatch.setattr("gateway.run.GatewayRunner._load_reasoning_config", staticmethod(lambda model="": None))
    monkeypatch.setattr("gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    monkeypatch.setattr("tools.toolsets._get_platform_tools", lambda *_: set())
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    monkeypatch.setattr("gateway.platforms.api_server_store.adapter_persistence", lambda _a: None)
    return adapter, captured


def test_fast_run_resolves_the_static_tier_into_request_overrides(adapter_and_capture, monkeypatch):
    adapter, captured = adapter_and_capture
    seen = {}

    def fake_resolve(model, *, provider=None, base_url=None, tier=None):
        seen.update(model=model, provider=provider, base_url=base_url, tier=tier)
        return {"speed": "fast"}

    monkeypatch.setattr("hermes_cli.models.resolve_fast_mode_overrides", fake_resolve)
    adapter._create_agent(session_id="s1", model_options={"fast": True})

    assert captured["service_tier"] == "priority"
    assert seen == {"model": "claude-opus-5-5", "provider": "anthropic",
                    "base_url": "https://api.anthropic.com", "tier": "priority"}
    assert captured["request_overrides"]["speed"] == "fast"
    assert captured["request_overrides"]["extra_body"] == {"keep": 1}


def test_normal_run_sends_no_fast_params(adapter_and_capture, monkeypatch):
    adapter, captured = adapter_and_capture
    monkeypatch.setattr("hermes_cli.models.resolve_fast_mode_overrides",
                        lambda *a, **k: pytest.fail("resolved for a normal run"))
    adapter._create_agent(session_id="s1", model_options={"fast": False})
    assert captured["service_tier"] is None
    assert "speed" not in (captured.get("request_overrides") or {})


def test_unsupported_route_keeps_overrides_untouched(adapter_and_capture, monkeypatch):
    adapter, captured = adapter_and_capture
    monkeypatch.setattr("hermes_cli.models.resolve_fast_mode_overrides", lambda *a, **k: None)
    adapter._create_agent(session_id="s1", model_options={"fast": True})
    assert captured["request_overrides"] == {"extra_body": {"keep": 1}}
