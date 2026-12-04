"""A fallback switch reports the route that answers, never a chain entry it skipped.

Seen live: the session already ran on Antigravity/claude-opus-5-5 when that quota ran out; the first
``fallback_providers`` entry was that same backend, so the walk skipped it ("Fallback skip: chain entry
... resolves to the same backend") and gemini-4-neon answered, while the app said the turn continued on
Claude Opus 5.5. The switch notice and the ``provider.status`` run event must both name the route bound
after the skips.

A real ``AIAgent`` and the real ``/v1/runs`` status sink.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.error_classifier import FailoverReason
from agent.fallback_notice import FALLBACK_STATUS_KIND
from gateway.platforms.api_server_runs import _make_provider_status_cb
from run_agent import AIAgent

_PRIMARY_URL = "http://127.0.0.1:9101/v1"
_SECOND_URL = "http://127.0.0.1:9102/v1"


def _agent(fallback):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(
            api_key="***", provider="custom", base_url=_PRIMARY_URL, model="claude-opus-5-5",
            quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=fallback,
        )
    agent.client = MagicMock()
    return agent


def _client(base_url):
    client = MagicMock()
    client.api_key, client.base_url = "***", base_url
    return client


_CHAIN = [
    {"provider": "custom", "model": "claude-opus-5-5", "base_url": _PRIMARY_URL},  # the backend that just failed
    {"provider": "custom", "model": "gemini-4-neon", "base_url": _SECOND_URL},
]


def test_switch_notice_and_run_event_name_the_route_bound_after_a_same_backend_skip():
    async def scenario():
        loop = asyncio.get_running_loop()
        events: list = []
        owner = SimpleNamespace(_run_streams={"run_1": object()})
        agent = _agent(_CHAIN)
        shown: list = []
        stream_cb = _make_provider_status_cb(owner, SimpleNamespace(run_id="run_1", put_event=events.append), loop)

        def status_callback(kind, message=None):
            shown.append((kind, message))
            stream_cb(kind, message)
        agent.status_callback = status_callback
        with patch("agent.auxiliary_client.resolve_provider_client",
                   return_value=(_client(_SECOND_URL), "gemini-4-neon")):
            assert agent._try_activate_fallback(reason=FailoverReason.rate_limit) is True
        stream_cb("lifecycle", "⏳ Retrying in 2s")  # plain status lines stay off the run stream
        await asyncio.sleep(0)
        return agent, shown, events

    agent, shown, events = asyncio.run(scenario())

    assert (agent.provider, agent.model) == ("custom", "gemini-4-neon")
    [line] = [m for k, m in shown if k == FALLBACK_STATUS_KIND]
    assert "using gemini-4-neon via custom" in line
    assert [{k: e[k] for k in ("event", "kind", "provider", "model", "to_provider", "to_model", "reason")}
            for e in events] == [{
                "event": "provider.status", "kind": "fallback", "provider": "custom", "model": "claude-opus-5-5",
                "to_provider": "custom", "to_model": "gemini-4-neon", "reason": "rate_limit"}]
