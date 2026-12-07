"""LOCAL PATCH (Irios sender identity, t_b29f5a42): an API request says who is sending.

``X-Hermes-User-Id`` / ``X-Hermes-User-Name`` (else the OpenAI body ``user`` field) name the person
behind the shared API key: a new API session's source (and its state.db row) carries them instead of
``user_id='api'``, the session context renders "**User:** <name>", the turn is labelled for memory
(``turn_author``), and a session opened by someone else gets a one-turn sender note. No sender = the
owner, exactly as before.
"""
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms import api_server_sender as sender_mod
from gateway.platforms.api_server_sender import (
    make_sender, sender_context_note, sender_from_body, sender_from_headers, turn_sender_note)

KEY = 'sender-identity-key-long-enough'


# ── parsing / sanitizing ─────────────────────────────────────────────────────────────────────────

def test_name_only_header_derives_a_stable_id():
    assert sender_from_headers({'X-Hermes-User-Name': 'Kathryn'}) == {'id': 'kathryn', 'name': 'Kathryn'}
    assert sender_from_headers({'X-Hermes-User-Name': 'Kathryn  Nelson'}) == {
        'id': 'kathryn-nelson', 'name': 'Kathryn Nelson'}


def test_explicit_id_wins_and_percent_encoded_utf8_names_decode():
    got = sender_from_headers({'X-Hermes-User-Id': 'device-kathryn', 'X-Hermes-User-Name': 'Jos%C3%A9'})
    assert got == {'id': 'device-kathryn', 'name': 'José'}
    assert make_sender(None, 'José')['id'] == 'jose'


def test_untrusted_values_are_sanitized_and_capped():
    got = make_sender('a\r\nb\x00c', 'Kat\nhryn\x07' + 'x' * 500)
    assert '\n' not in got['id'] and '\x00' not in got['id'] and '\r' not in got['id']
    assert '\n' not in got['name'] and '\x07' not in got['name']
    assert len(got['name']) == 80
    assert len(make_sender('i' * 999, None)['id']) == 128


def test_nobody_named_is_none():
    assert sender_from_headers({}) is None
    assert sender_from_headers({'X-Hermes-User-Name': '  \x00 '}) is None
    assert sender_from_body({'user': ''}) is None
    assert sender_from_body(['not', 'a', 'dict']) is None


def test_body_user_is_an_id_only_sender():
    assert sender_from_body({'user': 'user-123'}) == {'id': 'user-123', 'name': None}


def test_context_note_quotes_the_label():
    note = sender_context_note({'id': 'kathryn', 'name': 'Kathryn'})
    assert '**User:** "Kathryn"' in note
    assert sender_context_note(None) == ''


def test_api_source_context_note_names_a_bound_sender_only():
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.platforms.api_server_sender import api_source_context_note

    def src(platform=Platform.API_SERVER, **kw):
        return SessionSource(platform=platform, chat_id='s1', chat_type='dm', **kw)

    note = api_source_context_note(src(user_id='kathryn', user_name='Kathryn'))
    assert '**User:** "Kathryn"' in note and 'address this person by that name' in note
    assert '**User ID:**' in api_source_context_note(src(user_id='device-7'))
    assert api_source_context_note(src(user_id='api')) == ''  # the owner: unchanged prompt
    assert api_source_context_note(src(platform=Platform.TELEGRAM, user_id='1', user_name='K')) == ''
    assert api_source_context_note(None) == ''


def test_an_api_turn_prompt_carries_the_bound_sender():
    """``TurnRunner._combined_ephemeral_prompt`` returns only the API settings' prompt for an API turn
    (no session context is rendered there), so the sender line must be added to it: the live probe
    answered "John" to Kathryn until it was."""
    from types import SimpleNamespace
    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.session_api_turn import api_execution

    def prompt(user_id, user_name, configured):
        source = SessionSource(platform=Platform.API_SERVER, chat_id='s1', chat_type='dm',
                               user_id=user_id, user_name=user_name)
        runner = SimpleNamespace(_ctx=SimpleNamespace(source=source, context_prompt='', channel_prompt=''))
        token = api_execution.set({'settings': {'ephemeral_system_prompt': configured}})
        try:
            return TurnRunner._combined_ephemeral_prompt(runner)
        finally:
            api_execution.reset(token)

    kathryn = prompt('kathryn', 'Kathryn', 'Be brief.')
    assert kathryn.startswith('Be brief.') and '**User:** "Kathryn"' in kathryn
    assert '**User:**' in prompt('kathryn', 'Kathryn', None)
    assert prompt('api', None, 'Be brief.') == 'Be brief.'  # no sender: byte-identical to before
    assert prompt('api', None, None) == ''


def test_turn_sender_note_only_when_the_session_names_someone_else():
    kathryn = {'id': 'kathryn', 'name': 'Kathryn', 'is_bot': False}
    assert 'Kathryn' in turn_sender_note(kathryn, None)
    assert 'Kathryn' in turn_sender_note(kathryn, 'John')
    assert turn_sender_note(kathryn, 'Kathryn') is None
    assert turn_sender_note({'id': 'bot:x', 'name': 'X', 'is_bot': True}, None) is None
    assert turn_sender_note(None, None) is None


# ── the API doors under the session authority ────────────────────────────────────────────────────

def _app(api, owner, monkeypatch):
    from gateway.platforms import api_server_runs

    async def handle(event):
        from gateway.session_results import execution_result
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    async def no_execution(*args, **kwargs):
        pass
    owner.runner._handle_message = handle
    monkeypatch.setattr(api_server_runs, '_execute_run', no_execution)
    api._api_key = KEY
    # The real request middleware: it reads the sender headers for every route.
    app = web.Application(middlewares=[api._make_profile_prefix_middleware()])
    app.router.add_post('/v1/chat/completions', api._handle_chat_completions)
    app.router.add_post('/v1/runs', api._handle_runs)
    app.router.add_post('/api/sessions/{session_id}/chat', api._handle_session_chat)
    return app


def _headers(**extra):
    return {'Authorization': 'Bearer ' + KEY, **extra}


def _chat(client, sid, headers, body_extra=None):
    return client.post('/v1/chat/completions', headers={**headers, 'X-Hermes-Session-Id': sid},
                       json={'messages': [{'role': 'user', 'content': 'who am I talking to?'}], **(body_extra or {})})


def _runs(client, sid, headers, body_extra=None):
    return client.post('/v1/runs', headers=headers,
                       json={'input': 'who am I talking to?', 'session_id': sid, **(body_extra or {})})


def _session_chat(client, sid, headers, body_extra=None):
    return client.post(f'/api/sessions/{sid}/chat', headers=headers,
                       json={'message': 'who am I talking to?', **(body_extra or {})})


DOORS = [(_chat, 200), (_runs, 202), (_session_chat, 200)]


def _seed(owner, door, sid):
    """The session-chat door continues an existing row (POST /api/sessions made it, with no user)."""
    if door is _session_chat:
        from tests.fixtures.storage_seed import seed_session
        seed_session(owner.persistence, sid, 'api_server')


def _row_user_id(owner, sid):
    from tests.fixtures.storage_read import session_row
    return session_row(owner.persistence, sid)['user_id']


def _turn_authors(owner, sid):
    rows = owner.persistence.admissions.list(session_id=sid, pending_only=False)
    return [row.payload['api_turn_v1'].get('turn_author') for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize('door,expected', DOORS)
async def test_sender_header_names_the_session_and_the_turn(api, owner, monkeypatch, door, expected):
    _seed(owner, door, 's-kathryn')
    async with TestClient(TestServer(_app(api, owner, monkeypatch))) as client:
        response = await door(client, 's-kathryn', _headers(**{'X-Hermes-User-Name': 'Kathryn'}))
        assert response.status == expected, await response.text()
    source = owner.sessions['s-kathryn'].source
    assert (source.user_id, source.user_name) == ('kathryn', 'Kathryn')
    assert _row_user_id(owner, 's-kathryn') == 'kathryn'
    assert _turn_authors(owner, 's-kathryn') == [{'id': 'kathryn', 'name': 'Kathryn', 'is_bot': False}]

    # The session context the agent sees from the first turn names her.
    from gateway.session import SessionContext, build_session_context_prompt
    prompt = build_session_context_prompt(SessionContext(source=source, connected_platforms=[], home_channels={}))
    assert '**User:** "Kathryn"' in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize('door,expected', DOORS)
async def test_no_sender_keeps_the_owner(api, owner, monkeypatch, door, expected):
    _seed(owner, door, 's-owner')
    async with TestClient(TestServer(_app(api, owner, monkeypatch))) as client:
        response = await door(client, 's-owner', _headers())
        assert response.status == expected, await response.text()
    source = owner.sessions['s-owner'].source
    assert (source.user_id, source.user_name) == ('api', None)
    assert _row_user_id(owner, 's-owner') == 'api'
    assert _turn_authors(owner, 's-owner') == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize('door,expected', [(_chat, 200), (_runs, 202)])
async def test_openai_body_user_is_the_fallback(api, owner, monkeypatch, door, expected):
    async with TestClient(TestServer(_app(api, owner, monkeypatch))) as client:
        response = await door(client, 's-body', _headers(), {'user': 'estelle'})
        assert response.status == expected, await response.text()
    assert owner.sessions['s-body'].source.user_id == 'estelle'
    assert _row_user_id(owner, 's-body') == 'estelle'


@pytest.mark.asyncio
async def test_headers_beat_the_body_user(api, owner, monkeypatch):
    async with TestClient(TestServer(_app(api, owner, monkeypatch))) as client:
        response = await _chat(client, 's-both', _headers(**{'X-Hermes-User-Name': 'Kathryn'}), {'user': 'other'})
        assert response.status == 200, await response.text()
    assert owner.sessions['s-both'].source.user_id == 'kathryn'


@pytest.mark.asyncio
async def test_a_bound_session_keeps_its_person_and_labels_the_other_sender(api, owner, monkeypatch):
    async with TestClient(TestServer(_app(api, owner, monkeypatch))) as client:
        assert (await _chat(client, 's-shared', _headers())).status == 200
        response = await _chat(client, 's-shared', _headers(**{'X-Hermes-User-Name': 'Kathryn'}))
        assert response.status == 200, await response.text()
    source = owner.sessions['s-shared'].source
    assert source.user_id == 'api'  # the binding's person never changes under it
    assert _turn_authors(owner, 's-shared') == [None, {'id': 'kathryn', 'name': 'Kathryn', 'is_bot': False}]
    # ...and that turn says who wrote it (run_turn_prepare's sidecar note).
    assert 'Kathryn' in turn_sender_note(_turn_authors(owner, 's-shared')[1], source.user_name)


def test_the_middleware_resets_the_sender_after_the_request():
    assert sender_mod.current_sender() is None


# ── the agent path without a session authority ───────────────────────────────────────────────────

@pytest.fixture
def adapter_and_capture(monkeypatch):
    import run_agent  # noqa: F401
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    captured = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.clear()
            captured.update(kwargs)

    monkeypatch.setattr("run_agent.AIAgent", FakeAgent)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs",
                        lambda: {"provider": "anthropic", "base_url": "https://api.anthropic.com"})
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "claude-opus-5-5")
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {})
    monkeypatch.setattr("gateway.run.GatewayRunner._load_reasoning_config", staticmethod(lambda model="": None))
    monkeypatch.setattr("gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    monkeypatch.setattr("tools.toolsets._get_platform_tools", lambda *_: set())
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    monkeypatch.setattr("gateway.platforms.api_server_store.adapter_persistence", lambda _a: None)
    return adapter, captured


def test_create_agent_carries_the_sender(adapter_and_capture):
    adapter, captured = adapter_and_capture
    adapter._create_agent(session_id="s1", ephemeral_system_prompt="Be brief.",
                          sender={"id": "kathryn", "name": "Kathryn"})
    assert (captured["user_id"], captured["user_name"]) == ("kathryn", "Kathryn")
    assert captured["ephemeral_system_prompt"].startswith("Be brief.")
    assert '**User:** "Kathryn"' in captured["ephemeral_system_prompt"]


def test_create_agent_without_a_sender_is_unchanged(adapter_and_capture):
    adapter, captured = adapter_and_capture
    adapter._create_agent(session_id="s1")
    assert captured["user_id"] is None and captured["user_name"] is None
    assert captured["ephemeral_system_prompt"] is None


# ── capabilities ─────────────────────────────────────────────────────────────────────────────────

def test_capabilities_advertise_the_headers_and_the_configured_names(monkeypatch):
    monkeypatch.setenv("API_SERVER_SENDER_NAMES", " John, Kathryn ,John,\x07, ")
    caps = sender_mod.sender_capabilities()
    assert caps["headers"] == {"id": "X-Hermes-User-Id", "name": "X-Hermes-User-Name"}
    assert caps["names"] == ["John", "Kathryn"]
    monkeypatch.delenv("API_SERVER_SENDER_NAMES")
    assert sender_mod.sender_capabilities()["names"] == []


@pytest.mark.asyncio
async def test_capabilities_route_reports_sender_identity(api, monkeypatch):
    monkeypatch.setenv("API_SERVER_SENDER_NAMES", "John,Kathryn")
    api._api_key = KEY
    app = web.Application()
    app.router.add_get('/v1/capabilities', api._handle_capabilities)
    async with TestClient(TestServer(app)) as client:
        response = await client.get('/v1/capabilities', headers=_headers())
        body = await response.json()
    assert body["features"]["sender_identity"] is True
    assert body["senders"]["names"] == ["John", "Kathryn"]
