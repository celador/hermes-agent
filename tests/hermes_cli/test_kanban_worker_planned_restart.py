"""A Kanban worker rides out a planned owner restart instead of ending its card's turn.

LOCAL PATCH (kanban workers ride out a planned restart, t_f0a3d305).

A graceful restart (SIGUSR1, ``hermes gateway restart``, the dashboard) and ``hermes update``
open the owner's after-turn wait: the owner keeps running every in-flight turn, the Kanban card's
included, and its drain waits for them up to ``agent.restart_after_turn_timeout``. The wait cuts
the worker's socket and refuses its redial as ``draining`` (``restart_wait`` / ``update_paused``).
The worker used to give up after ``OWNER_WAIT_S`` (180 s) of that; its exit made the owner's
``_watch_submitter`` kill the card's turn, the drain then had nothing left to wait for, and the
card was booked a crash (otto board, 2026-12-04 18:12 and 18:19: every running card).

From the owner's first ``draining`` answer the worker waits as long as the restart may take, then
reads its receipt from the successor. A restart that never ends still fails it, with the owner
restart exit code (the dispatcher requeues that without counting a failure).
"""

import asyncio
from contextlib import asynccontextmanager

import pytest

from hermes_cli import gateway_client, kanban_worker_client

GUE = gateway_client.GatewayUnavailableError


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(kanban_worker_client, "time", clock)

    async def _sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _sleep)
    return clock


@pytest.fixture(autouse=True)
def _worker_env(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result",
                        lambda *_: {"exit_code": 0, "last_output": "card closed"})
    from hermes_cli import gateway_owner_restart
    # A drain cap of 30 min plus the stop envelope, as on the host that lost its cards.
    monkeypatch.setattr(gateway_owner_restart, "restart_wait_budget", lambda: 1900.0)
    monkeypatch.setattr(kanban_worker_client, "_restart_after_turn_s", lambda: 1800.0)
    return tmp_path


def _draining(reason):
    if reason == "runtime_draining":
        return gateway_client.GatewayRPCError("runtime_draining")
    return GUE(f"Gateway draining: {reason}", "draining", reason)


class _RestartingOwner:
    """The first connection admits the claim and its turn is pending; then the restart's wait cuts
    the socket. Every dial before ``back_at`` (clock seconds) meets the draining owner, a few more
    meet the successor starting, and from then on the successor answers the settled receipt."""

    def __init__(self, clock, reason, back_at):
        self.clock, self.reason, self.back_at = clock, reason, back_at
        self.dials = 0
        self.calls = []

    def connect(self):
        owner = self

        @asynccontextmanager
        async def _connect():
            owner.dials += 1
            first = owner.dials == 1
            if not first and owner.clock.now < owner.back_at:
                raise _draining(owner.reason)
            if not first and owner.clock.now < owner.back_at + 20:
                raise GUE("Gateway starting: not_ready", "starting")

            class _Client:
                events = asyncio.Queue()

                async def rpc(self, method, **params):
                    owner.calls.append(method)
                    if method == "kanban.run":
                        return {"session_id": "s1", "receipt": {"status": "pending", "admission_id": "a1"}}
                    if first:
                        raise gateway_client.GatewayClientError(gateway_client.DISCONNECTED)
                    return {"status": "terminal"}

            yield _Client()

        return _connect


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["restart_wait", "update_paused", "runtime_draining"])
async def test_a_worker_waits_out_a_long_drain_and_reads_the_successors_receipt(monkeypatch, clock, tmp_path, reason):
    # The drain runs the card's turn for 20 minutes, far past OWNER_WAIT_S.
    owner = _RestartingOwner(clock, reason, back_at=1200.0)
    monkeypatch.setattr(gateway_client, "connect_gateway", owner.connect())

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 0
    assert clock.now >= 1200.0
    # Submitted once; the successor is only asked for the receipt.
    assert owner.calls.count("kanban.run") == 1 and owner.calls[-1] == "prompt.receipt"


def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "otto")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t1")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "7")
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "host:1")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "kanban.db"))


def test_a_restart_that_never_ends_exits_with_the_owner_restart_code(monkeypatch, clock, tmp_path, capsys):
    """``update_paused`` (the update holds the install; the old owner may be gone): bounded by the
    whole restart budget (1900 s) plus the update install margin, not forever."""
    owner = _RestartingOwner(clock, "update_paused", back_at=float("inf"))
    monkeypatch.setattr(gateway_client, "connect_gateway", owner.connect())
    _env(monkeypatch, tmp_path)

    rc = kanban_worker_client._submit()
    assert rc == getattr(kanban_worker_client, "OWNER_RESTART_EXIT_CODE", "missing") == 79
    assert 1900.0 < clock.now < 1900.0 + kanban_worker_client.UPDATE_INSTALL_MARGIN_S + 60
    assert "never came back" in capsys.readouterr().err


@pytest.mark.parametrize("reason", ["restart_wait", "runtime_draining"])
def test_a_drain_that_outlasts_restart_after_turn_timeout_gets_the_turn_back(monkeypatch, clock, tmp_path, capsys, reason):
    """v0.23.6 restarts when idle and never interrupts live work on a timer. A card can run for
    hours, so the worker gives its turn up after ``restart_after_turn_timeout`` of the owner's own
    drain (the chat cap): the restart proceeds, and exit 79 requeues the card without a failure."""
    monkeypatch.setattr(kanban_worker_client, "_restart_after_turn_s", lambda: 600.0)
    owner = _RestartingOwner(clock, reason, back_at=float("inf"))
    monkeypatch.setattr(gateway_client, "connect_gateway", owner.connect())
    _env(monkeypatch, tmp_path)

    assert kanban_worker_client._submit() == 79
    assert 600.0 <= clock.now < 600.0 + 30
    assert "giving the turn up" in capsys.readouterr().err


class _OwnerThatComesBackThenDies(_RestartingOwner):
    """Restarts (draining until ``back_at``), the successor answers one ``pending`` receipt and
    drops the socket, and from then on nothing answers at all (a plain outage, no drain)."""

    def __init__(self, clock):
        super().__init__(clock, "restart_wait", back_at=600.0)
        self.answered_at = None

    def connect(self):
        owner = self

        @asynccontextmanager
        async def _connect():
            owner.dials += 1
            first = owner.dials == 1
            if owner.answered_at is not None:
                raise gateway_client.GatewayClientError("Gateway connection failed; no local fallback")
            if not first and owner.clock.now < owner.back_at:
                raise _draining(owner.reason)

            class _Client:
                events = asyncio.Queue()

                async def rpc(self, method, **params):
                    owner.calls.append(method)
                    if method == "kanban.run":
                        return {"session_id": "s1", "receipt": {"status": "pending", "admission_id": "a1"}}
                    if first or owner.answered_at is not None:
                        raise gateway_client.GatewayClientError(gateway_client.DISCONNECTED)
                    owner.answered_at = owner.clock.now
                    return {"status": "pending"}

            yield _Client()

        return _connect


@pytest.mark.asyncio
async def test_an_answer_ends_the_restart_episode(monkeypatch, clock, tmp_path):
    """Once the successor answers, a later outage with no drain gets the ordinary OWNER_WAIT_S."""
    owner = _OwnerThatComesBackThenDies(clock)
    monkeypatch.setattr(gateway_client, "connect_gateway", owner.connect())

    with pytest.raises(gateway_client.GatewayClientError, match=r"owner silent for 1[89]\ds"):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    assert owner.answered_at >= 600.0
    assert clock.now - owner.answered_at < kanban_worker_client.OWNER_WAIT_S + 30


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", ["unknown", "terminal_without_result"])
async def test_an_attempt_lost_with_the_old_owner_exits_as_a_restart_casualty(monkeypatch, clock, tmp_path, settled):
    """The drain gave up on the turn (or its interpreter died with the old owner): the successor
    settles it ``unknown`` or ``terminal`` with no ``worker_result``. After a restart that is the
    restart's casualty (exit 79, requeued), not the plain crash (exit 1) it reads as otherwise."""
    owner = _RestartingOwner(clock, "restart_wait", back_at=300.0)
    base = owner.connect()

    @asynccontextmanager
    async def _connect():
        async with base() as client:
            if owner.dials > 1:
                async def rpc(method, **params):
                    owner.calls.append(method)
                    return {"status": "unknown" if settled == "unknown" else "terminal"}
                client.rpc = rpc
            yield client
    monkeypatch.setattr(gateway_client, "connect_gateway", _connect)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {})

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 79


@pytest.mark.asyncio
async def test_without_a_restart_a_missing_result_stays_a_plain_failure(monkeypatch, clock, tmp_path):
    owner = _RestartingOwner(clock, "restart_wait", back_at=0.0)  # never drains: a plain socket loss
    monkeypatch.setattr(gateway_client, "connect_gateway", owner.connect())
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {})

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 1
