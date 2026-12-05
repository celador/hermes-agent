"""A card whose worker died because the gateway restarted is requeued, never failed or blocked.

LOCAL PATCH (kanban: a gateway restart requeues the card, t_f0a3d305).

Two shapes reach the dispatcher after a planned restart or ``hermes update``:

* exit 79 (``KANBAN_OWNER_RESTART_EXIT_CODE``): the worker waited for its restarting owner for the
  whole restart budget and no successor answered;
* exit 130 recorded by the card's interpreter while the owner that admitted the attempt is gone:
  the owner's stop interrupted the turn (a drain past ``restart_after_turn_timeout``, a SIGTERM
  stop, the shutdown watchdog). An operator's interrupt under a live owner stays a crash.

Both go back to ready (or review) with a resume note, no ``consecutive_failures`` tick, no
``gave_up``, no rate-limit cooldown, and are never pooled into the "systemic crash" breaker that
blocked every card of the 17:07 restart at once. Three restarts in a row do block, with a reason
that names them.
"""

from __future__ import annotations

import json
import os

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_respawn_guard as guard
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
from tests.hermes_cli.test_kanban_managed_worker_loss import NOW, board  # noqa: F401  (fixture)

OWNER_RESTART = getattr(kb, "KANBAN_OWNER_RESTART_EXIT_CODE", 79)


def _interrupted_by_owner_stop(board, tid, *, owner_pid=None):
    """A running card whose interpreter recorded exit 130 (the turn was interrupted)."""
    run_id = board.running(tid, claim_expires_in=900, heartbeat_age=30, owner_pid=owner_pid)
    row = board.state(tid)
    board.event(tid, run_id, "worker_result",
                {"pid": row["worker_pid"], "claim_lock": row["claim_lock"], "exit_code": 130,
                 "last_output": "Operation interrupted: waiting for model response (4.5s elapsed)."}, NOW)
    board.conn.commit()
    return run_id


def _gave_up_waiting(board, tid):
    """A running card whose spawned worker exited 79: its owner never came back from a restart."""
    run_id = board.running(tid, claim_expires_in=900, heartbeat_age=30)
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("Kanban owner restart: Kanban owner silent for 2800s: it began a restart 2800s ago "
                   f"and never came back\n{KANBAN_WORKER_EXIT_TRAILER}{OWNER_RESTART}\n", encoding="utf-8")
    return run_id


def _kinds(board, tid):
    return [r[0] for r in board.conn.execute("SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,))]


def test_the_exit_code_is_shared_with_the_worker():
    from hermes_cli import kanban_worker_client
    assert kb.KANBAN_OWNER_RESTART_EXIT_CODE == kanban_worker_client.OWNER_RESTART_EXIT_CODE == 79
    assert OWNER_RESTART not in (kb.KANBAN_RATE_LIMIT_EXIT_CODE, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE, 0, 1, 130)


@pytest.mark.parametrize("shape", ["interrupted", "gave_up_waiting"])
def test_a_restart_casualty_is_requeued_without_a_failure(board, shape):  # noqa: F811
    seed = _interrupted_by_owner_stop if shape == "interrupted" else _gave_up_waiting
    run_id = seed(board, "t_rs")
    # failure_limit=1, as on the host that blocked every card of a restart on its first loss.
    result = board.tick(failure_limit=1)
    row, run = board.state("t_rs"), board.run(run_id)
    assert row["status"] == "ready"
    assert row["consecutive_failures"] == 0
    assert run["outcome"] == "owner_restart"
    assert "gateway restart" in run["error"] and "resume" in run["error"]
    assert "gave_up" not in _kinds(board, "t_rs") and "owner_restart" in _kinds(board, "t_rs")
    assert "t_rs" not in result.crashed and "t_rs" in result.owner_restarted
    # The successor's next tick may respawn it at once: no rate-limit cooldown, no auth guard.
    assert guard.check_respawn_guard(board.conn, "t_rs") is None


def test_every_card_of_one_restart_is_requeued_not_pooled_as_a_systemic_crash(board):  # noqa: F811
    for n in range(5):
        _interrupted_by_owner_stop(board, f"t_all{n}")
    board.tick(failure_limit=1)
    states = {board.state(f"t_all{n}")["status"] for n in range(5)}
    assert states == {"ready"}
    assert all(board.state(f"t_all{n}")["consecutive_failures"] == 0 for n in range(5))


def test_an_interrupt_under_a_live_owner_is_still_a_crash(board):  # noqa: F811
    # The owner that admitted the attempt is this live process: nobody restarted it.
    run_id = _interrupted_by_owner_stop(board, "t_live", owner_pid=os.getpid())
    board.tick(failure_limit=5)
    assert board.run(run_id)["outcome"] == "crashed"
    assert board.state("t_live")["consecutive_failures"] == 1


def test_a_third_restart_in_a_row_blocks_with_a_reason(board):  # noqa: F811
    for _ in range(2):
        _interrupted_by_owner_stop(board, "t_3x")
        board.tick(failure_limit=1)
        assert board.state("t_3x")["status"] == "ready"
        # The next attempt is claimed again (the fixture inserts a fresh run on the same card).
        board.conn.execute("DELETE FROM tasks WHERE id='t_3x'")
        board.conn.commit()
    _interrupted_by_owner_stop(board, "t_3x")
    board.tick(failure_limit=1)
    row = board.state("t_3x")
    assert row["status"] == "blocked"
    assert "3 attempts in a row" in row["last_failure_error"]
    gave_up = board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id='t_3x' AND kind='gave_up' ORDER BY id DESC LIMIT 1").fetchone()
    assert gave_up and "gateway restart" in json.loads(gave_up[0])["error"]


def test_a_restart_casualty_is_neutral_for_the_protocol_violation_streak(board):  # noqa: F811
    _interrupted_by_owner_stop(board, "t_pv")
    board.tick(failure_limit=1)
    board.conn.execute(
        "INSERT INTO task_runs (task_id, profile, status, outcome, error, metadata, started_at, ended_at) "
        "VALUES ('t_pv', 'fan', 'crashed', 'crashed', 'protocol violation', ?, 1, 2)",
        (json.dumps({"protocol_violation": True}),))
    board.conn.commit()
    # Newest first: violation (counted) -> owner_restart (skipped) -> nothing else.
    assert kbd._protocol_violation_streak(board.conn, "t_pv") == 1
