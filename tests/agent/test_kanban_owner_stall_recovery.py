"""A turn that died on a session save its owner never answered is named as such, and retried.

Regression for the 2026-11-28 crash waves: the owner gateway's event loop stalled 20-75 s, a
worker's ``worker.persist`` receipt timed out (``worker_receipt_timeout``), the finalizer booked
``session_persistence_failed`` and the in-place recovery logged it as a "provider failure ...
the API call failed after all retries". The model call had not failed; the card then crashed and
counted toward ``gave_up``. These tests pin the classification at every layer that reads it:
the persistence classifier, the recovery authority/labels, and the Kanban exit mapping.
"""
from __future__ import annotations

import pytest

from agent.kanban_turn_recovery import (
    build_recovery_nudge,
    recover_failed_kanban_turns,
    should_recover_turn,
    turn_failure_kind,
)
from agent.runtime_session_store import WorkerPersistenceError
from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
from hermes_cli.turn_exit import owner_stall_flags, turn_exit_code
from storage_errors import PERSISTENCE_ERROR_CAUSES, classify_persistence_error

OWNER_STALL = "session_persistence_failed:owner_stall"


def _persist_failed(cause: str, *, error: str = "session storage could not be written") -> dict:
    """The finalizer's shape for a persistence-failed turn (agent/turn_finalizer.py): never
    stamped retryable, ``failure_reason`` carries the classified cause."""
    return {"failed": True, "completed": False, "final_response": "", "error": error,
            "failure_reason": f"session_persistence_failed:{cause}", "messages": []}


@pytest.fixture
def worker(monkeypatch):
    for var in ("HERMES_KANBAN_GOAL_MODE", "HERMES_KANBAN_TURN_RECOVERY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_probe")


@pytest.mark.parametrize("error", [
    TimeoutError("worker_receipt_timeout"),
    WorkerPersistenceError("worker_receipt_timeout"),
    WorkerPersistenceError("owner_unavailable"),
])
def test_an_unanswered_worker_write_classifies_as_owner_stall(error):
    assert classify_persistence_error(error) == "owner_stall"
    assert "owner_stall" in PERSISTENCE_ERROR_CAUSES
    assert owner_stall_flags(error) == {"owner_stalled": True}


def test_owner_stall_flags_walk_the_cause_chain_and_ignore_owner_verdicts():
    wrapped = RuntimeError("flush failed")
    wrapped.__cause__ = TimeoutError("worker_receipt_timeout")
    assert owner_stall_flags(wrapped) == {"owner_stalled": True}
    # The owner answered: a refusal is a verdict about this write, not a host stall.
    assert owner_stall_flags(WorkerPersistenceError("stale_epoch")) == {}
    assert owner_stall_flags(RuntimeError("disk I/O error")) == {}


@pytest.mark.parametrize("result, kind", [
    (_persist_failed("owner_stall"), "owner_stall"),
    # A mid-call write leaves the receipt-timeout text in the error before any cause is stamped.
    ({**_persist_failed("unknown"), "error": "worker_receipt_timeout"}, "owner_stall"),
    (_persist_failed("locked"), "session_save"),
    ({"failed": True, "failure_reason": "timeout", "error": "peer closed"}, "provider"),
    (None, "provider"),
])
def test_turn_failure_kind(result, kind):
    assert turn_failure_kind(result) == kind


def test_an_owner_stalled_turn_is_not_retried_in_place(worker):
    # v0.23.6 port: the store keeps a receipt timeout sticky, so an in-place retry would only
    # re-raise it; the worker exits 75 instead (see the last test).
    assert should_recover_turn(_persist_failed("owner_stall"), attempt=0) is False
    assert should_recover_turn(_persist_failed("disk"), attempt=0) is False


def test_the_recovery_names_a_stalled_save_not_a_provider_failure(worker):
    stalled = build_recovery_nudge(_persist_failed("owner_stall", error="worker_receipt_timeout"),
                                   attempt=1, max_attempts=3)
    assert "did not answer in time" in stalled and "API call failed" not in stalled
    nudge = build_recovery_nudge({"failed": True, "error": "peer closed"}, attempt=1, max_attempts=3)
    assert "API call failed" in nudge  # provider failures keep their wording


def test_a_kanban_worker_that_ends_on_an_owner_stall_exits_neutral_75():
    """75 is the requeue exit (``KANBAN_RATE_LIMIT_EXIT_CODE``): the dispatcher releases the card
    without spending its failure budget, as for a quota wall."""
    assert turn_exit_code(_persist_failed("owner_stall"), kanban_worker=True) == KANBAN_RATE_LIMIT_EXIT_CODE
    assert turn_exit_code(None, kanban_worker=True, owner_stalled=True) == KANBAN_RATE_LIMIT_EXIT_CODE
    # Real storage faults still count; outside Kanban nothing changes.
    assert turn_exit_code(_persist_failed("disk"), kanban_worker=True) == 1
    assert turn_exit_code(_persist_failed("owner_stall"), kanban_worker=False) == 1
