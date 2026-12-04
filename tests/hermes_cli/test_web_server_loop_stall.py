"""The serving loop's stall sampler names what the loop thread was doing while it stalled.

Context: the owner gateway's loop stalled 20-75 s on 2026-11-28 and managed workers' session
writes timed out. The heartbeat could only say "GIL pressure suspected"; the sampler tells a
blocking call on the loop (one site in every sample) from GIL/CPU starvation (samples spread).
"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading

import pytest

from hermes_cli import web_server_loop_stall as stall
from tests.waiting import async_wait_until


def _frame_in_a_blocking_call():
    return sys._getframe()


def _frame_elsewhere(n):
    """A frame on a different line per ``n``: four distinct sites."""
    if n == 0:
        return sys._getframe()
    if n == 1:
        return sys._getframe()
    if n == 2:
        return sys._getframe()
    return sys._getframe()


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _sampler(frames, caplog):
    clock = _Clock()
    log = logging.getLogger("test.loop_stall")
    caplog.set_level(logging.WARNING, logger="test.loop_stall")
    sampler = stall.LoopStallSampler(1, log=log, threshold_s=5.0, frames=frames, clock=clock)
    return sampler, clock


def _run(sampler, clock, *, until, tick_at=None):
    while clock.now < until:
        clock.now += 1.0
        if tick_at is not None and clock.now == tick_at:
            sampler.tick()
        sampler.sample()


def test_a_blocking_call_on_the_loop_is_named_with_its_stack(caplog):
    frame = _frame_in_a_blocking_call()
    sampler, clock = _sampler(lambda: {1: frame}, caplog)
    _run(sampler, clock, until=140.0, tick_at=131.0)  # the loop was stuck from 100 to 131
    [record] = caplog.records
    message = record.getMessage()
    assert message.startswith("event loop stalled 31.0s: one blocking call")
    assert "25/25" in message and "_frame_in_a_blocking_call" in message
    assert "stack at" in message and "test_a_blocking_call_on_the_loop_is_named_with_its_stack" in message


def test_samples_spread_over_many_sites_read_as_starvation(caplog):
    frames = [_frame_elsewhere(n) for n in range(4)]
    seen = iter(range(10_000))
    sampler, clock = _sampler(lambda: {1: frames[next(seen) % 4]}, caplog)
    _run(sampler, clock, until=130.0, tick_at=121.0)
    [record] = caplog.records
    assert "spread over many sites (GIL/CPU starvation)" in record.getMessage()


def test_a_loop_that_keeps_ticking_logs_nothing_and_each_stall_is_reported_once(caplog):
    frame = _frame_in_a_blocking_call()
    sampler, clock = _sampler(lambda: {1: frame}, caplog)
    for _ in range(20):  # ticks every 2 s: never overdue
        clock.now += 2.0
        sampler.tick()
        sampler.sample()
    assert caplog.records == []
    _run(sampler, clock, until=clock.now + 20.0, tick_at=clock.now + 10.0)
    _run(sampler, clock, until=clock.now + 20.0, tick_at=clock.now + 12.0)
    assert len(caplog.records) == 2


def _block_the_loop_with_a_sync_call(seconds):
    threading.Event().wait(seconds)  # health: allow HX013 -- the blocking call on the loop IS the behaviour under test


@pytest.mark.asyncio
async def test_the_armed_heartbeat_catches_a_real_blocking_call_on_the_running_loop(monkeypatch, caplog):
    monkeypatch.setattr(stall, "HEARTBEAT_INTERVAL_S", 0.1)
    monkeypatch.setattr(stall, "STALL_THRESHOLD_S", 0.4)
    monkeypatch.setattr(stall, "SAMPLE_INTERVAL_S", 0.05)
    log = logging.getLogger("test.loop_stall.e2e")
    caplog.set_level(logging.WARNING, logger="test.loop_stall.e2e")
    sampler = stall.arm_loop_heartbeat(log)
    try:
        _block_the_loop_with_a_sync_call(2.5)

        def reported():
            return [r.getMessage() for r in caplog.records if "loop thread samples" in r.getMessage()]
        await async_wait_until(reported, timeout=10)
        message = reported()[0]
        assert "one blocking call" in message
        assert "_block_the_loop_with_a_sync_call" in message
        # The heartbeat's own drift line still fires for the same stall.
        assert any("GIL pressure suspected" in r.getMessage() for r in caplog.records)
    finally:
        sampler.stop.set()
    assert asyncio.get_running_loop().is_running()
