"""A gateway with a restart pending stops spawning Kanban cards; a stopping one stops ticking.

LOCAL PATCH (kanban workers ride out a planned restart, t_f0a3d305).

v0.23.6 restarts "when idle": a graceful restart (SIGUSR1, the dashboard, ``hermes update``) keeps
serving and restarts at the first moment no work is in flight, so a card already running finishes
first. The embedded dispatcher kept spawning new cards during that wait, so a busy board could keep
the gateway from ever being idle. With a restart pending it now keeps its bookkeeping (crash sweep,
reclaim, promotion) but spawns and decomposes nothing. Once ``stop()`` begins (``_draining``) it
does not tick at all: stop() interrupts the cards it runs, and the successor books those deaths.
"""

from __future__ import annotations

import asyncio

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli.config import load_config


def _drive(tmp_path, monkeypatch, phases):
    """Run the real watcher loop for len(phases) ticks; phases[i] = (restart_requested, draining)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("kanban:\n  max_in_progress: 3\n  max_spawn: 4\n", encoding="utf-8")
    kanban_cfg = load_config().get("kanban", {})
    ticks: list[tuple] = []
    decomposed: list[int] = []
    loops = {"n": 0}

    class _RecordingDispatcher(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, auto_decompose_per_tick):
            decomposed.append(loops["n"])
            return 0

        def ready_nonempty(self):
            return False

        def tick_once(self):
            ticks.append((loops["n"], self.settings.max_spawn))
            return []

    monkeypatch.setattr(kw, "_KanbanDispatcher", _RecordingDispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (True, 3))
    monkeypatch.setattr(kw, "_log_spawn_results", lambda _results: True)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._restart_requested, runner._draining = phases[0]
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _between_ticks(interval):
        loops["n"] += 1
        if loops["n"] >= len(phases):
            runner._running = False
            return
        runner._restart_requested, runner._draining = phases[loops["n"]]

    runner._sleep_between_ticks = _between_ticks
    asyncio.run(runner._kanban_dispatcher_watcher())
    return ticks, decomposed


def test_a_pending_restart_stops_spawning_but_keeps_bookkeeping(tmp_path, monkeypatch):
    # tick 0 serving; ticks 1-2 restart pending (restart when idle); tick 3 stop() has begun.
    ticks, decomposed = _drive(tmp_path, monkeypatch, [(False, False), (True, False), (True, False), (True, True)])
    assert ticks == [(0, 4), (1, 0), (2, 0)]
    assert decomposed == [0]


def test_spawning_resumes_when_a_restart_request_is_dropped(tmp_path, monkeypatch):
    # A restart that failed before stop() clears _restart_requested: the configured cap is back.
    ticks, _ = _drive(tmp_path, monkeypatch, [(True, False), (False, False)])
    assert ticks == [(0, 0), (1, 4)]
