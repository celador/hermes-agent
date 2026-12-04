"""LOCAL PATCH (event-loop stall sampler, t_59fae3c1). Serving-loop heartbeat, and what the loop thread was doing while it stalled.

The heartbeat (CF-1) is a 2 s ``call_later`` tick whose drift equals any stall, so a stalled-loop
WebSocket drop is diagnosable from the log. A drift alone cannot tell a blocking call on the loop
(a synchronous SQLite write, a file read, a psutil sweep) from GIL/CPU starvation (the loop thread
runs, slowly, behind 100+ busy threads on a loaded host). Both stalled managed workers' session
writes past their receipt budget (agent/runtime_session_store.py), so the sampler names the
difference: while the tick is overdue, an off-loop thread samples the loop thread's Python stack
once a second, and when the loop recovers it logs where those samples were. One site in every
sample is a blocking call to move off the loop; samples spread over many sites are starvation.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from hermes_cli._startup_fast import project_root_str

HEARTBEAT_INTERVAL_S = 2.0
STALL_THRESHOLD_S = 5.0
SAMPLE_INTERVAL_S = 1.0
_STACK_LIMIT = 30
_TOP_SITES = 3
# The checkout root: a "site" is the innermost frame of Hermes' own code (a stdlib or
# third-party leaf says where it blocked, the Hermes frame says who called it there).
_ROOT = project_root_str()


def _site(frame) -> str:
    """``leaf (path:line in func) <- innermost Hermes caller`` for one sampled stack."""
    leaf = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno} {frame.f_code.co_name}"
    own = frame
    while own is not None and not own.f_code.co_filename.startswith(_ROOT):
        own = own.f_back
    if own is None or own is frame:
        return leaf
    rel = own.f_code.co_filename[len(_ROOT) + 1:]
    return f"{leaf} <- {rel}:{own.f_lineno} {own.f_code.co_name}"


class LoopStallSampler:
    """Samples ``thread_id``'s stack while ``tick()`` is overdue; reports each stall once it ends.

    ``frames`` and ``clock`` are seams for tests; production reads ``sys._current_frames`` and
    ``time.monotonic``. Each wake costs one clock read unless a stall is in progress.
    """

    def __init__(self, thread_id: int, *, log: logging.Logger, threshold_s: Optional[float] = None,
                 frames: Callable[[], dict] = sys._current_frames,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.thread_id, self.log = thread_id, log
        self.threshold_s = STALL_THRESHOLD_S if threshold_s is None else threshold_s
        self.frames, self.clock = frames, clock
        self.last_tick = clock()
        self.sites: collections.Counter = collections.Counter()
        self.first_stack: dict[str, list[str]] = {}
        self.stalled_since: Optional[float] = None
        self.stop = threading.Event()

    def tick(self) -> None:
        self.last_tick = self.clock()

    def sample(self) -> None:
        """One wake: sample if the tick is overdue, report if a sampled stall just ended."""
        now = self.clock()
        if now - self.last_tick <= self.threshold_s:
            if self.sites:
                self._report(self.last_tick - self.stalled_since)
            return
        if self.stalled_since is None:
            self.stalled_since = self.last_tick
        frame = self.frames().get(self.thread_id)
        if frame is None:
            return
        site = _site(frame)
        self.sites[site] += 1
        self.first_stack.setdefault(site, traceback.format_stack(frame, limit=_STACK_LIMIT))

    def _report(self, stalled_s: float) -> None:
        total = sum(self.sites.values())
        top = self.sites.most_common(_TOP_SITES)
        site, count = top[0]
        verdict = ("one blocking call" if count / total >= 0.8 else
                   "spread over many sites (GIL/CPU starvation)")
        lines = [f"  {n}/{total} {s}" for s, n in top]
        self.log.warning("event loop stalled %.1fs: %s; loop thread samples:\n%s\nstack at %s:\n%s",
                         stalled_s, verdict, "\n".join(lines), site, "".join(self.first_stack[site]))
        self.sites.clear()
        self.first_stack.clear()
        self.stalled_since = None

    def run(self) -> None:
        while not self.stop.wait(SAMPLE_INTERVAL_S):
            try:
                self.sample()
            except Exception:  # health: allow BLE001 -- diagnostics must never end the sampler thread
                self.log.debug("loop stall sample failed", exc_info=True)


def arm_loop_heartbeat(log: logging.Logger) -> LoopStallSampler:
    """Arm the heartbeat on the running loop and start its stall sampler (a daemon thread).

    ``call_later`` (not a task) dies with the loop — nothing to cancel; the sampler thread is a
    daemon that only reads frames."""
    loop = asyncio.get_running_loop()
    sampler = LoopStallSampler(threading.get_ident(), log=log)

    def _heartbeat(expected: float) -> None:
        now = loop.time()
        drift = now - expected
        if drift > STALL_THRESHOLD_S:
            log.warning("event loop stalled %.1fs (GIL pressure suspected)", drift)
        sampler.tick()
        loop.call_later(HEARTBEAT_INTERVAL_S, _heartbeat, now + HEARTBEAT_INTERVAL_S)

    loop.call_later(HEARTBEAT_INTERVAL_S, _heartbeat, loop.time() + HEARTBEAT_INTERVAL_S)
    from agent.memory_provider import spawn_context_thread
    spawn_context_thread(sampler.run, name="loop-stall-sampler").start()
    return sampler
