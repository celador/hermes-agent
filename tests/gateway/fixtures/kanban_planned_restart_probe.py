"""A real owner restarts gracefully (SIGUSR1) while it runs a Kanban card: what happens to the card.

LOCAL PATCH (kanban workers ride out a planned restart, t_f0a3d305). Disposable HERMES_HOME, a
real ``gateway.run`` owner, the real dispatcher spawning the real worker client, a loopback model
whose first call is held so the card's turn is in flight when the restart begins.

``KANBAN_RESTART_MODE``:
  ``idle``   SIGUSR1 (a graceful restart, as the dashboard and ``hermes gateway restart`` send):
             v0.23.6 restarts when idle, so the card's turn keeps running. The model is released
             after the worker has waited longer than its ``OWNER_WAIT_S``; the turn finishes, the
             card is done, and only then does the owner restart.
  ``forced`` SIGUSR1, then SIGTERM 30 s later (what ``hermes update`` does when its wait runs out,
             and what a launchd stop does): ``stop()`` interrupts the turn. Before the fix the card
             was booked a crash (and blocked at ``failure_limit`` 1); now it is requeued as
             ``owner_restart`` with no failure counted.

The worker's ``OWNER_WAIT_S`` is cut to 15 s so the old 180 s give-up shows inside a test.
Writes ``receipt.json`` (the observations) to HERMES_HOME and prints it.
"""
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from kanban_owner_probe import Model as BaseModel
from local_recovery_probe import daemon
from tests.gateway.test_normal_runtime_boot import control

OWNER_WAIT_S = 15.0


class _LongEvent(threading.Event):
    """The base model holds its first call at most 65 s; a restart's drain can take longer."""

    def wait(self, timeout=None):
        return super().wait(300)


class Model(BaseModel):
    def do_POST(self):
        try:
            super().do_POST()
        except (BrokenPipeError, ConnectionResetError, AssertionError):
            pass


def main():
    root = Path(__file__).resolve().parents[3]
    home = Path(os.environ['HERMES_HOME'])
    home.mkdir(parents=True)
    Path(os.environ['HOME']).mkdir(parents=True)
    mode = os.environ['KANBAN_RESTART_MODE']
    os.environ['HERMES_KANBAN_HOME'] = str(home / 'shared')
    board_path = home / 'shared/kanban/boards/owned/kanban.db'
    os.environ['HERMES_KANBAN_DB'] = str(board_path)
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests, peer.mode = [], 'complete'
    peer.blocked, peer.release = threading.Event(), _LongEvent()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    workspace = home / 'workspace'
    workspace.mkdir()
    cfg = {'gateway': {'multiplex_profiles': False},
           'model': {'provider': 'custom', 'default': 'frozen-model', 'base_url': url},
           'auxiliary': {'title_generation': {'enabled': False}}, 'updates': {'check': False},
           'platform_toolsets': {'cli': []}, 'kanban': {'dispatch_in_gateway': False},
           'agent': {'restart_after_turn_timeout': 600, 'restart_drain_timeout': 5}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    env = dict(os.environ, OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)
    for key in list(env):
        if key.startswith('HERMES_KANBAN_'):
            env.pop(key)
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch
    from hermes_cli.kanban_db_connect import connect
    os.environ['HERMES_KANBAN_CRASH_GRACE_SECONDS'] = '0'
    clients = []
    t0 = time.monotonic()
    obs = {'mode': mode, 'timeline': []}

    def note(what, **extra):
        obs['timeline'].append(dict(t=round(time.monotonic() - t0, 1), what=what, **extra))

    original_popen = subprocess.Popen

    def spawn(*args, **kwargs):
        argv = list(args[0])
        if 'hermes_cli.kanban_worker_client' in argv:
            i = argv.index('-m')
            argv[i:i + 2] = ['-c', 'import hermes_cli.kanban_worker_client as m; '
                             f'm.OWNER_WAIT_S = {OWNER_WAIT_S}; raise SystemExit(m.main())']
            child = original_popen(argv, *args[1:], **kwargs)
            clients.append(child)
            return child
        return original_popen(*args, **kwargs)

    def wait_for(predicate, seconds, what):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if predicate():
                return True
            time.sleep(.1)
        note('timeout: ' + what)
        return False

    def owner_state():
        try:
            return control(home, 'identify')
        except (OSError, ValueError):
            return {}

    successors = []
    pinned = kb.pin_first_board_resolution()
    pinned.__enter__()
    try:
        kb.create_board('owned')
        with closing(connect(board='owned')) as conn:
            tid = kb.create_task(conn, title='RESTART_TASK', assignee='default', workspace_kind='dir',
                                 workspace_path=str(workspace), goal_mode=True, goal_max_turns=2)
            with daemon(root, home, env, barrier=False) as (proc, desc):
                old_pid = proc.pid
                subprocess.Popen = spawn
                try:
                    launched = dispatch.dispatch_once(conn, board='owned', max_spawn=1)
                finally:
                    subprocess.Popen = original_popen
                assert [s[0] for s in launched.spawned] == [tid], launched
                assert wait_for(peer.blocked.is_set, 60, 'turn reached the model'), obs
                note('card turn in flight (model call held)', run_id=kb.get_task(conn, tid).current_run_id)
                proc.send_signal(signal.SIGUSR1)
                note('SIGUSR1 sent to the owner (graceful restart)', owner_pid=old_pid)
                time.sleep(2)
                if mode == 'idle':
                    gone = wait_for(lambda: clients[0].poll() is not None, OWNER_WAIT_S + 15, 'worker exit')
                    note('worker after OWNER_WAIT_S+15 s of the restart', alive=not gone,
                         rc=clients[0].poll(), owner_alive=proc.poll() is None)
                    peer.release.set()
                    note('model released')
                if mode == 'forced':
                    time.sleep(OWNER_WAIT_S + 15)
                    note('worker before the forced stop', alive=clients[0].poll() is None, rc=clients[0].poll())
                    proc.send_signal(signal.SIGTERM)
                    note('SIGTERM sent to the owner (forced restart)')
                wait_for(lambda: proc.poll() is not None, 120, 'old owner exit')
                note('old owner exited', rc=proc.poll())
            obs['owner_log'] = [line[24:300] for line in (home / 'restart.log').read_text(errors='replace').splitlines()
                                if any(k in line for k in ('Restart requested', 'Restart deferred', 'Managed worker lost',
                                                           'paused: runtime_draining', 'Stopping gateway', 'interrupt',
                                                           'drain done', 'Gateway drain'))][:40]
            peer.release.set()
            # The worker's own redial starts an idle-exit successor; it reads its receipt there.
            wait_for(lambda: clients[0].poll() is not None, 150, 'worker exit after the restart')
            note('worker exited', rc=clients[0].poll())
            succ = owner_state()
            if succ.get('pid') and succ.get('pid') != old_pid:
                successors.append(succ['pid'])
                note('successor owner', pid=succ.get('pid'), state=succ.get('state'))
            try:
                obs['worker_log'] = (kb.read_worker_log(tid, tail_bytes=3000, board='owned') or '').splitlines()[-25:]
            except Exception as exc:  # noqa: BLE001 -- evidence only
                obs['worker_log'] = [repr(exc)]
            dispatch._recent_worker_exits.clear()
            swept = dispatch.dispatch_once(conn, board='owned', max_spawn=0, failure_limit=1)
            task = kb.get_task(conn, tid)
            runs = conn.execute('SELECT id, outcome, error FROM task_runs WHERE task_id=? ORDER BY id',
                                (tid,)).fetchall()
            events = [r[0] for r in conn.execute('SELECT kind FROM task_events WHERE task_id=? ORDER BY id', (tid,))]
            obs.update(status=task.status, consecutive_failures=task.consecutive_failures,
                       runs=[dict(id=r[0], outcome=r[1], error=(r[2] or '')[:300]) for r in runs],
                       events=events, crashed=list(swept.crashed),
                       owner_restarted=list(getattr(swept, 'owner_restarted', [])), auto_blocked=list(swept.auto_blocked),
                       worker_rc=clients[0].poll(), model_calls=len(peer.requests))
    finally:
        pinned.__exit__(None, None, None)
        peer.release.set()
        for child in clients:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
        for pid in successors:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        peer.shutdown(); peer.server_close()
        (home / 'receipt.json').write_text(json.dumps(obs, indent=2))
        print(json.dumps(obs))


if __name__ == '__main__':
    main()
