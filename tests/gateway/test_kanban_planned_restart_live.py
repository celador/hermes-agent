"""A real owner's graceful restart costs a running Kanban card at most a pause.

LOCAL PATCH (kanban workers ride out a planned restart, t_f0a3d305). Drives
``fixtures/kanban_planned_restart_probe.py``: a disposable ``gateway.run`` owner gets SIGUSR1 while
the real dispatcher's real worker has a card turn in flight.

A graceful restart lets the card finish first (v0.23.6 restarts when idle). A forced restart
(``hermes update`` past its wait, a launchd/SIGTERM stop) interrupts the turn: before the fix the
dispatcher booked that as a crash (blocking the card at ``failure_limit`` 1, and every card of the
restart at once through the systemic-crash rule); now it is requeued without a failure.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env


def _probe(tmp_path, mode):
    repo = Path(__file__).resolve().parents[2]
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(tmp_path / 'user'), HERMES_HOME=str(tmp_path / 'state'),
               PYTHONPATH=f"{repo}:{repo / 'tests/gateway/fixtures'}", KANBAN_RESTART_MODE=mode)
    result = subprocess.run([sys.executable, str(repo / 'tests/gateway/fixtures/kanban_planned_restart_probe.py')],
                            cwd=repo, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=420, check=False)
    receipt = tmp_path / 'state/receipt.json'
    assert receipt.exists(), result.stdout + result.stderr
    obs = json.loads(receipt.read_text())
    print(json.dumps(obs, indent=2))
    return obs


@pytest.mark.platforms("posix")
def test_a_card_turn_finishes_before_a_graceful_restart(tmp_path):
    obs = _probe(tmp_path, 'idle')
    alive = [e for e in obs['timeline'] if e['what'].startswith('worker after OWNER_WAIT_S')]
    assert alive and alive[0]['alive'] and alive[0]['owner_alive'], obs['timeline']
    assert obs['status'] == 'done', obs
    assert obs['consecutive_failures'] == 0 and obs['worker_rc'] == 0, obs
    assert 'crashed' not in [r['outcome'] for r in obs['runs']], obs['runs']


@pytest.mark.platforms("posix")
def test_a_turn_a_forced_restart_interrupts_is_requeued_without_a_failure(tmp_path):
    obs = _probe(tmp_path, 'forced')
    assert obs['status'] == 'ready', obs
    assert obs['consecutive_failures'] == 0, obs
    assert obs['runs'][-1]['outcome'] == 'owner_restart', obs['runs']
    assert 'gave_up' not in obs['events'], obs['events']
