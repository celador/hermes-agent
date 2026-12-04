"""The kanban worker boots the dispatching install's tree, never its workspace's.

The dispatcher launches ``sys.executable -m hermes_cli.kanban_worker_client`` with
``cwd=workspace``. A plain ``-m`` puts the cwd first on ``sys.path``, so a card whose workspace
is a worktree of hermes-agent imported the worktree's ``hermes_bootstrap``; that resolved the
install root to the worktree, found no committed PM generation there, and every such worker
died at start with "no dependency environment is committed for this install; run `hermes pm
repair`" (repair and gateway restarts could not help: the install itself was fine).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from hermes_cli import kanban_db_dispatch
from hermes_cli.kanban_db import Task

REPO_ROOT = Path(kanban_db_dispatch.__file__).resolve().parent.parent


def _task() -> Task:
    return Task(
        id="t_safe", title="t", body=None, assignee="default", status="running", priority=0,
        created_by=None, created_at=0, started_at=None, completed_at=None,
        workspace_kind="worktree", workspace_path=None, claim_lock=None, claim_expires=None,
        tenant=None,
    )


def _child_env(pythonpath: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONSAFEPATH", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONPATH"] = str(pythonpath)
    return env


def _worker_flags() -> list[str]:
    argv = kanban_db_dispatch._worker_argv(_task(), "default", None)
    assert argv[0] == sys.executable
    assert argv[-2:] == ["-m", "hermes_cli.kanban_worker_client"]
    return argv[1:-2]


def test_worker_argv_ignores_a_module_of_the_same_name_in_its_workspace(tmp_path):
    """Exact launch form (``-m`` from the workspace cwd): the PYTHONPATH tree wins over the cwd."""
    install = tmp_path / "install"
    workspace = tmp_path / "workspace"
    for where in (install, workspace):
        where.mkdir()
        (where / "_kanban_safe_path_probe.py").write_text(f"print({where.name!r})\n")

    done = subprocess.run(
        [sys.executable, *_worker_flags(), "-m", "_kanban_safe_path_probe"],
        cwd=workspace, env=_child_env(install), capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "install"


def test_worker_in_a_hermes_worktree_resolves_the_install_tree(tmp_path):
    """A workspace laid out like a hermes-agent worktree must not shadow ``hermes_bootstrap`` or
    ``hermes_cli``: the worker gets the install's, so PM resolves the install's environment."""
    workspace = tmp_path / "worktree"
    (workspace / "hermes_cli").mkdir(parents=True)
    (workspace / "hermes_cli" / "__init__.py").write_text("")
    (workspace / "hermes_cli" / "kanban_worker_client.py").write_text("raise SystemExit(97)\n")
    (workspace / "hermes_bootstrap.py").write_text("raise SystemExit(97)\n")

    probe = (
        "import importlib.util, json\n"
        "print(json.dumps({n: importlib.util.find_spec(n).origin for n in "
        "('hermes_bootstrap', 'hermes_cli', 'hermes_cli.kanban_worker_client')}))\n"
    )
    done = subprocess.run(
        [sys.executable, *_worker_flags(), "-c", probe],
        cwd=workspace, env=_child_env(REPO_ROOT), capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    import json

    origins = {name: Path(origin).resolve() for name, origin in json.loads(done.stdout).items()}
    for name, origin in origins.items():
        assert origin.is_relative_to(REPO_ROOT), (name, origin)
        assert not origin.is_relative_to(workspace.resolve()), (name, origin)
