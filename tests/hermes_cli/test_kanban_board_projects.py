"""Boards 1-1 with projects (LOCAL PATCH t_78163717, hermes_cli/kanban_board_projects.py).

With ``kanban.boards_require_project`` on (here: HERMES_KANBAN_BOARDS_REQUIRE_PROJECT=1):
``hermes project create`` makes and binds its board, a new board needs a project
(CLI ``boards create --project``, ``kanban_db.create_board``, dashboard POST /boards),
system boards are exempt, and a board can't be bound to two live projects. Off = upstream.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_board_projects as bp
from hermes_cli import kanban_boards
from hermes_cli import kanban_db as kb
from hermes_cli import projects_cmd
from hermes_cli import projects_db as pdb


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "hermes_home"
    h.mkdir()
    for var in ("HERMES_HOME", "HERMES_KANBAN_HOME"):
        monkeypatch.setenv(var, str(h))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(bp.ENV, "1")
    monkeypatch.setenv(bp.ENV_SYSTEM, "mac-runner")
    kb._INITIALIZED_PATHS.clear()
    assert str(kb.boards_root()).startswith(str(tmp_path))
    return h


def _project(argv):
    parser = argparse.ArgumentParser()
    p = projects_cmd.build_parser(parser.add_subparsers(dest="command"))
    p.set_defaults(func=projects_cmd.projects_command)
    return projects_cmd.projects_command(parser.parse_args(["project", *argv]))


def _boards_create(slug, project=None, **kw):
    args = argparse.Namespace(slug=slug, name=None, description=None, icon=None, color=None,
                              default_workdir=None, switch=False, project=project, **kw)
    return kanban_boards._cmd_boards_create(args)


def _get(ref):
    with pdb.connect_closing() as conn:
        return pdb.get_project(conn, ref)


def test_project_create_makes_and_binds_its_board(home, tmp_path):
    repo = tmp_path / "widget"
    repo.mkdir()
    assert _project(["create", "Widget Shop", str(repo)]) == 0
    proj = _get("widget-shop")
    assert proj.board_slug == "widget-shop"
    assert kb.board_exists("widget-shop")
    meta = kb.read_board_metadata("widget-shop")
    assert meta["name"] == "Widget Shop"
    assert meta["default_workdir"] == str(repo)
    assert meta.get("project_id") is None  # bound, not task-scoped


def test_project_create_with_board_creates_or_binds_it(home, capsys):
    assert _project(["create", "Alpha", "--board", "alpha-board"]) == 0
    assert _get("alpha").board_slug == "alpha-board" and kb.board_exists("alpha-board")
    # An existing, unbound board is bound as it is.
    kb.write_board_metadata("loose", name="Loose")
    kb.init_db(board="loose")
    assert _project(["create", "Beta", "--board", "loose"]) == 0
    assert _get("beta").board_slug == "loose"
    assert kb.read_board_metadata("loose")["name"] == "Loose"


def test_project_create_refuses_a_board_bound_elsewhere(home, capsys):
    assert _project(["create", "Alpha"]) == 0
    capsys.readouterr()
    assert _project(["create", "Gamma", "--board", "alpha"]) == 2
    assert "already bound to project 'alpha'" in capsys.readouterr().err
    assert _get("gamma") is None


def test_boards_create_without_project_is_refused(home, capsys):
    assert _boards_create("orphan") == 1
    err = capsys.readouterr().err
    assert "needs a project" in err and "hermes project create" in err
    assert not kb.board_exists("orphan")
    with pytest.raises(ValueError, match="hermes project create"):
        kb.create_board("orphan")
    assert not kb.board_exists("orphan")


def test_boards_create_with_project_binds_it(home, capsys):
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Delta")
    assert _boards_create("delta-board", project="delta") == 0
    assert kb.board_exists("delta-board")
    assert _get(pid).board_slug == "delta-board"
    # A project already holding a board can't take a second one.
    assert _boards_create("delta-two", project="delta") == 1
    assert "already has board 'delta-board'" in capsys.readouterr().err
    assert not kb.board_exists("delta-two")
    # Unknown / archived projects are refused.
    assert _boards_create("ghost", project="nope") == 1
    with pdb.connect_closing() as conn:
        pdb.archive_project(conn, pdb.create_project(conn, name="Old"))
    assert _boards_create("old-board", project="old") == 1
    assert not kb.board_exists("ghost") and not kb.board_exists("old-board")


def test_python_api_project_id_counts_and_binds(home):
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Echo")
    kb.create_board("echo", project_id=pid)  # the dashboard's scope field
    assert _get(pid).board_slug == "echo"
    assert kb.read_board_metadata("echo")["project_id"] == pid


def test_system_boards_exempt_and_existing_boards_stay_noops(home):
    assert _boards_create("mac-runner") == 0
    assert kb.board_exists("mac-runner")
    kb.create_board("default")
    with pytest.raises(ValueError, match="system board"):
        kb.create_board("mac-runner", project="whatever")
    # Re-creating an existing board (mkdir -p semantics) needs no project.
    assert _project(["create", "Foxtrot"]) == 0
    assert _boards_create("foxtrot") == 0


def test_bind_board_refuses_a_board_bound_to_another_project(home, capsys):
    assert _project(["create", "One"]) == 0
    assert _project(["create", "Two", "--board", "two"]) == 0
    capsys.readouterr()
    assert _project(["bind-board", "two", "one"]) == 2
    assert "already bound to project 'one'" in capsys.readouterr().err
    assert _get("two").board_slug == "two"
    # Archived projects don't hold their board.
    assert _project(["archive", "one"]) == 0
    assert _project(["bind-board", "two", "one"]) == 0


def test_rule_off_keeps_upstream_behaviour(home, monkeypatch):
    monkeypatch.setenv(bp.ENV, "0")
    assert _boards_create("free") == 0
    assert _project(["create", "Golf"]) == 0
    assert _get("golf").board_slug is None and not kb.board_exists("golf")
    assert _project(["create", "Hotel", "--board", "free"]) == 0
    assert _project(["create", "India", "--board", "free"]) == 0  # no double-bind guard when off


def test_config_switch(home, monkeypatch):
    monkeypatch.delenv(bp.ENV)
    monkeypatch.delenv(bp.ENV_SYSTEM)
    monkeypatch.setattr(bp, "_kanban_cfg", lambda: {"boards_require_project": True, "system_boards": ["ops"]})
    assert bp.enforced() and bp.system_boards() == {"default", "ops"}
    monkeypatch.setattr(bp, "_kanban_cfg", dict)
    assert not bp.enforced() and bp.system_boards() == {"default"}


def test_dashboard_create_board_needs_a_project(home):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    plugin_file = _WORKTREE / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_kanban_plugin_bp_test", plugin_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    app = FastAPI()
    app.include_router(mod.router, prefix="/api/plugins/kanban")
    client = TestClient(app)
    r = client.post("/api/plugins/kanban/boards", json={"slug": "web-orphan"})
    assert r.status_code == 400 and "hermes project create" in r.text
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Juliet")
    r = client.post("/api/plugins/kanban/boards", json={"slug": "juliet", "project": "juliet"})
    assert r.status_code == 200, r.text
    assert _get(pid).board_slug == "juliet"
    assert r.json()["board"].get("project_id") is None


def test_cli_wires_project_flag(home, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(_WORKTREE)}

    def cli(*argv):
        return subprocess.run([sys.executable, "-m", "hermes_cli.main", *argv], env=env, capture_output=True,
                              text=True, cwd=str(_WORKTREE), timeout=60, check=False)

    r = cli("kanban", "boards", "create", "cli-orphan")
    assert r.returncode != 0 and "hermes project create" in r.stderr
    assert cli("project", "create", "Kilo").returncode == 0
    assert kb.board_exists("kilo")
    with pdb.connect_closing() as conn:
        pdb.create_project(conn, name="Lima")
    r = cli("kanban", "boards", "create", "lima-board", "--project", "lima")
    assert r.returncode == 0, r.stderr
    assert _get("lima").board_slug == "lima-board"
