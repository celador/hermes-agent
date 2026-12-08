"""Boards 1-1 with projects (opt-in rule; LOCAL PATCH t_78163717).

Off by default, so upstream behaviour is unchanged. Turned on by ``kanban.boards_require_project: true``
in ``config.yaml`` or ``HERMES_KANBAN_BOARDS_REQUIRE_PROJECT=1`` (the env var wins). With it on:

- a NEW board needs a live (non-archived) project that has no other board: ``kanban_db.create_board(
  project=...)`` / ``hermes kanban boards create <slug> --project <id|slug>`` (``project_id``, the
  dashboard's scope field, counts too). The board is bound to it (``projects.board_slug``);
- ``hermes project create`` makes and binds its board (slug = the project slug, or ``--board``);
- a board bound to one live project can't be bound to another (create, ``bind-board``, ``projects.update``).

System boards are exempt: ``default`` plus ``kanban.system_boards`` (list) or
``HERMES_KANBAN_SYSTEM_BOARDS`` (comma-separated). Re-creating a board that already exists stays a no-op.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Optional

ENV = "HERMES_KANBAN_BOARDS_REQUIRE_PROJECT"
ENV_SYSTEM = "HERMES_KANBAN_SYSTEM_BOARDS"
CREATE_HINT = (
    "create the project and its board together with `hermes project create <name> [folder] "
    "[--board <slug>]`, or pass --project <id|slug> naming a project that has no board yet"
)


class BoardProjectError(ValueError):
    """The 1-1 rule refused a board create / bind."""


def _kanban_cfg() -> dict:
    with contextlib.suppress(Exception):
        from hermes_cli.config import load_config_readonly

        cfg = (load_config_readonly() or {}).get("kanban") or {}
        return cfg if isinstance(cfg, dict) else {}
    return {}


def enforced() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    return bool(_kanban_cfg().get("boards_require_project", False))


def system_boards() -> frozenset[str]:
    env = os.environ.get(ENV_SYSTEM)
    extra: Any = env.split(",") if env is not None else (_kanban_cfg().get("system_boards") or [])
    if isinstance(extra, str):
        extra = extra.split(",")
    return frozenset({"default", *(str(x).strip().lower() for x in extra if str(x).strip())})


def owner_of(conn, board: str, *, exclude_id: Optional[str] = None):
    """The live project bound to ``board`` (other than ``exclude_id``), else None."""
    from hermes_cli import projects_db as pdb

    return next((p for p in pdb.list_projects(conn) if p.board_slug == board and p.id != exclude_id), None)


def check_board_free(conn, board: Optional[str], project_id: Optional[str] = None) -> None:
    """Refuse binding ``board`` when another live project holds it (rule on only)."""
    if not board or not enforced():
        return
    other = owner_of(conn, board, exclude_id=project_id)
    if other is not None:
        raise BoardProjectError(
            f"board {board!r} is already bound to project {other.slug!r} ({other.id}); "
            "a board belongs to exactly one project"
        )


def _resolve(conn, ref: str):
    from hermes_cli import projects_db as pdb

    proj = pdb.get_project(conn, str(ref).strip())
    if proj is None or proj.archived:
        raise BoardProjectError(f"no live project {ref!r}; {CREATE_HINT}")
    return proj


def _bind(conn, proj, board: str) -> None:
    from hermes_cli import projects_db as pdb

    if proj.board_slug and proj.board_slug != board:
        raise BoardProjectError(
            f"project {proj.slug!r} already has board {proj.board_slug!r}; a project has exactly one board"
        )
    check_board_free(conn, board, proj.id)
    if proj.board_slug != board:
        pdb.update_project(conn, proj.id, board_slug=board)


def board_project_for_create(
    board: str, *, project: Optional[str], project_id: Optional[str], new: bool,
) -> Optional[str]:
    """Validate a ``create_board`` call before anything is written; return the project ref to bind
    afterwards (``bind_created_board``), else None. Raises :class:`BoardProjectError`."""
    on = enforced() and board not in system_boards()
    ref = (project or "").strip() or ((project_id or "").strip() if on else "")
    if not ref:
        if on and new:
            raise BoardProjectError(f"board {board!r} needs a project: {CREATE_HINT}")
        return None
    if board in system_boards():
        raise BoardProjectError(f"{board!r} is a system board and belongs to no project")
    from hermes_cli import projects_db as pdb

    with pdb.connect_closing() as conn:
        proj = _resolve(conn, ref)
        if proj.board_slug and proj.board_slug != board:
            raise BoardProjectError(
                f"project {proj.slug!r} already has board {proj.board_slug!r}; a project has exactly one board"
            )
        check_board_free(conn, board, proj.id)
    return proj.id


def bind_created_board(board: str, project_ref: str) -> None:
    from hermes_cli import projects_db as pdb

    with pdb.connect_closing() as conn:
        _bind(conn, _resolve(conn, project_ref), board)


def create_project_with_board(conn, *, name: str, slug: Optional[str] = None, board_slug: Optional[str] = None,
                              **fields) -> str:
    """``hermes project create`` with the rule on: the project and its board (slug = the project slug
    unless ``board_slug``) are made together; an existing board is bound. Returns the project id."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    pslug = pdb._unique_slug(conn, (pdb.normalize_slug(slug) if slug else None) or pdb._slugify(name))
    board = kb._require_slug(board_slug or pslug)
    if board in system_boards():
        raise BoardProjectError(f"{board!r} is a system board and belongs to no project")
    check_board_free(conn, board)
    pid = pdb.create_project(conn, name=name, slug=pslug, board_slug=board, **fields)
    try:
        proj = pdb.get_project(conn, pid)
        assert proj is not None, "project vanished after create"
        live = kb.board_exists(board) and not kb.read_board_metadata(board).get("archived")
        if not live:
            kb.create_board(board, name=proj.name, description=proj.description,
                            default_workdir=proj.primary_path, project=pid)
        elif proj.primary_path:
            kb.write_board_metadata(board, default_workdir=proj.primary_path)
    except BaseException:
        pdb.delete_project(conn, pid)
        raise
    return pid
