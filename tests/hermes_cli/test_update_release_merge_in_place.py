"""LOCAL PATCH (t_7c802ea6): with ``updates.parked_branch_strategy: update_in_place`` a stable
release MERGES into the maintained branch the checkout is on, instead of detaching at the tag and
silently dropping that branch's commits. A conflicting release stops the update with the branch
and tree untouched."""
import subprocess

import pytest

import hermes_cli.main as hermes_main
from hermes_cli import update_cmd

GIT = ["git"]


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "hermes-agent"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "T")
    (repo / "core.py").write_text("VALUE = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "v1")
    _git(repo, "tag", "v1.0.0")
    _git(repo, "checkout", "-q", "-b", "local/john-patches")
    (repo / "patch.py").write_text("LOCAL = True\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "local patch")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo, raising=False)
    monkeypatch.setattr(update_cmd, "_updates_config", lambda: {"parked_branch_strategy": "update_in_place"})
    return repo


def _release(repo, name, content):
    _git(repo, "checkout", "-q", "v1.0.0")
    (repo / "core.py").write_text(content)
    _git(repo, "commit", "-qam", name)
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", name)
    _git(repo, "checkout", "-q", "local/john-patches")
    return sha


def test_release_merges_into_the_maintained_branch(checkout):
    sha = _release(checkout, "v1.0.1", "VALUE = 2\n")
    assert update_cmd._merge_release_in_place(GIT, "main", sha) is True
    assert _git(checkout, "branch", "--show-current") == "local/john-patches"
    assert (checkout / "patch.py").exists()  # the local commit still runs
    assert (checkout / "core.py").read_text() == "VALUE = 2\n"  # and so does the release
    assert update_cmd._release_merged_in_place(GIT, "main", sha) is True
    assert _git(checkout, "tag", "-l", "pre-update-*")


def test_conflicting_release_stops_with_the_branch_untouched(checkout):
    (checkout / "core.py").write_text("VALUE = 'local'\n")
    _git(checkout, "commit", "-qam", "local edit of core")
    before = _git(checkout, "rev-parse", "HEAD")
    sha = _release(checkout, "v1.0.2", "VALUE = 3\n")
    with pytest.raises(SystemExit) as stop:
        update_cmd._merge_release_in_place(GIT, "main", sha)
    assert stop.value.code == 1
    assert _git(checkout, "rev-parse", "HEAD") == before
    assert _git(checkout, "status", "--porcelain") == ""
    assert _git(checkout, "branch", "--show-current") == "local/john-patches"


def test_switch_strategy_and_detached_head_keep_upstream_behaviour(checkout, monkeypatch):
    sha = _release(checkout, "v1.0.1", "VALUE = 2\n")
    monkeypatch.setattr(update_cmd, "_updates_config", lambda: {"parked_branch_strategy": "switch"})
    assert update_cmd._merge_release_in_place(GIT, "main", sha) is False
    monkeypatch.setattr(update_cmd, "_updates_config", lambda: {"parked_branch_strategy": "update_in_place"})
    _git(checkout, "checkout", "-q", "--detach")
    assert update_cmd._merge_release_in_place(GIT, "main", sha) is False
    _git(checkout, "checkout", "-q", "main")  # the channel branch itself is the upstream path
    assert update_cmd._merge_release_in_place(GIT, "main", sha) is False
