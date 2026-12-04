"""context_from must inject the previous run's answer, not its prompt (#117290).

Stored agent-run archives are ``# Cron Job`` / ``## Prompt`` / ``## Response``
documents; skill-bearing prompts routinely exceed the 8000-char injection
budget, so head-truncation amputated the ``## Response`` section and
self-continuity silently became a no-op.
"""

import sys
from pathlib import Path

import pytest
import cron.scheduler
import run_agent

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    """Isolated cron environment with temp HERMES_HOME."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "cron").mkdir()
    (hermes_home / "cron" / "output").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    import cron.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")

    return hermes_home


def _write_archive(cron_env, job_id: str, filename: str, body: str) -> None:
    from cron.jobs import OUTPUT_DIR

    out_dir = OUTPUT_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(body, encoding="utf-8")


def _run_stub_job(monkeypatch, job, answer):
    """Run ``job`` through the real writer with a stub agent returning ``answer``."""
    class Agent:
        def __init__(self, *args, **kwargs):
            pass

        def run_conversation(self, *args, **kwargs):
            return {"final_response": answer, "completed": True, "failed": False}

    monkeypatch.setattr(run_agent, "AIAgent", Agent)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kwargs: {"provider": "openai", "api_key": "fixture"})
    return cron.scheduler.run_job(job)


class TestResponseSurvivesLongPrompt:
    """The answer, not the prompt, is the part continuity needs."""

    def test_long_prompt_archive_keeps_response(self, cron_env):
        from cron.jobs import create_job
        from cron.scheduler import _build_job_prompt

        job = create_job(prompt="Run the daily check", schedule="0 8 * * *", context_from="self")
        _write_archive(
            cron_env, job["id"], "2026-09-19_08-00-00.md",
            "# Cron Job: probe\n\n## Prompt\n\n" + "SKILL LINE\n" * 1800 +
            "\n\n## Response\n\nCONCLUSION-MARKER-42\n",
        )

        prompt = _build_job_prompt(job)

        assert "CONCLUSION-MARKER-42" in prompt
        assert "SKILL LINE" not in prompt  # the prompt half is dropped, not the answer


class TestUnusableAnswersFallThrough:
    """A [SILENT] or blank response is not usable continuity."""

    def test_silent_response_falls_through_to_older_archive(self, cron_env):
        from cron.jobs import create_job
        from cron.scheduler_prompt import _inject_context_from

        job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
        _write_archive(
            cron_env, job["id"], "2026-09-18_08-00-00.md",
            "# Cron Job: probe\n\n## Prompt\n\ndo the thing\n\n## Response\n\nOLDER-REAL-ANSWER\n",
        )
        _write_archive(
            cron_env, job["id"], "2026-09-19_08-00-00.md",
            "# Cron Job: probe\n\n## Prompt\n\ndo the thing\n\n## Response\n\n[SILENT]\n",
        )

        prompt, injected = _inject_context_from(job, "Report")

        assert injected is True
        assert "OLDER-REAL-ANSWER" in prompt
        assert "[SILENT]" not in prompt

class TestScriptModeArchives:
    """Archives without a ## Response heading (script-mode) stay whole-document."""

    def test_headingless_archive_injects_whole_document(self, cron_env):
        from cron.jobs import create_job
        from cron.scheduler_prompt import _inject_context_from

        job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
        _write_archive(cron_env, job["id"], "2026-09-19_08-00-00.md",
                       "\n\nplain script payload\nline two\n\n")

        prompt, injected = _inject_context_from(job, "Report")

        assert injected is True
        # Whole document, but trimmed like every other archive answer.
        assert "```\nplain script payload\nline two\n```" in prompt


def test_writer_reader_preserve_response_with_nested_frames(cron_env, monkeypatch, cron_owner):
    from cron.jobs import create_job, save_job_output
    from cron.scheduler_prompt import _inject_context_from

    answer = "摘要 before heading\r\n\r\n## Response\nsubsection\n**Response Characters:** 4\n## Response\n\nbody\n\n  "

    job = create_job(prompt="Original prompt noise\r\n**Response Characters:** 4\n## Response\n\nbody",
                     schedule="0 8 * * *", context_from="self")
    success, archive, _final, error = _run_stub_job(monkeypatch, job, answer)
    assert success, error
    save_job_output(job["id"], archive)
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected
    assert answer.replace("\r\n", "\n").strip() in prompt
    assert "Original prompt noise" not in prompt


def test_truncated_outer_frame_cannot_promote_a_quoted_inner_frame(cron_env, monkeypatch, cron_owner):
    import os
    from cron.jobs import create_job, save_job_output, OUTPUT_DIR
    from cron.scheduler_prompt import _inject_context_from

    quoted = "QUOTED INNER ANSWER"
    suffix = "\nThis tail will be lost."
    answer = ("Outer response introduction\n"
              f"**Response Characters:** {len(quoted)}\n## Response\n\n{quoted}"
              + suffix)

    job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
    success, archive, _final, error = _run_stub_job(monkeypatch, job, answer)
    assert success, error
    save_job_output(job["id"], archive)
    saved = next((OUTPUT_DIR / job["id"]).glob("*.md"))
    complete = saved.read_text(encoding="utf-8")
    assert complete.endswith(suffix + "\n")
    # Simulate a partial write: the quoted inner frame now reaches EOF exactly,
    # but the enclosing writer-owned response is missing its declared suffix.
    saved.write_text(complete[:-len(suffix + "\n")] + "\n", encoding="utf-8")
    os.utime(saved, (2, 2))
    prompt, injected = _inject_context_from(job, "Next task")
    assert not injected
    assert prompt == "Next task"

    _write_archive(cron_env, job["id"], "older.md", "## Response\n\nOLDER COMPLETE ANSWER\n")
    os.utime(OUTPUT_DIR / job["id"] / "older.md", (1, 1))
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected
    assert "OLDER COMPLETE ANSWER" in prompt
    assert quoted not in prompt

    # Losing the response boundary itself is also unusable, not a script archive.
    saved.write_text(complete.split("**Response Characters:**", 1)[0], encoding="utf-8")
    os.utime(saved, (2, 2))
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected and "OLDER COMPLETE ANSWER" in prompt
    assert "## Prompt" not in prompt


# A Core Data epoch offset reads as a phone number to the secret/phone redactor
# (``+978307200`` -> ``+978****7200``); built from parts so this file stays greppable.
_PHONE_LIKE = "+97830" + "7200"


def test_storage_redaction_keeps_the_writer_frame_exact(cron_env, monkeypatch, cron_owner):
    """Gateway-owned runs reach disk through the state.db result copy, which is redacted
    after the run document is built. The frames must count the redacted text, or every
    archive whose prompt carries a phone-like number is rejected and context_from keeps
    re-injecting a stale older answer."""
    from cron.jobs import create_job, save_job_output
    from cron.scheduler_prompt import _archive_answer, _inject_context_from
    from gateway.session_results import _redacted

    # v0.23.6's redactor skips a number glued to a word (``ZDATE+…``), so the prompt keeps it
    # standalone, as a pasted offset or phone number would be.
    job = create_job(prompt=f"Use datetime(ZDATE + {_PHONE_LIKE}, 'unixepoch') for recordings",
                     name="Recording digest", schedule="0 8 * * *", context_from="self")
    success, archive, _final, error = _run_stub_job(
        monkeypatch, job, f"FRESH REPORT; callback {_PHONE_LIKE}")
    assert success, error
    assert _PHONE_LIKE not in archive  # masked before the frames were measured
    stored = _redacted(archive)  # what the canonical path persists and saves
    assert stored == archive  # the storage pass no longer shifts any framed section
    save_job_output(job["id"], stored)
    _write_archive(cron_env, job["id"], "0000-older.md", "## Response\n\nSTALE OLDER ANSWER\n")
    import os
    from cron.jobs import OUTPUT_DIR
    os.utime(OUTPUT_DIR / job["id"] / "0000-older.md", (1, 1))

    answer = _archive_answer(stored)
    assert answer is not None and answer.startswith("FRESH REPORT")
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected
    assert "FRESH REPORT" in prompt
    assert "STALE OLDER ANSWER" not in prompt


def _framed_doc(prompt_body: str, stamped_prompt_len: int, response: str) -> str:
    return ("# Cron Job: probe\n\n**Job ID:** abc\n**Run Time:** 2026-11-12 07:32:56\n"
            f"**Schedule:** 0 8 * * *\n\n**Prompt Characters:** {stamped_prompt_len}\n"
            f"## Prompt\n\n{prompt_body}\n\n"
            f"**Response Characters:** {len(response)}\n## Response\n\n{response}\n")


@pytest.mark.parametrize("drift", [2, -10])
def test_archive_redacted_after_framing_still_yields_its_answer(drift):
    """Archives already on disk were masked after their prompt frame was stamped
    (+2 chars for the epoch, -10 for a shortened token): recover the response frame
    that validates to EOF instead of discarding the run."""
    from cron.scheduler_prompt import _archive_answer

    body = ("quoted frame **Response Characters:** 4\n## Response\n\nbody\n"
            f"epoch ZDATE+978****7200 {'x' * 40}")
    response = "CURRENT ANSWER"
    doc = _framed_doc(body, len(body) - drift, response)
    assert _archive_answer(doc) == response

    # A truncated drifted document is still unusable.
    assert _archive_answer(doc[:-4] + "\n") is None
    # So is one that lost the response frame altogether.
    assert _archive_answer(doc.split("**Response Characters:**", 1)[0]) is None


def test_exact_frame_still_wins_over_a_validating_quoted_frame():
    """With an intact prompt frame the writer's boundary is used even if a quoted
    frame inside the response would also validate to EOF."""
    from cron.scheduler_prompt import _archive_answer

    quoted = "INNER"
    response = f"OUTER intro\n**Response Characters:** {len(quoted) + 0}\n## Response\n\n{quoted}"
    doc = _framed_doc("prompt", len("prompt"), response)
    assert _archive_answer(doc) == response
