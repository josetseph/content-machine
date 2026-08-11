import json

from content_machine.project_log import (
    log_event,
    log_image_job,
    log_llm_call,
    project_logging,
)


def test_project_logging_compact_by_default(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    with project_logging(project, "plan-scenes") as session:
        log_llm_call(
            system="sys",
            user='{"hello": 1}',
            response={"ok": True},
            model="test-model",
            thinking="long reasoning",
            answer='{"ok": true}',
        )
        log_image_job(
            filename="shot",
            prompt="a hare in a meadow under soft morning light with distant hills",
            seed=None,
            dest=str(project / "images" / "shot.png"),
            elapsed_sec=1.5,
            scene_id=0,
            beat_id=1,
        )

    jsonl = (project / "logs" / "pipeline.jsonl").read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(line) for line in jsonl]
    names = [e["event"] for e in events]
    assert names[0] == "stage_start"
    assert "llm_call" in names
    assert "image_job" in names
    assert names[-1] == "stage_end"

    llm = next(e for e in events if e["event"] == "llm_call")
    assert "system" not in llm["data"]
    assert "thinking" not in llm["data"]
    assert llm["data"]["system_chars"] == 3
    assert llm["data"]["user_chars"] == len('{"hello": 1}')

    text = (project / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert "plan-scenes" in text
    assert "system_chars" in text
    assert "long reasoning" not in text
    assert '  system:\n' not in text
    assert session.exists()
    session_text = session.read_text(encoding="utf-8")
    assert "long reasoning" not in session_text
    assert '  system:\n' not in session_text
    assert '  thinking:\n' not in session_text


def test_project_logging_debug_includes_full_payloads(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    with project_logging(project, "plan-scenes", debug=True) as session:
        log_llm_call(
            system="sys",
            user='{"hello": 1}',
            response={"ok": True},
            model="test-model",
            thinking="long reasoning",
        )
        log_image_job(
            filename="shot",
            prompt="a hare",
            seed=None,
            dest=str(project / "images" / "shot.png"),
        )

    text = session.read_text(encoding="utf-8")
    assert "sys" in text
    assert "long reasoning" in text
    assert "a hare" in text


def test_log_event_noop_without_project_context():
    # Should not raise when no project is bound.
    log_event("orphan", message="ignored")
