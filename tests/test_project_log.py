import json

from content_machine.project_log import (
    log_event,
    log_image_job,
    log_llm_call,
    project_logging,
)


def test_project_logging_writes_jsonl_and_text(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    with project_logging(project, "plan-scenes") as session:
        log_llm_call(
            system="sys",
            user='{"hello": 1}',
            response={"ok": True},
            model="test-model",
        )
        log_image_job(
            filename="shot",
            prompt="a hare",
            negative_prompt="blurry",
            seed=None,
            dest=str(project / "images" / "shot.png"),
            elapsed_sec=1.5,
            scene_id=0,
            beat_id=1,
        )

    jsonl = (project / "logs" / "pipeline.jsonl").read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(line)["event"] for line in jsonl]
    assert events[0] == "stage_start"
    assert "llm_call" in events
    assert "image_job" in events
    assert events[-1] == "stage_end"

    text = (project / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert "plan-scenes" in text
    assert "a hare" in text
    assert session.exists()
    assert "sys" in session.read_text(encoding="utf-8")


def test_log_event_noop_without_project_context():
    # Should not raise when no project is bound.
    log_event("orphan", message="ignored")
