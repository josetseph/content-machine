from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine.music_client import (
    PAD_CODE,
    _branch,
    repair_conditioning,
)

WORKFLOWS = Path(__file__).resolve().parents[1] / "comfy-ui"


def test_branch_clones_nodes_and_rewires_internal_links():
    wf = {
        "20": {"class_type": "Enc", "inputs": {"clip": ["149", 0], "tags": ""}},
        "211": {"class_type": "Save", "inputs": {"conditioning": ["20", 0]}},
        "149": {"class_type": "Loader", "inputs": {}},
    }
    out = _branch(wf, {"20", "211"}, 2)

    assert set(out) == {"20_2", "211_2"}
    # link to a shared loader stays pointed at the original node
    assert out["20_2"]["inputs"]["clip"] == ["149", 0]
    # link between two cloned nodes follows the clone
    assert out["211_2"]["inputs"]["conditioning"] == ["20_2", 0]


def test_branch_leaves_the_source_workflow_untouched():
    wf = json.loads((WORKFLOWS / "ace_encode.json").read_text())
    before = json.dumps(wf, sort_keys=True)
    _branch(wf, {"20", "211"}, 0)
    assert json.dumps(wf, sort_keys=True) == before


def _write_conditioning(path: Path, codes: list[int]) -> None:
    import torch

    cond = [[torch.zeros(1, 2, 2), {"audio_codes": [codes]}]]
    torch.save({"conditioning": cond, "format_version": 1}, path)


def test_repair_rewrites_out_of_range_codes_to_the_pad_constant(tmp_path: Path):
    """ComfyUI's ACE sampler emits a few out-of-vocab codes on every seed; a
    negative embedding index is fatal on MPS."""
    import torch

    src = tmp_path / "cond.conditioning"
    _write_conditioning(src, [10, -13795, PAD_CODE, 70000, 42])

    fixed, repaired, ratio = repair_conditioning(src)

    assert repaired == 2
    data = torch.load(fixed, map_location="cpu", weights_only=False)
    codes = data["conditioning"][0][1]["audio_codes"][0]
    assert all(0 <= c < 64000 for c in codes)
    assert codes == [10, PAD_CODE, PAD_CODE, PAD_CODE, 42]
    assert ratio == pytest.approx(1 / 5), "pad ratio measured before repair"


def test_repair_leaves_a_clean_plan_alone(tmp_path: Path):
    import torch

    src = tmp_path / "cond.conditioning"
    _write_conditioning(src, [1, 2, 3, 4])
    fixed, repaired, ratio = repair_conditioning(src)

    assert repaired == 0
    assert ratio == 0.0
    data = torch.load(fixed, map_location="cpu", weights_only=False)
    assert data["conditioning"][0][1]["audio_codes"][0] == [1, 2, 3, 4]


def test_repair_writes_a_sibling_and_keeps_the_original(tmp_path: Path):
    src = tmp_path / "cond.conditioning"
    _write_conditioning(src, [1, -5])
    fixed, _, _ = repair_conditioning(src)
    assert fixed != src
    assert src.exists(), "original stays inspectable"


def test_music_enabled_follows_config():
    from content_machine.music_client import music_enabled

    with patch("content_machine.music_client.load_config", return_value={"music": {"enabled": False}}):
        assert music_enabled() is False
    with patch("content_machine.music_client.load_config", return_value={}):
        assert music_enabled() is True
