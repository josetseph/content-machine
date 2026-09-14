"""ComfyUI is pinned, because master changes under us.

The provisioning script cloned master at --depth 1, so every pod got whatever
had been pushed that day. On 2026-09-13 the Marigold v2 commit (1d91a82,
#16232) tightened SaveConditioning: a conditioning option that is a list and
not all tensors now raises. The H3 encode phase passes `minimax_refs`, which is
exactly that, so three renders died at the first phase — on a pipeline that had
rendered fine four days earlier with no change on our side.
"""

from __future__ import annotations

import re
from pathlib import Path

SCRIPT = Path("scripts/provision_pod.sh").read_text()


def test_a_full_length_sha_is_pinned():
    """An abbreviation fails: `git fetch origin <sha>` needs all 40 characters,
    and GitHub answers a short one with "couldn't find remote ref"."""
    m = re.search(r"^COMFY_SHA=\$\{COMFY_SHA:-([0-9a-f]+)\}", SCRIPT, re.M)

    assert m, "no COMFY_SHA pin in the provisioning script"
    assert len(m.group(1)) == 40, f"fetch-by-sha needs 40 chars, got {len(m.group(1))}"


def test_master_is_not_cloned_blind():
    """`git clone --depth 1 <repo>` with no ref is the thing that broke."""
    assert "clone --depth 1 https://github.com/comfyanonymous/ComfyUI" not in SCRIPT


def test_the_pin_is_what_gets_checked_out():
    assert 'fetch -q --depth 1 origin "$COMFY_SHA"' in SCRIPT
    assert "checkout -q FETCH_HEAD" in SCRIPT


def test_the_reason_is_recorded_where_someone_will_bump_it():
    """A bare SHA invites an idle upgrade. The next person needs to know a
    render has to prove the new one before it ships."""
    assert "minimax_refs" in SCRIPT
    assert "after a render proves" in SCRIPT


def test_it_stays_overridable_for_testing_a_newer_build():
    assert "${COMFY_SHA:-" in SCRIPT, "must accept an env override"


def test_kitchen_attention_is_off_by_default():
    """Reported to match SageAttention and to beat PyTorch attention badly on
    older cards. Measured here it lost: the same beat at 20 steps took 16.4 min
    with it, against 11.1 and 12.0 without, across three Blackwells. Torch
    2.9's own kernels are already fast on this card."""
    assert '"${CM_CK_ATTENTION:-0}"' in SCRIPT, "default must be off"
    assert "16.4 min with it" in SCRIPT, "record the measurement, not just the verdict"


def test_the_flag_is_still_reachable():
    """Off, not deleted — a newer build or a different card could flip it."""
    assert "--use-ck-attention" in SCRIPT
    assert 'grep -q "use-ck-attention"' in SCRIPT, "guard against a build lacking it"
