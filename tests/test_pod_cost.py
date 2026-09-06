"""What a pod costs comes from RunPod, not from memory.

The API returns `costPerHr` on every pod, so the hourly rate never needs to be
estimated — and estimating it is how a rental gets described as "$2 to $3 an
hour" when the dashboard says $2.12.
"""

from __future__ import annotations

import pytest

from content_machine.remote import Pod


def _pod(**raw) -> Pod:
    return Pod(id="p", name="content-machine", raw=raw)


def test_the_rate_is_read_from_the_api():
    assert _pod(costPerHr=2.12).cost_per_hr == pytest.approx(2.12)


def test_a_string_rate_is_still_a_number():
    """RunPod has returned numbers as strings before."""
    assert _pod(costPerHr="0.74").cost_per_hr == pytest.approx(0.74)


def test_a_missing_rate_is_zero_not_a_guess():
    assert _pod().cost_per_hr == 0.0
    assert _pod(costPerHr=None).cost_per_hr == 0.0


def test_nonsense_does_not_break_a_rental():
    assert _pod(costPerHr="free").cost_per_hr == 0.0


def test_the_rental_line_quotes_the_real_price():
    import inspect

    from content_machine import remote

    src = inspect.getsource(remote.create_pod)
    assert "pod.cost_per_hr" in src
    assert "/hr" in src


def test_an_unpriced_pod_says_nothing_rather_than_zero():
    """'$0.00/hr' would be a worse lie than saying nothing."""
    import inspect

    from content_machine import remote

    src = inspect.getsource(remote.create_pod)
    assert 'if rate else ""' in src
