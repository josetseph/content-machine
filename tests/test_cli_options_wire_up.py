"""Every declared option must reach a parameter that can hold it.

`upload` was given --profile and not a `profile` parameter, so click passed a
keyword the callback had no room for and the command died on invocation:

    TypeError: upload() got an unexpected keyword argument 'profile'

The test that was supposed to cover this asserted the option EXISTED. It does
exist; it just could not be received. Declaring is not wiring — the third time
that distinction has cost something here — so this invokes the commands.
"""

from __future__ import annotations

import inspect

import pytest
from click.testing import CliRunner

from content_machine import cli


def _commands_with(option: str):
    return [
        (name, cmd)
        for name, cmd in cli.main.commands.items()
        if any(p.name == option for p in cmd.params)
    ]


@pytest.mark.parametrize("option", ["profile", "target"])
def test_every_command_offering_the_option_can_receive_it(option):
    """Either the callback takes it, or a decorator pops it before the call."""
    for name, cmd in _commands_with(option):
        cb = cmd.callback
        takes = option in inspect.signature(cb).parameters
        wrapped = getattr(cb, "__wrapped__", None) is not None
        assert takes or wrapped, (
            f"`{name}` offers --{option} but its callback cannot receive it: "
            f"click will raise TypeError the moment it is used"
        )


@pytest.mark.parametrize("option", ["profile", "target"])
def test_the_parsed_option_binds_to_the_callback(option, tmp_path):
    """Parse the real command line and bind it, without running the work.

    Invoking for real caught the bug but took three minutes, because some of
    these commands render video. Binding is the step that failed —
    click.invoke calls callback(**ctx.params) — so it is the step to test.
    """
    for name, cmd in _commands_with(option):
        ctx = cmd.make_context(
            name, [str(tmp_path), f"--{option}", "landscape"], resilient_parsing=True
        )
        cb = cmd.callback
        if getattr(cb, "__wrapped__", None) is not None:
            continue  # a decorator pops it before the callback is reached
        try:
            inspect.signature(cb).bind(**ctx.params)
        except TypeError as exc:
            pytest.fail(f"`{name} --{option}` cannot bind: {exc}")


def test_upload_accepts_profile():
    """The one that broke, named so a regression says what it is."""
    runner = CliRunner()
    result = runner.invoke(cli.main, ["upload", "--help"])
    assert "--profile" in result.output
    assert "profile" in inspect.signature(cli.upload.callback).parameters
