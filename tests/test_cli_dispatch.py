"""CLI dispatcher structure: three tiers, no overlap, help lists everything."""
from rsforge import cli


def test_command_groups_partition():
    groups = [set(cli.SENSOR_COMMANDS), set(cli.FUSION_COMMANDS), set(cli.TOOL_COMMANDS)]
    union = set().union(*groups)
    assert union == set(cli.ALL_COMMANDS)
    assert sum(len(g) for g in groups) == len(union)  # pairwise disjoint


def test_help_lists_every_command(capsys):
    cli._print_help()
    out = capsys.readouterr().out
    for cmd in cli.ALL_COMMANDS:
        assert cmd in out
    for section in ("Sensor lanes:", "Fusion lanes:", "Tools:"):
        assert section in out


# ── every command's own --help must actually render (2026-08-21) ────────────
#
# THE INCIDENT: `rsforge fuse-annotate --help` exited 1 with
# `TypeError: %o format: an integer is required, not dict`. A help string had
# picked up a literal `3.9%` while being edited, and argparse expands every help
# string through `help % params` — where `"% o"` is a valid printf conversion
# (space flag + octal). 19 of the 20 wired commands exited 0; the one being
# refined did not, and running --help once falsified the whole refinement.
#
# NOTHING IN THE REPO INVOKED A LANE CLI'S --help. The tests above exercise the
# DISPATCHER's own printer (`cli._print_help`), which never touches an
# argparse parser, and the usage-error path (`SystemExit(2)`) formats usage
# WITHOUT expanding help strings — so the defect sat in the one place every
# existing test walked around.

import importlib
import io
import sys
from contextlib import redirect_stderr, redirect_stdout

import pytest


@pytest.mark.parametrize("cmd", sorted(cli.ALL_COMMANDS))
def test_every_command_renders_its_own_help(cmd, monkeypatch):
    """`<cmd> --help` exits 0 and prints something.

    Both halves matter: a crash is a non-zero exit, but a parser that swallowed
    its own output would exit 0 with nothing printed, and a user could not tell
    the two apart from the exit code alone. Parametrised per command so the
    report NAMES the broken one rather than the first one — a single loop
    would stop at `convert-hdf5` and never reach `fuse-annotate`.
    """
    module_path, func_name = cli.ALL_COMMANDS[cmd].rsplit(":", 1)
    main = getattr(importlib.import_module(module_path), func_name)
    monkeypatch.setattr(sys, "argv", [f"rsforge {cmd}", "--help"])
    buf = io.StringIO()
    with pytest.raises(SystemExit) as e:
        with redirect_stdout(buf), redirect_stderr(buf):
            main()
    assert e.value.code == 0, f"{cmd} --help exited {e.value.code}"
    assert buf.getvalue().strip(), f"{cmd} --help printed nothing"
