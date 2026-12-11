"""Shared fixtures: the committed capture fixtures in BOTH capture-time forms.

``captures`` is parametrized ``old`` / ``new``: ``old`` is the committed tree
(pre-RS-ADR-0034 records, read through the capture_reader shim), ``new`` the
same capture rewritten into the ADR-0034 form by ``tests.new_format`` (built
once per session). A lane test that takes ``captures`` therefore proves both
that old captures still read and that a new capture reads — against ONE
golden, because the two forms describe the same instants.
"""
import pytest

from tests.characterization.harness import FIXTURES
from tests.new_format import convert_tree


@pytest.fixture(scope="session")
def new_format_captures(tmp_path_factory):
    """The committed fixtures rewritten into the ADR-0034 form (read-only use)."""
    return convert_tree(FIXTURES, tmp_path_factory.mktemp("adr0034") / "captures")


@pytest.fixture(params=["old", "new"])
def captures(request):
    if request.param == "old":
        return FIXTURES
    return request.getfixturevalue("new_format_captures")
