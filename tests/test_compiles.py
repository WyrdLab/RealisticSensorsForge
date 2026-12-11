"""Every module under ``src/`` compiles on the interpreter running the suite.

``thermal/console.py`` put a ``\\u00b0`` escape inside f-string replacement
fields, which only Python 3.12+ accepts (PEP 701). ``requires-python`` said
3.11 then, and the module is imported lazily (``thermal/cli.py``), so nothing failed
until ``rsforge thermal`` reached console mode on 3.11 (phase 1 review 1.3-F02).
Compiling the whole tree here makes a syntax error in ANY module a test
failure, lazy imports or not.

NOTE: the guard sees only what the RUNNING interpreter rejects. A construct
newer than the floor in ``pyproject.toml`` fails here only when the suite runs
on the floor itself. The floor is 3.12 now, so the PEP 701 escape is allowed.
"""
from __future__ import annotations

from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
MODULES = sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)


def test_the_module_list_is_not_empty():
    # A moved src/ would otherwise make the parametrized test below vanish.
    assert any(p.parts[-2:] == ("rsforge", "__init__.py") for p in MODULES), MODULES


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(SRC)))
def test_module_compiles(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
