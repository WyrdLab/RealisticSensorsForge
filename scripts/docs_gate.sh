#!/usr/bin/env bash
# Docstring gate (2.1i): ruff and pydoclint on all of src/ -- the rsforge
# package and src/rsviewer_provider.py, the viewer seam beside it (ADR 0008).
# The docstrings were done one subpackage at a time, each joining a FINISHED
# list in the commit that brought it to zero; dvs, the last, joined in batch
# 5, and the owner brought the seam in on 2026-10-30, so the gate is src/.
#
# Run from any directory, with the tools in the environment:
#   UV_PROJECT_ENVIRONMENT=<scratch venv> uv run --offline --locked --extra all \
#     --with ruff==0.17.0 --with pydoclint==0.11.1 bash scripts/docs_gate.sh
# Exit 0 only when both tools report nothing; config in pyproject.toml.
set -u

cd "$(dirname "$0")/.." || exit 2

status=0
ruff check src || status=1
pydoclint src || status=1
if [ "$status" -eq 0 ]; then
    echo "docs gate: clean on src/"
else
    echo "docs gate: FAILED on src/" >&2
fi
exit "$status"
