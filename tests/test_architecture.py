"""ADR 0003 decision 5: the dependency arrows are a GUARD, not a convention.

Parses every import in src/rsforge and asserts the layer rules: lanes import
only ``common``; ``common`` imports nothing above itself; fusion imports lane
code only via ``<lane>.api``. Before this test existed the graph was clean by
discipline alone — a guard that cannot fail is not a guard.

Adversarially verified at birth: run against the pre-migration tree (with the
``splat -> fusion.geometry`` debt still present and EXEMPT empty) this fails
loudly on exactly that arrow.
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "rsforge"

LANES = {"depth", "dvs", "flow", "imu", "lidar", "scenecapture",
         "scenecapturecube", "segmentation", "splat", "thermal"}

# ADR 0003 application order: step 1 ships with ONE exemption — the recorded
# ADR 0002 §5 debt — which step 2 (the geometry migration) removes. Adding an
# entry here is a doctrine decision, not a convenience: it needs an ADR.
EXEMPT: set[tuple[str, str]] = set()   # zero exemptions since the ADR 0003 d.6
#                                        # geometry migration dissolved splat->fusion

_IMPORT = re.compile(r"^\s*(?:from|import)\s+rsforge\.(\w+)(?:\.(\w+))?", re.M)


def _package(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def _edges():
    for f in SRC.rglob("*.py"):
        if "__pycache__" in f.parts:
            continue
        src = _package(f)
        for m in _IMPORT.finditer(f.read_text()):
            dst, sub = m.group(1), m.group(2)
            if dst != src:
                yield f.relative_to(SRC).as_posix(), src, dst, sub


def test_lanes_import_only_common():
    """No lane->lane, no lane->fusion (upward), no lane->tool."""
    bad = [(f, f"{src} -> {dst}") for f, src, dst, _sub in _edges()
           if src in LANES and dst != "common" and (src, dst) not in EXEMPT]
    assert not bad, f"lanes may import only common/ (ADR 0003 d.1): {bad}"


def test_common_imports_nothing_above_itself():
    bad = [(f, f"common -> {dst}") for f, src, dst, _sub in _edges()
           if src == "common"]
    assert not bad, f"common/ is the bottom layer (ADR 0003 d.1): {bad}"


def test_fusion_imports_lane_code_only_via_api():
    """The lane public surface is <lane>.api, nothing else (ADR 0003 d.2)."""
    bad = [(f, f"fusion -> {dst}.{sub}") for f, src, dst, sub in _edges()
           if src == "fusion" and dst in LANES and sub != "api"]
    assert not bad, f"fusion may import a lane only via <lane>.api: {bad}"
