"""Pins for the fusion output-path convention (``common.output_paths``).

``run-all`` has always defaulted to ``<capture>/analysis_output`` while every
fusion CLI required ``-o``, so fusion outputs landed wherever the caller was
standing. These pin the convention that closes that gap, and — more usefully —
that each CLI actually APPLIES it. A helper nothing calls is the failure mode
this session already met twice: the math was pinned, the wiring
was not.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from rsforge.common.output_paths import (
    ANALYSIS_DIRNAME, FUSION_DIRNAME, default_fusion_output, resolve_fusion_output,
)

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "captures" / "SimpleSceneOBB"

# command -> (module path, subdirectory name)
FUSION_CLIS = {
    "fuse-lidar-rgb":  ("src/rsforge/fusion/cli.py", "lidar_rgb"),
    "fuse-cam-cam":    ("src/rsforge/fusion/cli_camcam.py", "cam_cam"),
    "fuse-annotate":   ("src/rsforge/fusion/cli_annotate.py", "annotate"),
    "splat-export":    ("src/rsforge/splat/cli.py", "splat_export"),
    "splat-seed":      ("src/rsforge/splat/seed_cli.py", "splat_seed"),
    "splat-channels":  ("src/rsforge/splat/channels_cli.py", "splat_channels"),
}


def test_default_shape():
    got = default_fusion_output("/caps/series0", "annotate")
    assert got == os.path.join(
        os.path.abspath("/caps/series0"), ANALYSIS_DIRNAME, FUSION_DIRNAME, "annotate")


def test_explicit_out_always_wins():
    """The default removes a required flag; it must never override an intent the
    caller expressed."""
    assert resolve_fusion_output("/somewhere/else", "/caps/s0", "annotate") == \
        os.path.abspath("/somewhere/else")


def test_default_shares_run_alls_root():
    """One capture, ONE analysis tree. If run-all's root ever moves, this fails
    rather than letting the two silently diverge."""
    import re
    src = (REPO / "src" / "rsforge" / "run_all_analysis.py").read_text()
    assert re.search(rf'["\']{ANALYSIS_DIRNAME}["\']', src), (
        f"run_all no longer uses {ANALYSIS_DIRNAME!r} — the fusion default now "
        "points somewhere run-all does not write")


def test_no_fusion_cli_still_requires_out():
    """Structural guard: the point was removing `required=True` from all of them.
    A tool added later that keeps it will fail here rather than quietly
    reintroducing the inconsistency."""
    offenders = []
    for cmd, (rel, _sub) in FUSION_CLIS.items():
        src = (REPO / rel).read_text()
        if 'required=True' in src and '"--out"' in src:
            for line in src.splitlines():
                if '"--out"' in line and 'required=True' in line:
                    offenders.append(cmd)
        if "resolve_fusion_output" not in src:
            offenders.append(f"{cmd} (never calls resolve_fusion_output)")
    assert not offenders, offenders


def test_splat_verify_keeps_its_own_default():
    """The documented exception. splat-verify is rooted at a splat EXPORT dir,
    not a capture session, and already defaults to <export_dir>/verify/ — a
    better default than this convention, so it is deliberately NOT converted."""
    src = (REPO / "src" / "rsforge" / "splat" / "verify_cli.py").read_text()
    assert "verify/" in src
    assert "resolve_fusion_output" not in src


@pytest.mark.parametrize("tool", sorted(FUSION_CLIS))
def test_every_tool_declares_its_default_in_help(tool):
    rel, sub = FUSION_CLIS[tool]
    src = (REPO / rel).read_text()
    assert f"fusion/{sub}/" in src, f"{tool} help does not state where it writes"


def test_fuse_annotate_writes_to_the_default_when_no_out_given(tmp_path):
    """End-to-end wiring pin: no -o at all, and the output must land under the
    convention inside the capture. Runs on a COPY so no fixture is mutated."""
    from rsforge.fusion import cli_annotate

    cap = tmp_path / "series_copy"
    shutil.copytree(FIXTURE, cap)

    argv = sys.argv
    sys.argv = ["fuse-annotate", str(cap), "--limit", "1", "--no-image"]
    try:
        cli_annotate.main()
    finally:
        sys.argv = argv

    out = cap / ANALYSIS_DIRNAME / FUSION_DIRNAME / "annotate"
    assert out.is_dir(), f"nothing written to {out}"
    assert list(out.rglob("*.json")), "no annotation JSON under the default path"
