"""Where a fusion tool writes when the caller does not say — one convention.

``run-all`` has always defaulted to ``<capture_dir>/analysis_output`` with one
subdirectory per lane, while every fusion CLI required ``-o``. That asymmetry
made the fusion tools feel like a different product and left their outputs
scattered wherever the caller happened to be standing.

The convention::

    <session_dir>/analysis_output/fusion/<tool>

Same root as ``run-all``, so one capture has ONE analysis tree. Namespaced under
``fusion/`` because ADR 0003 already separates lanes from fusion in the
dependency graph, and the filesystem should not contradict it — it also keeps a
future lane named ``annotate`` from colliding with the fusion product of the same
name.

This is deliberately the convention ``run-all``'s deferred fusion phase (ADR 0003
d.8) will adopt, decided once here rather than re-litigated when that phase lands.

Not every tool belongs here: ``splat-verify`` is rooted at a splat EXPORT
directory rather than a capture session, and already defaults to
``<export_dir>/verify/`` — a better default than this one, so it keeps it.
"""
from __future__ import annotations

import os
from typing import Optional, Union

#: Subdirectory of the capture that holds all analysis output. Matches
#: ``run_all_analysis``'s default; kept as a constant so the two cannot drift.
ANALYSIS_DIRNAME = "analysis_output"

#: Namespace separating fusion products from the per-sensor lane directories
#: that ``run-all`` writes as siblings.
FUSION_DIRNAME = "fusion"


def default_fusion_output(session_dir: Union[str, os.PathLike], tool: str) -> str:
    """Return ``<session_dir>/analysis_output/fusion/<tool>`` as an absolute path.

    Parameters
    ----------
    session_dir : Union[str, os.PathLike]
        The capture session directory.
    tool : str
        The command name without its ``fuse-`` prefix and with dashes as
        underscores (``fuse-cam-cam`` -> ``cam_cam``); the ``splat-`` family
        keeps its prefix because the name reads as a family, not a namespace.

    Returns
    -------
    str
        The absolute output directory (not created).
    """
    return os.path.join(os.path.abspath(os.fspath(session_dir)),
                        ANALYSIS_DIRNAME, FUSION_DIRNAME, tool)


def resolve_fusion_output(out: Optional[str], session_dir: Union[str, os.PathLike],
                          tool: str) -> str:
    """Return ``out`` when the caller named one, else the convention above.

    An explicitly named destination is honoured as given (only made absolute) —
    the default exists to remove a required flag, never to override an intent
    the caller expressed.

    Parameters
    ----------
    out : Optional[str]
        The caller's ``-o``; None or ``""`` when not given.
    session_dir : Union[str, os.PathLike]
        The capture session directory, for the default.
    tool : str
        The tool's directory name, as in :func:`default_fusion_output`.

    Returns
    -------
    str
        The absolute output directory (not created).
    """
    return os.path.abspath(out) if out else default_fusion_output(session_dir, tool)
