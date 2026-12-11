"""Data loading, frame discovery, and flow computation."""
import numpy as np
import os
import struct
from glob import glob

from rsforge.common import load_frame_metadata
from rsforge.common.capture_reader import capture_window
from rsforge.common.discovery import discover_frames as _discover_frames
from rsforge.common.frame_drops import guarded_item


def discover_frames(sensor_dir: str, flow_dir: str = "raw") -> list[int]:
    """List the frame numbers that have a flow file (``.exr`` or ``.flo``).

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    flow_dir : str
        Its flow subfolder. Default ``raw``.

    Returns
    -------
    list[int]
        The frame numbers, sorted (see
        :func:`~rsforge.common.discovery.discover_frames`).
    """
    return _discover_frames(sensor_dir, flow_dir, extensions=("exr", "flo"))


def detect_flow_format(sensor_dir: str, flow_dir: str = "raw") -> str | None:
    """Detect the flow folder's file format from what it holds.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    flow_dir : str
        Its flow subfolder. Default ``raw``.

    Returns
    -------
    str or None
        ``"exr"`` if any ``.exr`` file is there, else ``"flo"`` if any ``.flo``
        file is, else None (also when the folder is absent).
    """
    d = os.path.join(sensor_dir, flow_dir)
    if not os.path.isdir(d):
        return None
    if glob(os.path.join(d, "*.exr")):
        return "exr"
    if glob(os.path.join(d, "*.flo")):
        return "flo"
    return None


def read_flow_exr(path: str) -> np.ndarray | None:
    """Read a flow EXR's R and G channels as (dx, dy).

    With OpenEXR any failure gives None, and there is no retry. Without it,
    the file goes through :func:`~rsforge.common.capture_reader.read_image`
    (OpenCV, one evict-and-retry), whose errors propagate.

    Parameters
    ----------
    path : str
        The EXR file.

    Returns
    -------
    np.ndarray or None
        (H, W, 2) float32: dx, dy, signed pixel displacement (capture-input
        contract, optical flow); or None.

    Raises
    ------
    FileNotFoundError
        Without OpenEXR, if the file is absent.
    FrameDecodeError
        Without OpenEXR, if OpenCV cannot decode it.
    """  # noqa: DOC502 -- both propagate from read_image
    try:
        import OpenEXR
        import Imath
        exr = OpenEXR.InputFile(path)
        dw = exr.header()['dataWindow']
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        ft = Imath.PixelType(Imath.PixelType.FLOAT)
        dx = np.frombuffer(exr.channel('R', ft), np.float32).reshape(h, w)
        dy = np.frombuffer(exr.channel('G', ft), np.float32).reshape(h, w)
        return np.stack([dx, dy], axis=-1)
    except ImportError:
        # No OpenEXR: cv2 decodes some EXRs. This read was the one flow branch
        # with no evict-and-retry behind it, so it goes through the shared
        # primitive; a FrameDecodeError propagates to `analyze_frame_item`'s
        # guard, which records the frame naming the FILE. Returning None here
        # would name nothing (`load_flow` cannot tell absent from undecodable).
        try:
            import cv2
            from rsforge.common.capture_reader import read_image
        except ImportError:
            return None
        img = read_image(path, cv2.IMREAD_UNCHANGED)
        try:
            return np.stack([img[:, :, 2], img[:, :, 1]], axis=-1)
        except Exception:
            return None
    except Exception:
        return None


def read_flow_flo(path: str) -> np.ndarray | None:
    """Read a Middlebury ``.flo`` file.

    Parameters
    ----------
    path : str
        The ``.flo`` file.

    Returns
    -------
    np.ndarray or None
        (H, W, 2) float32 (dx, dy), in native byte order; None when the magic
        number is wrong or the file cannot be read or reshaped.
    """
    try:
        with open(path, 'rb') as f:
            magic = struct.unpack('f', f.read(4))[0]
            if abs(magic - 202021.25) > 1e-3:
                return None
            w = struct.unpack('i', f.read(4))[0]
            h = struct.unpack('i', f.read(4))[0]
            return np.frombuffer(f.read(), np.float32).reshape(h, w, 2)
    except Exception:
        return None


def load_flow(sensor_dir: str, frame: int, flow_dir: str = "raw",
              fmt: str | None = None) -> np.ndarray | None:
    """Load one frame's flow field.

    Tries ``<frame:06d>.<fmt>`` first, then ``.exr`` and ``.flo`` in turn.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frame : int
        The frame number.
    flow_dir : str
        The flow subfolder. Default ``raw``.
    fmt : str | None
        ``"exr"`` or ``"flo"``; None (the default) detects it with
        :func:`detect_flow_format`.

    Returns
    -------
    np.ndarray or None
        (H, W, 2) float32 (dx, dy) in px; None when no file exists or the
        reader returns None.

    Raises
    ------
    FrameDecodeError
        From :func:`read_flow_exr` without OpenEXR.
    """  # noqa: DOC502 -- propagates from read_flow_exr
    base = os.path.join(sensor_dir, flow_dir)
    if fmt is None:
        fmt = detect_flow_format(sensor_dir, flow_dir)
    readers = {"exr": read_flow_exr, "flo": read_flow_flo}
    if fmt in readers:
        path = os.path.join(base, f"{frame:06d}.{fmt}")
        if os.path.exists(path):
            return readers[fmt](path)
    for ext, reader in readers.items():
        path = os.path.join(base, f"{frame:06d}.{ext}")
        if os.path.exists(path):
            return reader(path)
    return None


def compute_flow_stats(flow: np.ndarray) -> dict:
    """Compute the magnitude and direction statistics of one flow field.

    Not NaN-aware: one NaN makes every magnitude statistic and the mean of
    its component NaN; ``zero_fraction`` counts that pixel as moving.

    Parameters
    ----------
    flow : np.ndarray
        (H, W, 2) dx, dy in px.

    Returns
    -------
    dict
        Python floats: ``mean_magnitude``, ``max_magnitude``, ``median_magnitude``,
        ``std_magnitude``, ``p95_magnitude``, ``p99_magnitude`` (px),
        ``mean_dx``, ``mean_dy`` (px, signed) and ``zero_fraction`` (the
        share of pixels moving less than 0.1 px).
    """
    dx, dy = flow[:, :, 0], flow[:, :, 1]
    magnitude = np.sqrt(dx ** 2 + dy ** 2)

    return {
        "mean_magnitude": float(np.mean(magnitude)),
        "max_magnitude": float(np.max(magnitude)),
        "median_magnitude": float(np.median(magnitude)),
        "std_magnitude": float(np.std(magnitude)),
        "mean_dx": float(np.mean(dx)),
        "mean_dy": float(np.mean(dy)),
        "p95_magnitude": float(np.percentile(magnitude, 95)),
        "p99_magnitude": float(np.percentile(magnitude, 99)),
        # "Effectively static" pixels (< 0.1 px): a perceptual/motion threshold —
        # displacement below ~0.1 px is below sub-pixel resolution and reads as
        # no motion. Distinct from the histogram's 0.01 px "numerically zero"
        # threshold (flow#7) — different questions: "is this pixel moving?" vs
        # "is this value exactly zero?". Both are intentional; do not unify.
        "zero_fraction": float(np.mean(magnitude < 0.1)),
    }


def analyze_frame(sensor_dir: str, frame: int, flow_dir: str = "raw",
                  fmt: str | None = None) -> dict | None:
    """Compute one frame's statistics and time.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frame : int
        The frame number.
    flow_dir : str
        The flow subfolder. Default ``raw``.
    fmt : str | None
        As for :func:`load_flow`.

    Returns
    -------
    dict or None
        ``frame``, ``image_size`` ``[w, h]``, ``timestamp`` and the
        :func:`compute_flow_stats` keys; None when the flow does not load.
        ``timestamp`` is in seconds, read through
        :func:`~rsforge.common.capture_reader.capture_window`: the
        metadata's ``capture_end_ns`` (the render instant, RS ADR-0034); for
        a capture written before ADR-0034, the instant that reader converts
        the old timing to, the frame START; only when the record carries
        neither form, the first of the legacy ``timestamp`` /
        ``timestamp_s`` / ``time`` keys; else None.

    Raises
    ------
    FrameDecodeError
        If the flow file (without OpenEXR) or the metadata JSON will not
        decode.
    CaptureTimeError
        If the metadata's capture-time fields are present but unusable
        (from :func:`~rsforge.common.capture_reader.capture_window`). The
        lane's collectors contain it per frame; the CLI's ``--frame`` path
        calls this function unguarded, so there it aborts with a traceback.
    """  # noqa: DOC502 -- propagates from load_flow / load_frame_metadata / capture_window
    flow = load_flow(sensor_dir, frame, flow_dir, fmt)
    if flow is None:
        return None

    stats = compute_flow_stats(flow)
    h, w = flow.shape[:2]

    meta = load_frame_metadata(sensor_dir, frame)
    timestamp = None
    if meta:
        win = capture_window(meta, source=sensor_dir)
        if win is not None:
            timestamp = win[1] * 1e-9   # capture_end_ns (render instant), s
        else:
            for key in ["timestamp", "timestamp_s", "time"]:
                if key in meta:
                    timestamp = float(meta[key])
                    break

    return {"frame": frame, "image_size": [w, h], "timestamp": timestamp, **stats}


def compute_temporal_diffs(frame_stats: list[dict]) -> list[dict]:
    """Frame-to-frame mean-magnitude change between truly-adjacent frames.

    A diff is only emitted when two surviving frames are consecutive in frame
    number (``frame[i] - frame[i-1] == 1``). Gapped pairs are skipped so a hole
    in the sequence (dropped/filtered frames) is NOT misreported as a single
    frame-to-frame change (flow#8). On a fully-consecutive sequence every
    adjacent pair has delta 1, so this is a no-op vs. the old gap-blind logic.

    Parameters
    ----------
    frame_stats : list[dict]
        Per-frame results of :func:`analyze_frame`, sorted by frame.

    Returns
    -------
    list[dict]
        ``{"frame", "magnitude_change"}`` per adjacent pair: the later frame
        and the absolute change in mean magnitude, px.
    """
    temporal_diffs = []
    for i in range(1, len(frame_stats)):
        delta = frame_stats[i]["frame"] - frame_stats[i - 1]["frame"]
        if delta != 1:
            continue  # gap — adjacent list entries are not adjacent frames
        diff = abs(frame_stats[i]["mean_magnitude"] - frame_stats[i - 1]["mean_magnitude"])
        temporal_diffs.append({
            "frame": frame_stats[i]["frame"],
            "magnitude_change": diff,
        })
    return temporal_diffs


def assemble_sequence_result(frames: list[int], frame_stats: list[dict],
                             fmt: str | None, flow_dir: str,
                             sensor_dir: str,
                             frame_errors: list | None = None) -> dict:
    """Build the sequence result dict from per-frame stats.

    Single source of truth shared by ``collect_sequence_data`` (sequential) and
    ``parallel.collect_sequence_parallel`` (parallel), so the temporal-diff and
    result-assembly logic can never drift between the two paths (flow#2).
    ``frame_stats`` must be sorted by frame number.

    ``frame_errors`` is ``[(frame, path, message)]`` for frames that produced no
    stats. Both collectors used to discard these ("drop errors"), which is
    exactly how a corrupt frame leaves no trace but a shorter list.

    Parameters
    ----------
    frames : list[int]
        Every frame that was attempted.
    frame_stats : list[dict]
        The per-frame results that succeeded, sorted by frame.
    fmt : str | None
        The detected flow format.
    flow_dir : str
        The flow subfolder.
    sensor_dir : str
        The flow sensor folder.
    frame_errors : list | None
        ``(frame, path, message)`` per failed frame. Default None, none.

    Returns
    -------
    dict
        ``frames``, ``frame_stats``, ``timestamps`` (frame -> s, only frames
        that have one), ``image_size`` (the first frame's ``[w, h]`` or
        None), ``flow_format``, ``flow_dir``, ``sensor_dir``,
        ``temporal_diffs`` (:func:`compute_temporal_diffs`) and
        ``frame_errors``.
    """
    timestamps = {s["frame"]: s["timestamp"] for s in frame_stats
                  if s.get("timestamp") is not None}
    image_size = next((s["image_size"] for s in frame_stats if s.get("image_size")), None)

    return {
        "frames": frames,
        "frame_stats": frame_stats,
        "timestamps": timestamps,
        "image_size": image_size,
        "flow_format": fmt,
        "flow_dir": flow_dir,
        "sensor_dir": sensor_dir,
        "temporal_diffs": compute_temporal_diffs(frame_stats),
        "frame_errors": list(frame_errors or ()),
    }


def _analyze_frame_or_error(sensor_dir: str, frame: int, flow_dir: str,
                            fmt: str | None) -> dict:
    """Analyze a frame, turning a flow that will not load into an error result.

    A flow file that will not load takes the SAME shape a raised exception
    does — one message, where the two paths used to disagree ("load_failed" in
    the worker, "flow frame did not load" in the loop).
    """
    result = analyze_frame(sensor_dir, frame, flow_dir, fmt)
    if result is None:
        return {"success": False, "error": "flow frame did not load",
                "error_path": ""}
    return result


def analyze_frame_item(sensor_dir: str, frame: int, flow_dir: str,
                       fmt: str | None) -> dict:
    """One frame's stats under the shared per-item guard (ADR 0007).

    Called by BOTH ``collect_sequence_data`` (sequential) and ``parallel``'s
    worker, so neither can drift on what it catches. That includes the metadata
    read inside :func:`analyze_frame`: until 2026-08-25 the sequential collector
    had no ``try`` at all, so a metadata file that would not decode aborted the
    lane before it wrote a manifest, a summary or a drop report — while the
    worker turned the same file into a recorded frame error.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frame : int
        The frame number.
    flow_dir : str
        The flow subfolder.
    fmt : str | None
        As for :func:`load_flow`.

    Returns
    -------
    dict
        :func:`analyze_frame`'s dict, or a failure dict (``success`` False,
        ``error``, ``error_path``, ``frame``) from
        :func:`~rsforge.common.frame_drops.guarded_item`.
    """
    return guarded_item(_analyze_frame_or_error, sensor_dir, frame, flow_dir,
                        fmt, identity={"frame": frame})


def split_frame_results(raw: list[dict]) -> tuple[list[dict], list[tuple]]:
    """Split guarded per-frame results into stats and ``(frame, path, message)``.

    Shared by both collectors. The path is the file a ``FrameDecodeError`` named,
    so the lane's ledger can print the FILE rather than only the message.

    Parameters
    ----------
    raw : list[dict]
        Results of :func:`analyze_frame_item`.

    Returns
    -------
    tuple[list[dict], list[tuple]]
        The results without an ``error`` key, and ``(frame, path, message)``
        for those with one (frame -1 and path ``""`` when absent).
    """
    frame_stats = [r for r in raw if "error" not in r]
    frame_errors = [(r.get("frame", -1), r.get("error_path", ""), r["error"])
                    for r in raw if "error" in r]
    return frame_stats, frame_errors


def collect_sequence_data(sensor_dir: str, frames: list[int],
                          flow_dir: str = "raw") -> dict:
    """Collect every frame's statistics, sequentially.

    Each frame runs under the per-item guard, so a frame that fails is
    carried in ``frame_errors``, not raised.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frames : list[int]
        The frames to analyze.
    flow_dir : str
        The flow subfolder. Default ``raw``.

    Returns
    -------
    dict
        The sequence result of :func:`assemble_sequence_result`.
    """
    fmt = detect_flow_format(sensor_dir, flow_dir)
    raw = [analyze_frame_item(sensor_dir, f, flow_dir, fmt) for f in frames]
    frame_stats, frame_errors = split_frame_results(raw)

    return assemble_sequence_result(frames, frame_stats, fmt, flow_dir,
                                    sensor_dir, frame_errors)
