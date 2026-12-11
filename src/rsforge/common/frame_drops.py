"""Accounting for frames a lane could not process (Lane Doctrine §5, fail loud).

WHY THIS EXISTS. On 2026-08-10 an ``rsforge run-all`` over a 27,913-frame
SceneCapture capture hit ``libpng error: IDAT: CRC error`` twice. ``cv2.imread``
returned ``None`` for one frame; the lane filtered that ``None`` out of its
stats list, skipped it in the temporal-diff pass, wrote a ``frame_statistics.csv``
one row short and a ``temporal_diff/`` two frames short, exited 0, and the run
manifest recorded ``"ok": true``. Nothing named the frame. The cause turned out
to be single-bit corruption in the reading host's NFS page cache (the capture on
disk was byte-perfect), but the reason it cost four days to find is that the
lane swallowed the symptom.

IT HAPPENED AGAIN on 2026-08-25, same fault, same kind of file: fuse-annotate's
overlay source ``043315.png`` on the series2 capture read as corrupt on
one host across four reads, was shown poisoned by an evict-and-re-read
(different hash; the on-disk file had valid CRCs and inflated completely), and
rendered untouched on another host the next day. Found in about a day because
the first incident was written down here. One incident is bad luck; two on the
same host is a property of that environment, and every ``RECOVERED`` line this
module prints is evidence against the reading host, never against the capture
(the 2026-08-25 register and its review, §2.C I3).

The rule this module encodes: **a frame that fails to yield its output is
counted, named, recorded, and makes the lane exit non-zero.** A silently short
output stream is indistinguishable from a complete one, and every downstream
consumer — manifests, fusion joins, run-all's ``ok`` flag — inherits that lie.

Two stages are tracked separately because they fail for different reasons:
  * ``STAGE_READ``   — the source frame could not be decoded (corrupt file,
    unreadable media, a bit flip between the disk and this process).
  * ``STAGE_RENDER`` — the source read fine but the lane could not produce its
    output artifact for that frame.

Retry policy: :func:`read_with_retry` re-reads once after dropping the file from
the OS page cache. That recovers exactly the failure this module was written for
— a poisoned cache page over a correct on-disk file — and it reports every
recovery rather than hiding it, because a recovered read is still evidence of a
faulty host.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TypeVar, Union

T = TypeVar("T")

#: Exit status for a lane that ran to completion but dropped frames. Deliberately
#: 1 (not a bespoke code): run-all only distinguishes zero from non-zero, and an
#: exit code nobody reads is a rule with no consumer.
EXIT_DROPPED_FRAMES = 1

STAGE_READ = "read"
STAGE_RENDER = "render"

#: Console listing cap. The JSON record keeps every dropped frame; a run with
#: thousands of them should not bury the rest of the log.
MAX_CONSOLE_LISTED = 20


class FrameDecodeError(RuntimeError):
    """A frame file EXISTS but could not be decoded.

    Distinct from absence on purpose (ABSENT != WRONG): discovery legitimately
    skips a frame with no file, but a file that is present and undecodable is a
    fault, and a lane that treats the two the same reports a corrupt capture as
    a slightly shorter one. Carries ``.path`` so a handler can record the file
    without re-parsing the message.

    Parameters
    ----------
    message : str
        The error message.
    path : Union[str, Path]
        The file that would not decode, kept as ``.path`` (a str). Default
        ``""``.
    """

    def __init__(self, message: str, path: Union[str, Path] = ""):
        super().__init__(message)
        self.path = str(path)


def drop_page_cache(path: Union[str, Path]) -> bool:
    """Evict ``path`` from the OS page cache, best effort.

    ``posix_fadvise(POSIX_FADV_DONTNEED)`` invalidates the file's clean pages, so
    the next read goes back to the filesystem instead of returning the same
    cached bytes. This is what makes a retry meaningful: a plain re-read of a
    poisoned cache page returns the identical corrupt bytes and looks like
    persistent on-disk damage. False on platforms without posix_fadvise (it is
    an optimization, never a correctness requirement).

    Parameters
    ----------
    path : Union[str, Path]
        The file to evict.

    Returns
    -------
    bool
        True if the hint took; False when the file cannot be opened or the
        platform has no ``posix_fadvise``.
    """
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
        return True
    except (AttributeError, OSError):
        return False
    finally:
        os.close(fd)


def read_with_retry(loader: Callable[[Path], Optional[T]],
                    path: Union[str, Path],
                    retries: int = 1,
                    announce: bool = True) -> Optional[T]:
    """Call ``loader(path)``, retrying after a page-cache eviction while it returns None.

    Runs inside worker processes, so a recovery is announced by printing rather
    than by return value — stdout is what run-all tees into ``run_log.txt``. A
    recovered frame is NOT a drop (no data is lost) but it IS reported: silently
    absorbing it would re-hide the host fault that made the retry necessary.

    Parameters
    ----------
    loader : Callable[[Path], Optional[T]]
        One read attempt; returns None when the read failed (it must not
        raise for a failure it wants retried).
    path : Union[str, Path]
        The file to read; passed to ``loader`` as a ``Path``.
    retries : int
        Retries after the first attempt, each after an eviction. Default 1;
        a negative value means none.
    announce : bool
        Print a ``RECOVERED`` line when a retry succeeds. Default True.

    Returns
    -------
    T or None
        The first non-None ``loader`` result, or None when every attempt
        failed.
    """
    path = Path(path)
    result = loader(path)
    if result is not None:
        return result
    for attempt in range(1, max(0, retries) + 1):
        drop_page_cache(path)
        result = loader(path)
        if result is not None:
            if announce:
                print(f"  RECOVERED {path} on retry {attempt} after a page-cache "
                      f"evict -- the first read failed; suspect the reading host, "
                      f"not the file")
            return result
    return None


def guarded_item(fn: Callable[..., Optional[dict]], *args: Any,
                 identity: dict, **kwargs: Any) -> dict:
    """Run ONE work item under ADR 0007's per-item policy, in ONE place.

    ADR 0007: a per-item failure is caught, recorded, and reported — never
    retried, never allowed to abort the other 27,912 frames. Every lane used to
    write that sentence twice: once in its parallel worker (which caught
    ``Exception``) and once in its sequential loop (which caught
    ``FrameDecodeError`` with the metadata read sitting ABOVE it — or caught
    nothing at all). Two spellings of one rule is two behaviours, and which one
    a run got depended on the core count ``resolve_workers`` happened to pick.
    Both paths of every lane now call this, so they cannot drift.

    Returns ``{**identity, **fn's dict result}`` on success and
    ``{**identity, "success": False, "error": str(e), "error_path": p}`` on any
    exception, where ``p`` is a :class:`FrameDecodeError`'s ``.path``, an
    ``OSError``'s ``.filename`` (so an ABSENT file names itself too), and ``""``
    for anything else -- so the caller's ledger can name the source FILE, not
    just the message. When the failure is not a decode, the item's own
    ``identity`` is what names the artifact that is now missing (lanes put an
    ``output_path`` there).

    On success the result carries the identity keys and the payload's own keys
    and NOTHING else — so a payload whose keys already cover its identity comes
    back with exactly its own content. That is load-bearing for flow, which
    writes each frame's dict straight into ``_summary.json``: an added key would
    move its golden.

    A payload that returns a non-dict raises :class:`TypeError` rather than
    passing: ``None`` would otherwise merge to a bare identity and read as a
    SILENT success, which is the 2026-08-10 shape this module exists to close.

    Parameters
    ----------
    fn : Callable[..., Optional[dict]]
        The payload: one item's work, returning a dict or raising.
    *args : Any
        Positional arguments for ``fn``.
    identity : dict
        Keys that name the item (``frame``, often ``output_path``), put first
        in either result.
    **kwargs : Any
        Keyword arguments for ``fn``.

    Returns
    -------
    dict
        The success or failure shape described above.

    Raises
    ------
    TypeError
        If ``fn`` returns something other than a dict (``None`` included).
    """
    try:
        result = fn(*args, **kwargs)
    except Exception as e:      # ADR 0007: report the item, do not retry it
        path = _error_path(e)
        return {**identity, "success": False, "error": str(e), "error_path": path}
    if not isinstance(result, dict):
        raise TypeError(f"payload returned {result!r}; return a dict or raise")
    return {**identity, **result}


def _error_path(exc: Exception) -> str:
    """Return the FILE an exception is about, or ``""`` when it is about no file.

    Two carriers, because the two failures this module exists for arrive
    differently: :class:`FrameDecodeError` puts it in ``.path`` (present but
    undecodable), and any ``OSError`` -- ``FileNotFoundError`` above all -- puts
    it in ``.filename``, which is set only when the raiser used the errno form.
    Without this an absent file's drop carried the MESSAGE in the ledger's path
    column, which reads like a path and is not one.
    """
    if isinstance(exc, FrameDecodeError):
        return exc.path
    return getattr(exc, "filename", "") or ""


@dataclass
class DropLedger:
    """Frames a lane could not process, with the stage each failed at.

    Empty is the normal case and costs one integer in ``_summary.json``; the
    per-frame list appears only when something actually dropped.

    Attributes
    ----------
    drops : list[tuple[int, str, str]]
        ``(frame, stage, path)`` per drop, in the order recorded.
    """

    drops: list[tuple[int, str, str]] = field(default_factory=list)
    #: Frame numbers already recorded, for :meth:`record_unique`. Derived state,
    #: so it is rebuilt from ``drops`` on construction and excluded from equality.
    _seen: set = field(default_factory=set, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Rebuild the seen-frame set from ``drops``."""
        self._seen = {f for f, _, _ in self.drops}

    def record(self, frame: int, path: Union[str, Path],
               stage: str = STAGE_READ) -> None:
        """Note that ``frame`` produced no output, and why.

        Parameters
        ----------
        frame : int
            The frame number.
        path : Union[str, Path]
            The file the drop names: the source that would not decode, or the
            output that was not written.
        stage : str
            ``STAGE_READ`` or ``STAGE_RENDER``. Default ``STAGE_READ``.
        """
        self.drops.append((int(frame), str(stage), str(path)))
        self._seen.add(int(frame))

    def record_unique(self, frame: int, path: Union[str, Path],
                      stage: str = STAGE_READ) -> bool:
        """Call :meth:`record` unless this frame is already here.

        WHY THIS EXISTS. Every pass that parallelizes over contiguous BLOCKS
        reads its look-back frame twice — once as the tail of the block that owns
        it, once as the next block's read-ahead — so a single bad file is
        reported by two workers and must be counted once. A frame can also fail
        in a lane's second pass after decoding fine in its first (a transient
        read fault), which is a genuine second report of the same frame. Both
        arrive here.

        Before 2026-08-13 all three call sites carried their own
        ``already = set(ledger.frames)`` loop (scenecapture's temporal diff, dvs's
        ghost trail, dvs's batch/ghost merge). Three copies of a rule is three
        chances to get it wrong, and the project's own doctrine is that a second
        implementation destroys the cross-check rather than confirming it.

        First report wins: the stage and path kept are the ones recorded first,
        which — because results arrive in submission order — is the earliest
        block, matching what the sequential pass would have written.

        Parameters
        ----------
        frame : int
            The frame number.
        path : Union[str, Path]
            The file the drop names.
        stage : str
            ``STAGE_READ`` or ``STAGE_RENDER``. Default ``STAGE_READ``.

        Returns
        -------
        bool
            True if recorded; False when the frame was already in the ledger.
        """
        if int(frame) in self._seen:
            return False
        self.record(frame, path, stage)
        return True

    def merge(self, other: "DropLedger") -> int:
        """Fold ``other`` in, at most one drop per frame.

        For a lane whose passes keep separate ledgers (dvs: the batch pass and
        the ghost pass each read every file), where a frame failing in both is
        one dropped frame, not two.

        Parameters
        ----------
        other : "DropLedger"
            The ledger to fold in; it is not changed.

        Returns
        -------
        int
            The number of drops added.
        """
        return sum(self.record_unique(f, p, s) for f, s, p in other.drops)

    def record_none_results(self, work: Sequence[tuple], results: Sequence,
                            stage: str = STAGE_READ) -> None:
        """Record one drop per ``None``/falsey result, paired positionally with ``work``.

        ``work`` items are ``(path, frame_number)`` or ``(frame_number, path)`` —
        both orders occur across lanes, so the int is taken as the frame number
        and the other element as the path. Requires ``run_parallel`` results in
        submission order; they are (see :func:`rsforge.common.parallel.run_parallel`),
        and that ordering is precisely what lets a ``None`` be traced back to the
        frame that produced it.

        Parameters
        ----------
        work : Sequence[tuple]
            The work items, in submission order.
        results : Sequence
            Their results, in the same order.
        stage : str
            The stage every drop is recorded at. Default ``STAGE_READ``.

        Raises
        ------
        ValueError
            If ``work`` and ``results`` differ in length.
        """
        if len(work) != len(results):
            raise ValueError(
                f"work/results length mismatch ({len(work)} vs {len(results)}) -- "
                "results must be in submission order to attribute a failure")
        for item, result in zip(work, results):
            if result is not None and result is not False:
                continue
            frame, path = _frame_and_path(item)
            self.record(frame, path, stage)

    def record_item_failures(self, results: Sequence[dict],
                             stage: str = STAGE_RENDER) -> int:
        """Record one drop per failed :func:`guarded_item` result.

        ``record_unique``, and read-stage drops must already be in this ledger
        when it is called: a frame whose source raster will not decode fails its
        render too, and it is named ONCE — at read, where the fault actually is.
        A stage that fails per (instance, frame) therefore also lands as one
        drop per FRAME.

        THE PATH NAMES THE FILE THAT IS MISSING. ``error_path`` first (a decode
        failure blames the source file it could not read), then the item's own
        ``output_path`` (anything else blames the artifact it was writing), then
        the message. A lane must therefore guard each output SEPARATELY: naming
        one path for a three-output item recorded a failed instance overlay as
        the class overlay — a file that exists on disk, which is worse than no
        path at all.

        Parameters
        ----------
        results : Sequence[dict]
            :func:`guarded_item` results; those without ``success: False`` are
            skipped.
        stage : str
            The stage every drop is recorded at. Default ``STAGE_RENDER``.

        Returns
        -------
        int
            The number of drops added.
        """
        added = 0
        for result in results:
            if result.get("success", True):
                continue
            frame = int(result.get("frame", -1))
            path = (result.get("error_path")
                    or result.get("output_path")
                    or result.get("error", ""))
            added += self.record_unique(frame, path, stage)
        return added

    def __len__(self) -> int:
        """Return the number of drops recorded.

        Returns
        -------
        int
            ``len(drops)``.
        """
        return len(self.drops)

    def __bool__(self) -> bool:
        """Tell whether anything dropped.

        Returns
        -------
        bool
            True when at least one drop is recorded.
        """
        return bool(self.drops)

    @property
    def count(self) -> int:
        """The number of drops recorded, one per (frame, stage, path) entry."""
        return len(self.drops)

    def count_at(self, stage: str) -> int:
        """Count the drops recorded at one stage.

        Parameters
        ----------
        stage : str
            ``STAGE_READ`` or ``STAGE_RENDER``.

        Returns
        -------
        int
            The number of drops at ``stage``.
        """
        return sum(1 for _, s, _ in self.drops if s == stage)

    @property
    def frames(self) -> list[int]:
        """Dropped frame numbers, sorted and de-duplicated across stages."""
        return sorted({f for f, _, _ in self.drops})

    def as_summary(self) -> dict:
        """Return the ``_summary.json`` fragment.

        Returns
        -------
        dict
            ``frames_dropped`` (always), and ``dropped_frames`` -- a list of
            ``{"frame", "stage", "path"}`` sorted by (frame, stage, path) -- only when
            something dropped.
        """
        out: dict = {"frames_dropped": self.count}
        if self.drops:
            out["dropped_frames"] = [
                {"frame": f, "stage": s, "path": p}
                for f, s, p in sorted(self.drops)
            ]
        return out

    def report(self, total: int, printer: Callable[[str], None] = print,
               consequence: str = "") -> None:
        """Print the drop report. Silent when nothing dropped.

        Never gated on ``--quiet``: quiet suppresses progress, not the fact that
        the output is incomplete.

        Parameters
        ----------
        total : int
            The frame count the lane set out to process, for "N of total".
        printer : Callable[[str], None]
            Receives each line. Default ``print``.
        consequence : str
            An extra line saying what the drops mean for this lane's output.
            Default ``""``, none.
        """
        if not self.drops:
            return
        n_read = self.count_at(STAGE_READ)
        n_render = self.count_at(STAGE_RENDER)
        parts = []
        if n_read:
            parts.append(f"{n_read} unreadable")
        if n_render:
            parts.append(f"{n_render} failed to render")
        printer(f"  DROPPED {self.count} of {total} frames ({', '.join(parts)}):")
        for frame, stage, path in sorted(self.drops)[:MAX_CONSOLE_LISTED]:
            printer(f"    frame {frame:06d}  {stage:<6} {path}")
        if self.count > MAX_CONSOLE_LISTED:
            printer(f"    ... and {self.count - MAX_CONSOLE_LISTED} more "
                    f"(full list in _summary.json)")
        if consequence:
            printer(f"  {consequence}")
        printer("  Lane exits non-zero: its output is INCOMPLETE, not merely smaller.")


def _frame_and_path(item) -> tuple[int, str]:
    """Pull ``(frame_number, path)`` out of a lane's work tuple, order-agnostically."""
    if not isinstance(item, (tuple, list)):
        return -1, str(item)
    frame, path = -1, ""
    for element in item:
        if isinstance(element, bool):
            continue
        if isinstance(element, int) and frame < 0:
            frame = element
        elif isinstance(element, (str, Path)) and not path:
            path = str(element)
    return frame, path
