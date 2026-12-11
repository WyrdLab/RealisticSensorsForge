"""Parallel processing utilities."""
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Callable, Optional, Sequence, TypeVar

# Windows waits on worker processes with WaitForMultipleObjects, which holds at
# most 64 handles; CPython keeps 3 for its own bookkeeping, so
# ProcessPoolExecutor raises ValueError above 61 workers rather than losing
# sight of the extras. First hit 2026-08-17: a 128-thread Windows box turned
# the cpu_count() // 2 default into 64 and all three run-all lanes crashed
# before analyzing a single frame.
_WINDOWS_MAX_WORKERS = 61

#: Whether :data:`_WINDOWS_MAX_WORKERS` applies. Read once, here, so a test
#: picks the platform by patching THIS name. Patching ``sys.platform`` instead
#: also steers the standard library: a test that started a real pool under a
#: patched "linux" made multiprocessing take its POSIX path on Windows and fail
#: (``_posixsubprocess`` missing), and broke the next test too (found
#: 2026-11-09, the first time the suite ran on Windows).
_ON_WINDOWS = sys.platform == "win32"

#: True once this process has warned about an explicit ``-w`` above the
#: allocation (see :func:`resolve_workers`). ONE line per process, not one per
#: value: a lane resolves the count itself and then hands the RESOLVED value to
#: :func:`run_parallel`, which resolves again (depth/pipeline.py:56->66 and its
#: four siblings), so a per-value flag warned a second time about a number the
#: operator never typed. The line already names the allocation, so a second line
#: adds nothing.
#:
#: This says nothing about run-all: its lanes are subprocess CHILDREN and a
#: process-global flag cannot dedupe across them. What keeps run-all quiet is
#: that it clamps ``-w`` to ``MAX_WORKERS`` before forwarding it
#: (``run_all_analysis._cap_workers``), so the children are never over the
#: allocation in the first place.
_WARNED_OVER_ALLOCATION = False

T = TypeVar("T")
R = TypeVar("R")


class WorkerPoolDied(RuntimeError):
    """A worker died at OS level, taking the pool with it; carries the salvage.

    WHY THIS EXISTS. ``BrokenProcessPool`` is what the stdlib raises when a
    worker is killed rather than raising — an OOM kill, an external signal, a
    segfault in a C extension. It says nothing about the work: every result
    already computed is discarded with the traceback, and no caller can say
    which items finished. On 2026-08-13 that turned one dead worker into a lane
    that wrote nothing after 30.8 s and named no frame, and the three lanes that
    followed it in the same run-all had no idea anything was missing.

    A per-item failure is already handled well one layer down — the worker
    catches ``Exception``, the caller records the item in a
    :class:`~rsforge.common.frame_drops.DropLedger`, and the lane exits
    non-zero naming what it lost. A worker dying at OS level bypasses all of it,
    because there is no exception to catch inside the worker. This exception is
    the pool-level hole in that policy, closed at the only place that can see
    both the completed results and the gaps.

    It deliberately does NOT change what any existing caller DOES: an uncaught
    ``WorkerPoolDied`` still aborts the lane, exactly as ``BrokenProcessPool``
    did. What changes is that the abort now names the loss, and that a caller
    which knows how to degrade can catch this and salvage
    (``segmentation.parallel.collect_sequence_parallel`` is the first).

    The salvage is on the instance: ``.results`` (as passed), ``.missing``
    (as passed) and ``.completed``, how many items finished before the pool
    died.

    Parameters
    ----------
    results : list
        Partial results, positionally aligned with ``work_items``; ``None`` at
        every index that never completed.
    missing : list[int]
        Indices of ``work_items`` that never completed, ascending.
    label : str
        The run's progress label, named in the message.
    """

    def __init__(self, results: list, missing: list[int], label: str):
        self.results = results
        self.missing = missing
        self.completed = len(results) - len(missing)
        # The message carries a bounded sample, not the whole list: a pool that
        # dies early leaves tens of thousands of indices, and a traceback that
        # scrolls for a screen buries the two numbers that matter.
        shown = ", ".join(str(i) for i in missing[:10])
        more = f" ... and {len(missing) - 10} more" if len(missing) > 10 else ""
        super().__init__(
            f"worker pool died during {label!r}: {self.completed}/{len(results)} "
            f"items completed; {len(missing)} never ran or never returned "
            f"(indices: {shown}{more})")


def _exit_with_parent() -> None:
    """Pool-worker initializer: when the parent process is gone, say so and exit.

    WHY THIS EXISTS. A ``ProcessPoolExecutor`` worker waits on its call queue
    forever. The pool's own cleanup (the ``with`` block, ``shutdown``) runs in
    the PARENT, so a parent killed from outside never runs it, and every worker
    lives on, idle, as an orphan. Measured for every start method: on Windows
    (spawn) and on Linux under fork, spawn and forkserver, all workers were alive
    after the parent was killed. An orphan keeps the stdout pipe it inherited
    open, so ``run-all``, which reads a lane's output until EOF, waited forever
    on a lane that had already died (a consumer's report, 2026-11-09: a
    ``dvs-analysis viz --ghost`` on Windows whose parent vanished with exit
    status 1 and no message). NOTE: that kill came from outside Python, and is
    not an rsforge bug: a pool running no rsforge code, whose workers saved
    random-noise PNGs, lost its parent the same way, while the same pool saving
    flat PNGs or raw random bytes did not; and the failure came and went over
    minutes with the inputs unchanged. What killed it is unconfirmed; an
    endpoint-security tool watching for ransomware-like writes fits.

    A killed process cannot print why it died, so this line, written by each
    worker as it leaves, is the lane's own account of the death (under spawn
    and forkserver on Linux the resource tracker may add a leaked-semaphore
    warning beside it).

    The exit is immediate: a task in flight is cut off, so a killed lane can
    leave up to one partly written output per worker. Before, the orphan
    finished that task and then sat idle forever; the lane is failing either
    way, and nothing reads a dead lane's output as complete.

    The watch waits on ``multiprocessing.parent_process()``'s sentinel, with no
    polling: the parent's process handle on Windows; on POSIX a pipe that
    reaches EOF when the last holder of its write end closes. Under fork that
    is the parent AND every process the parent forks afterwards, so a later
    fork child that does not watch its parent delays this watch until it exits
    too. Pool workers do watch, so a pool unwinds last-forked-first; rsforge
    forks nothing else. ``None`` (not a multiprocessing child) leaves nothing
    to watch.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch():
        parent.join()
        try:
            print(f"  rsforge pool worker {os.getpid()}: its parent process "
                  f"{parent.pid} is gone without shutting the pool down "
                  f"(killed from outside?); exiting", file=sys.stderr,
                  flush=True)
        finally:
            # Exit even when the line cannot be written (a closed or full
            # stderr): a worker that stays alive is the defect this prevents.
            os._exit(1)

    threading.Thread(target=watch, name="rsforge-exit-with-parent",
                     daemon=True).start()


def process_pool(max_workers: int) -> ProcessPoolExecutor:
    """Return a process pool whose workers exit when the parent dies.

    Every process pool in rsforge comes from here (a test scans ``src/`` for any
    other), so a killed parent's workers exit instead of holding ``run-all``'s
    pipe open (see :func:`_exit_with_parent` for the one case that delays
    them). Use it as ``ProcessPoolExecutor`` is used, in a ``with`` block.

    Parameters
    ----------
    max_workers : int
        The worker count; resolve it with :func:`resolve_workers` first.

    Returns
    -------
    ProcessPoolExecutor
        A pool whose workers run :func:`_exit_with_parent` at start.
    """
    return ProcessPoolExecutor(max_workers=max_workers,
                               initializer=_exit_with_parent)


def split_blocks(items: Sequence[T], n_blocks: int) -> list[list[T]]:
    """Split ``items`` into at most ``n_blocks`` CONTIGUOUS, near-equal blocks.

    Contiguity is the whole point, and it is what lets a pass with a *backward*
    dependency parallelize at all. A frame that needs the state before it needs
    exactly one thing from outside its own block — the tail of the block before —
    so a worker reads that look-back once and then walks its own frames with the
    running state as a local variable. Round-robin or strided splitting would
    make every frame a boundary and the trick would buy nothing.

    Two lanes rely on this (scenecapture's temporal diff with a one-frame
    look-back, dvs's ghost trail with a decay-derived window), which is why it
    lives here: a lane may not import another lane, and a second copy is a
    cross-check destroyed.

    Parameters
    ----------
    items : Sequence[T]
        The items, in order.
    n_blocks : int
        The most blocks wanted; fewer when there are fewer items.

    Returns
    -------
    list[list[T]]
        Non-empty blocks, in order; their sizes differ by at most one (the
        larger ones first). Empty when ``items`` is.
    """
    n_blocks = max(1, min(n_blocks, len(items)))
    size, extra = divmod(len(items), n_blocks)
    blocks, i = [], 0
    for k in range(n_blocks):
        take = size + (1 if k < extra else 0)
        blocks.append(list(items[i:i + take]))
        i += take
    return [b for b in blocks if b]


def progress_milestones(interval: int) -> frozenset:
    r"""Return the early item counts to report at, before ``interval`` takes over.

    A percentage-only cadence (``n // 10``) emits a well-behaved TEN lines
    whatever the run's length, which is right for a piped log — but its first
    line cannot appear until 10% is done. On a 27,913-frame capture that is 2,791
    frames of silence, and on an 8-24 hour run it is hours; that latency, not a
    shortage of updates, is what got a lane reported as hung.

    So the fix is latency-only. These 1-2-5 marks (1, 2, 5, 10, 20, 50, ...) give
    an immediate first line and a few early confirmations, then stop at
    ``interval`` and let the percentage cadence run. Total stays around twenty
    lines for ANY n, which is the property that matters: the line is written with
    ``\r`` and ``end=""``, so an interactive terminal overwrites it in place and
    frequency is free, but ``run-all`` tees stdout into ``run_log.txt`` where
    every update is appended — a time-based cadence (say every 2 s) would put
    43,200 fragments on a single unbroken line of a 24-hour run's log.

    Deliberately NOT time-based. If per-item work is ever slow enough that the
    percentage marks are far apart in wall clock, a backoff floor composes with
    this — but that needs a real run showing the gap, not a guess.

    Parameters
    ----------
    interval : int
        The percentage cadence's step, in items.

    Returns
    -------
    frozenset
        The 1-2-5 marks below ``interval``.
    """
    marks, step = set(), 1
    while step < interval:
        for mark in (step, 2 * step, 5 * step):
            if mark < interval:
                marks.add(mark)
        step *= 10
    return frozenset(marks)


#: Threads for per-frame METADATA reads (one small JSON open per frame).
#:
#: Distinct from :func:`resolve_workers`, which sizes CPU-bound PROCESS pools
#: for rendering. These reads are pure I/O and CPython releases the GIL for the
#: duration, so concurrency pays off exactly where it hurts: a high-latency
#: mount. Measured 2026-08-21 on DrvFs (11.11 ms/open, the local analogue of an
#: NFS mount at ~1 ms/open), 444 frames: serial 4.934s -> 0.295s at 8 threads
#: (16.7x) -> 0.253s at 16 (19.5x), byte-identical maps. Flat above 16; on a
#: local SSD the reads are ~0.04 ms and threading neither helps nor hurts.
#:
#: Context: a 68,038-frame capture over NFS spent ~200s of a 222s run on
#: ~204,000 such opens at 23% CPU -- 77% of the run was waiting on the mount.
#:
#: Lives here rather than in fusion so that `common.tracked_actors` (the
#: TrackedActors reader) and `fusion.annotate_streams` share it.
READ_THREADS = 16


def progress_filter(n: int) -> Callable[[int], bool]:
    """Return ``should_report(done)`` on the bounded cadence — the rule, in one place.

    Not every long loop is a :func:`run_parallel` call. ``fuse-annotate``'s
    annotation pass is a plain ``for`` over source frames fanning out to targets,
    and it was the loop the owner actually reported as silent. Handing it the
    predicate rather than letting it re-derive one keeps a single definition of
    "when does progress print", which is the whole reason the cadence is
    trustworthy: see :func:`progress_milestones` for why it is neither pure
    percentage nor time-based.

    Parameters
    ----------
    n : int
        The total item count.

    Returns
    -------
    Callable[[int], bool]
        True for a done-count to report: every ``max(1, n // 10)`` items, the
        last item, and the early milestones.
    """
    interval = max(1, n // 10)
    early = progress_milestones(interval)

    def should_report(done: int) -> bool:
        return done % interval == 0 or done == n or done in early

    return should_report


def available_cpus() -> int:
    """Count the CPUs this process may ACTUALLY run on — the allocation, not the machine.

    ``os.cpu_count()`` reports the machine. Under a Slurm cpuset, a container or
    a ``taskset`` the process is confined to a subset of it, and sizing a pool
    off the machine oversubscribes it by the ratio between the two: on the
    arithmetic, a 16-CPU allocation of a 256-core node would spawn 128 workers
    per pool (an external report's figure, not an incident reproduced here). The
    MEASURED case is this box, 2026-08-25 — under ``taskset -c 0-1``,
    ``cpu_count`` 8 and affinity 2, the old default returned 4.

    Same defect class as :data:`_WINDOWS_MAX_WORKERS`, which capped the symptom
    on one platform. Caveat: ``sched_getaffinity`` follows cpusets, NOT a
    cgroup-v2 CPU quota — a quota-limited container still reads its full mask.
    ``os.process_cpu_count()`` would answer both but arrived in 3.13, and this
    project's floor is 3.12 (``pyproject.toml``).

    Returns
    -------
    int
        The affinity mask's size; ``os.cpu_count()`` (or 1) where the platform
        has no affinity call.
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # macOS / Windows have no affinity call
        return os.cpu_count() or 1


def resolve_workers(n_items: int, workers: Optional[int] = None) -> int:
    """Resolve a worker count.

    Default heuristic: half of :func:`available_cpus`, capped by item count.

    The auto default is deliberately NOT every core. These lanes run on the
    owner's workstation while it is being used for other things, so the default
    takes a good share of the box and leaves the rest responsive; a caller that
    wants the whole machine says so with ``-w``, which is honoured up to the item
    count and never clamped down to the heuristic. Raised from ``cpu_count // 4``
    on 2026-08-13 — a quarter left an 8-core box running two workers, which was
    the binding limit on several lanes well before their code was.

    An explicit ``workers`` above :func:`available_cpus` is still honoured — a
    named value is a contract — but it prints ONE warning line to stderr,
    because an operator who asks for more than the allocation has almost always
    read the machine's core count instead. Once per PROCESS, not once per
    resolve and not once per value: a lane resolves the count and then hands the
    RESOLVED value to :func:`run_parallel`, which resolves it again, so both a
    per-call and a per-value guard printed a second line — the second one naming
    a derived number the operator never typed. See
    :data:`_WARNED_OVER_ALLOCATION`.

    The one exception: on Windows both paths cap at :data:`_WINDOWS_MAX_WORKERS`,
    because the OS itself refuses more (see the constant's comment).

    Parameters
    ----------
    n_items : int
        The number of work items.
    workers : Optional[int]
        An explicit worker count. Default None, the heuristic.

    Returns
    -------
    int
        The worker count, >= 1 and <= ``max(1, n_items)``.
    """
    global _WARNED_OVER_ALLOCATION
    allowed = available_cpus()
    if workers is not None:
        if workers > allowed and not _WARNED_OVER_ALLOCATION:
            _WARNED_OVER_ALLOCATION = True
            print(f"  warning: -w {workers} exceeds the {allowed} CPU(s) this "
                  f"process may use", file=sys.stderr)
        resolved = max(1, min(workers, n_items))
    else:
        resolved = max(1, min(allowed // 2, n_items))
    if _ON_WINDOWS:
        resolved = min(resolved, _WINDOWS_MAX_WORKERS)
    return resolved


def run_parallel(func: Callable[[T], R],
                 work_items: Sequence[T],
                 workers: Optional[int] = None,
                 label: str = "items",
                 quiet: bool = False) -> list[R]:
    """Run a function over work items with automatic parallelism.

    Falls back to sequential execution when workers <= 1.

    Results are returned in **submission order**: ``results[i]`` is the result of
    ``work_items[i]``. This was completion order until 2026-08-10, when a frame
    that failed to decode could not be named — the caller held a list with a
    ``None`` in it and no way to say which frame produced it, so the lane dropped
    it silently (see :mod:`rsforge.common.frame_drops`). Attributing a failure to
    its input is the whole point of the guarantee; do not weaken it back.
    Completion-order progress reporting is unaffected.

    Parameters
    ----------
    func : Callable[[T], R]
        Takes a single work item and returns a result. Must be picklable
        (module-level function, not a lambda) when it runs in a pool.
    work_items : Sequence[T]
        The inputs to process.
    workers : Optional[int]
        The worker count, through :func:`resolve_workers`. Default None, auto.
    label : str
        The label in progress messages. Default ``"items"``.
    quiet : bool
        Suppress progress output. Default False.

    Returns
    -------
    list[R]
        The results, positionally aligned with ``work_items``.

    Raises
    ------
    WorkerPoolDied
        If a worker dies at OS level (``BrokenProcessPool``); it carries the
        results that did complete. An exception ``func`` raises propagates
        as-is.
    """
    n = len(work_items)
    if n == 0:
        return []

    workers = resolve_workers(n, workers)
    results = []
    report = progress_filter(n)

    if workers <= 1:
        for i, item in enumerate(work_items):
            results.append(func(item))
            if not quiet and report(i + 1):
                print(f"\r  {label}: {i + 1}/{n}", end="", flush=True)
        if not quiet and n > 0:
            print()
        return results

    results = [None] * n
    filled = [False] * n
    try:
        with process_pool(workers) as pool:
            futures = {pool.submit(func, item): i for i, item in enumerate(work_items)}
            done = 0
            for future in as_completed(futures):
                i = futures[future]
                results[i] = future.result()
                filled[i] = True
                done += 1
                if not quiet and report(done):
                    print(f"\r  {label}: {done}/{n}", end="", flush=True)
    except BrokenProcessPool:
        # A worker died at OS level. Everything already returned is still in
        # `results` and is the salvage; hand it to the caller with the gaps
        # named rather than losing both. See WorkerPoolDied.
        #
        # `filled` rather than `results[i] is None`: None is a legitimate return
        # value for several workers here, so absence of a result and a result of
        # None are different facts and must not be conflated.
        if not quiet:
            print()
        raise WorkerPoolDied(results, [i for i, ok in enumerate(filled) if not ok],
                             label) from None
    if not quiet and n > 0:
        print()
    return results
