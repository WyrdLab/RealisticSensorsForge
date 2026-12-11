"""`run_parallel`'s progress cadence, and the worker-count heuristic.

The cadence carries two requirements that pull against each other, and the tests
exist because satisfying one is easy and satisfying both is the point:

  * a line must appear IMMEDIATELY — a pure `n // 10` cadence stays silent until
    10% is done, which on an 8-24 hour run is hours, and is what got a lane
    reported as hung (ideas.md 2026-08-05, trap #1);
  * the TOTAL must stay bounded whatever the run's length — the line is written
    with `\r` and `end=""`, so a terminal overwrites it in place for free, but
    `run-all` tees stdout into `run_log.txt`, where a time-based cadence would
    append 43,200 fragments to one unbroken line over 24 hours.

Correction 2026-11-02: ideas.md is an agent record, archived and not in the public repository.
"""
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rsforge.common import parallel
from rsforge.common.parallel import (
    WorkerPoolDied, available_cpus, progress_filter, progress_milestones,
    resolve_workers, run_parallel, split_blocks)


@pytest.fixture(autouse=True)
def _forget_the_over_allocation_warning(monkeypatch):
    """The over-allocation warning is once-per-process by design, so its state
    is module-level and LEAKS between tests: without this reset the second test
    to ask for an over-allocation `-w` sees silence and passes for the wrong
    reason. Autouse because the trap is invisible at the call site; raising
    (the default) so that renaming the flag fails here loudly instead of
    quietly creating a dead attribute and disarming every warning test."""
    monkeypatch.setattr(parallel, "_WARNED_OVER_ALLOCATION", False)


def _identity(x):
    return x


def _die_on_seven(x):
    """Killed at OS level on one item — no exception, so nothing to catch inside.

    ``os._exit`` skips cleanup and interpreter shutdown, which is what an OOM
    kill or an external SIGKILL looks like from the parent's side: the worker
    simply stops existing and the pool breaks. Raising here instead would take
    the ordinary per-item path and prove nothing.
    """
    if x == 7:
        os._exit(1)
    return x


def _emissions(capsys, n, workers=1):
    run_parallel(_identity, list(range(n)), workers=workers, label="t")
    return capsys.readouterr().out.count("t:")


# ── the milestones themselves ───────────────────────────────────────────────

def test_milestones_are_the_1_2_5_marks_below_the_interval():
    assert progress_milestones(1000) == frozenset(
        {1, 2, 5, 10, 20, 50, 100, 200, 500})
    assert progress_milestones(10) == frozenset({1, 2, 5})


def test_milestones_never_reach_the_interval():
    """At `interval` the percentage cadence takes over; a mark there would
    double-report and, worse, hide which rule is driving the line."""
    for interval in (1, 2, 3, 7, 10, 99, 100, 2791, 100_000):
        assert all(m < interval for m in progress_milestones(interval))


def test_milestones_stay_bounded_across_twelve_orders_of_magnitude():
    """The property that protects run_log.txt. ~3 marks per decade, so even an
    absurd run adds a couple of dozen lines, not thousands."""
    for interval in (10 ** k for k in range(12)):
        assert len(progress_milestones(interval)) <= 40


def test_milestones_are_empty_when_every_item_already_reports():
    """n <= 10 gives log_interval == 1, so the cadence already reports each item
    and there is nothing to add."""
    assert progress_milestones(1) == frozenset()


# ── the predicate shared with hand-written loops ────────────────────────────

@pytest.mark.parametrize("n", [1, 2, 3, 10, 11, 100, 1000, 27913, 500_000])
def test_progress_filter_fires_on_the_first_and_last_unit(n):
    """`fuse-annotate`'s annotation pass is a plain for-loop and uses this
    directly, so the guarantees must hold outside run_parallel too."""
    should = progress_filter(n)
    assert should(1)
    assert should(n)


@pytest.mark.parametrize("n", [100, 1000, 27913, 500_000])
def test_progress_filter_stays_bounded(n):
    should = progress_filter(n)
    assert sum(1 for i in range(1, n + 1) if should(i)) <= 30


def test_progress_filter_agrees_with_what_run_parallel_emits(capsys):
    """One rule, two consumers. If they drift, a hand-written loop and a
    run_parallel call print on different cadences and the log reads as two
    different tools."""
    n = 1000
    expected = sum(1 for i in range(1, n + 1) if progress_filter(n)(i))
    assert _emissions(capsys, n) == expected


# ── the cadence as actually emitted ─────────────────────────────────────────

@pytest.mark.parametrize("n", [1, 2, 3, 10, 11, 100, 1000, 5000])
def test_the_first_line_lands_on_the_very_first_item(capsys, n):
    run_parallel(_identity, list(range(n)), workers=1, label="t")
    out = capsys.readouterr().out
    assert f"t: 1/{n}" in out, "silent until the percentage cadence — trap #1"


@pytest.mark.parametrize("n", [1, 2, 3, 10, 11, 100, 1000, 5000, 27913])
def test_total_emissions_stay_bounded_however_long_the_run(capsys, n):
    """The 24-hour-run constraint. Not 'few enough for a terminal' — few enough
    for a LOG FILE, where every update is appended rather than overwritten."""
    assert _emissions(capsys, n) <= 30


def test_a_long_run_emits_far_fewer_lines_than_a_time_based_cadence_would(capsys):
    """Anchors the actual number, so a future 'improvement' to the cadence has to
    argue with a figure rather than a feeling."""
    assert _emissions(capsys, 27913) <= 25


def test_the_last_item_always_reports(capsys):
    """A run that ends between milestones must still print N/N, or the log's last
    word is a partial count and looks truncated."""
    for n in (7, 13, 101, 999):
        run_parallel(_identity, list(range(n)), workers=1, label="t")
        assert f"t: {n}/{n}" in capsys.readouterr().out


def test_quiet_still_emits_nothing(capsys):
    run_parallel(_identity, list(range(1000)), workers=1, label="t", quiet=True)
    assert capsys.readouterr().out == ""


def test_the_pooled_branch_reports_on_the_same_cadence(capsys):
    """Both branches share `report`; if they drift, -w1 and -w2 disagree about
    what a run looks like in the log."""
    assert _emissions(capsys, 500, workers=2) <= 30


# ── the worker heuristic (task #3) ──────────────────────────────────────────

def test_the_auto_default_is_half_the_box(monkeypatch):
    """Raised from cpu_count // 4 on 2026-08-13. Nothing pinned it before, so a
    revert or a drift would have been silent. Pinned on POSIX; the Windows cap
    over this heuristic has its own test below. The CPU count is MOCKED and the
    expectations hardcoded: computed from the live count, // 2 and // 4 are
    indistinguishable on a <=3-core host, and a formula-shaped expectation
    would agree with whatever the code computed. It mocks `available_cpus`,
    which is the source the heuristic reads (2026-08-25) — a mock of
    `mp.cpu_count` here would be a guard aimed at a number the code no longer
    consults, and a mock of `os.sched_getaffinity` would make this test about
    the platform (that attribute does not exist on Windows or macOS, where the
    owner's own venv lives). Where the ALLOCATION comes from is pinned by the
    two tests that are about exactly that, below."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 8)
    assert resolve_workers(10_000) == 4
    monkeypatch.setattr(parallel, "available_cpus", lambda: 1)
    assert resolve_workers(10_000) == 1  # the floor: max(1, 0)


def test_an_explicit_worker_count_overrides_upward_and_is_never_clamped_down(monkeypatch):
    """The whole point of the modest default: -w means 'I want the box'. Holds
    on POSIX; the one exception (the Windows 61-handle cap) is pinned below.
    Above the allocation it also warns — that line has its own test."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 8)
    assert resolve_workers(10_000, 32) == 32
    assert resolve_workers(10_000, 1) == 1


def test_the_worker_count_never_exceeds_the_item_count_or_drops_below_one():
    assert resolve_workers(3, 64) == 3
    assert resolve_workers(0) == 1
    assert resolve_workers(10, 0) == 1


def test_windows_caps_workers_at_61_however_they_were_chosen(monkeypatch):
    """ProcessPoolExecutor refuses more than 61 workers on Windows — the OS
    waits on worker handles with WaitForMultipleObjects (64 max) and CPython
    keeps 3. First hit 2026-08-17: a 128-thread box turned the auto default
    into 64 and every run-all lane crashed before analyzing a frame. The cap
    binds the auto default AND an explicit -w; the item count still binds
    below it."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", True)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 128)
    assert resolve_workers(10_000) == 61        # auto: 128 // 2 = 64 -> 61
    assert resolve_workers(10_000, 200) == 61   # explicit -w capped too
    assert resolve_workers(40, 200) == 40       # item count binds below the cap


def test_run_all_default_tracks_the_shared_heuristic_under_its_own_cap(monkeypatch):
    """`run_all_analysis.py` used to carry its OWN copy of the heuristic (the
    2026-08-13 // 4 -> // 2 bump had to land in two places); it now derives
    from resolve_workers under its MAX_WORKERS cap, and this is the guard that
    a private copy never comes back: run-all may cap the shared value, never
    compute a different one. Pinned on POSIX so the expectation stays
    independent of the Windows cap."""
    from rsforge.run_all_analysis import MAX_WORKERS, _default_workers

    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    assert MAX_WORKERS == max(available_cpus() - 1, 1)
    # Stated independently of resolve_workers' internals on purpose: if both the
    # heuristic and this expectation were derived from the same call, the test
    # would agree with any value the code produced. The hardcoded pin on where
    # MAX_WORKERS reads its count is the mocked test below.
    assert _default_workers() == min(max(1, available_cpus() // 2), MAX_WORKERS)
    assert _default_workers() <= MAX_WORKERS


# ── the fleet is sized from the ALLOCATION, not the machine (D2) ────────────
#
# `os.cpu_count()` reports the MACHINE. Under a Slurm cpuset, a container or a
# `taskset` the process is confined to a subset of it, and sizing a pool off the
# machine oversubscribes it by the ratio between the two. Probed on this box
# 2026-08-25: under `taskset -c 0-1` — `cpu_count` 8, affinity 2 — the old
# `cpu_count() // 2` default returned 4, twice the CPUs the process was
# allowed to touch. The affinity set is mocked here for the same reason
# cpu_count was: on a box where the two agree, a bug in this direction is
# invisible.

def test_the_auto_default_follows_the_affinity_mask_not_the_machine(monkeypatch):
    """8-CPU machine, 2-CPU allocation: the default is half of TWO."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    # raising=False: Windows and macOS have no such attribute, and this test
    # must still RUN there — it is what pins that the mask, where one exists,
    # is what the helper reads.
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert resolve_workers(10_000) == 1          # 2 // 2, never 8 // 2


def test_an_explicit_count_over_the_allocation_is_honoured_and_warns_once(
        capsys, monkeypatch):
    """A named value stays a contract — `-w` is never clamped down to the mask.
    But an operator who asked for more than the allocation has almost always
    read the machine's core count, so one line on stderr saying which number is
    which is the whole remedy. ONE line: the warning belongs to the resolve, and
    a run-all that resolves six lanes must not print it six times for one
    mistake."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 2)
    assert resolve_workers(10_000, 6) == 6
    err = capsys.readouterr().err
    assert err.count("warning:") == 1
    assert "6" in err and "2 CPU" in err


def test_the_warning_fires_once_per_process_not_once_per_resolve(
        capsys, monkeypatch):
    """The lane shape: a lane resolves the count itself and then hands the
    RESOLVED value to `run_parallel`, which resolves AGAIN (depth/pipeline.py
    :56->66, thermal :66->74, lidar/process.py :235->239, fusion/annotate.py
    :2443->2460, dvs commands.py:305->ghost_trail.py:225). So the second resolve
    sees a number the operator never typed — here 3, the item-count clamp of
    their -w 6 — and a per-VALUE guard duly warned about it. One line per
    process, naming what they actually asked for."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 2)

    assert resolve_workers(3, 6) == 3
    run_parallel(_identity, [1, 2, 3], workers=3, quiet=True)
    err = capsys.readouterr().err
    assert err.count("warning:") == 1, err
    assert "-w 6" in err and "-w 3" not in err, err


def test_an_explicit_count_within_the_allocation_says_nothing(capsys, monkeypatch):
    """The warning must not become noise on every run: it fires on the mistake
    it names, not on every explicit -w."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 2)
    assert resolve_workers(10_000, 2) == 2
    assert capsys.readouterr().err == ""


def test_without_sched_getaffinity_the_machine_count_is_the_fallback(monkeypatch):
    """macOS and Windows have no affinity call; there the machine count IS the
    best available answer and the old behaviour must survive unchanged. Python
    3.13's `os.process_cpu_count` would answer both, but this project's floor is
    3.12 (pyproject.toml)."""
    monkeypatch.setattr(parallel, "_ON_WINDOWS", False)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert resolve_workers(10_000) == 4          # 8 // 2


def test_run_all_max_workers_is_read_from_the_allocation_too(monkeypatch):
    """`MAX_WORKERS` is run-all's own cap and was the second place the machine
    count was read (`os.cpu_count() - 1`). It now derives from the same helper,
    so the allocation has ONE source; the module computes it at import, hence
    the reload."""
    import importlib

    import rsforge.run_all_analysis as run_all

    monkeypatch.setattr(parallel, "available_cpus", lambda: 2)
    # The machine count is mocked too, and differs: if MAX_WORKERS ever reads it
    # again, 8 - 1 is unmistakably not 1 on any host.
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    try:
        importlib.reload(run_all)
        assert run_all.MAX_WORKERS == 1          # 2 - 1, never 8 - 1
    finally:
        monkeypatch.undo()
        importlib.reload(run_all)

# ── split_blocks, which the cadence's callers rely on ───────────────────────

def test_split_blocks_is_contiguous_and_total():
    items = list(range(13))
    for n in range(1, 20):
        blocks = split_blocks(items, n)
        assert [x for b in blocks for x in b] == items
        assert len(blocks) == min(n, len(items))


# ── a worker killed at OS level ─────────────────────────────────────────────
#
# The 2026-08-13 incident: one worker died, BrokenProcessPool propagated out of
# the lane, every completed frame was discarded and nothing named what was lost.
# These pin the salvage, not the helper — each asserts through run_parallel, the
# call every lane actually makes.


def test_a_worker_killed_at_os_level_raises_the_named_error_not_a_bare_pool_break():
    with pytest.raises(WorkerPoolDied) as exc:
        run_parallel(_die_on_seven, list(range(40)), workers=2, quiet=True)
    # The two facts the old failure could not supply.
    assert exc.value.completed + len(exc.value.missing) == 40
    assert exc.value.missing, "a pool death with nothing missing is not a pool death"


def test_the_salvage_keeps_finished_results_positionally_aligned():
    with pytest.raises(WorkerPoolDied) as exc:
        run_parallel(_die_on_seven, list(range(40)), workers=2, quiet=True)
    results = exc.value.results
    assert len(results) == 40
    # Submission-order alignment is run_parallel's standing guarantee and it must
    # survive the failure path too — otherwise a salvaged result cannot be
    # attributed to its input, which is the whole reason to salvage.
    for i, r in enumerate(results):
        assert r is None or r == i


def test_every_index_is_either_a_result_or_named_missing():
    """No item may fall in the gap: the ledger has to be total."""
    with pytest.raises(WorkerPoolDied) as exc:
        run_parallel(_die_on_seven, list(range(40)), workers=2, quiet=True)
    missing = set(exc.value.missing)
    got = {i for i, r in enumerate(exc.value.results) if r is not None}
    assert missing.isdisjoint(got)
    assert missing | got == set(range(40))


def test_the_message_names_the_counts_and_does_not_dump_every_index():
    with pytest.raises(WorkerPoolDied) as exc:
        run_parallel(_die_on_seven, list(range(4000)), workers=2, quiet=True)
    msg = str(exc.value)
    assert "items completed" in msg
    # A pool that dies early leaves thousands of indices; the message must stay
    # readable or the traceback buries the two numbers that matter.
    assert "more" in msg and len(msg) < 400


def test_a_healthy_run_is_unaffected_by_the_failure_path():
    """The guard must not change the normal return — no holes, no exception."""
    assert run_parallel(_identity, list(range(40)), workers=2, quiet=True) == list(range(40))


# ── a parent killed from outside ────────────────────────────────────────────
#
# 2026-11-09, a consumer's report: a lane's parent was killed from outside on
# Windows, its pool workers lived on as orphans holding the inherited stdout
# pipe, and run-all, reading that pipe until EOF, waited forever. Without
# process_pool's watch every start method kept every worker alive (measured
# 2026-11-09: Windows spawn; Linux fork, spawn and forkserver). The test stands
# in for run-all: it reads the child's pipes, so it returns only once every
# worker has exited.

_KILLED_PARENT_SCRIPT = """
import multiprocessing, os, sys, time
from rsforge.common import parallel

def where(_):
    time.sleep(0.2)
    return os.getpid()

if __name__ == "__main__":
    multiprocessing.set_start_method(sys.argv[1])
    with parallel.process_pool(3) as pool:
        pids = sorted(set(pool.map(where, range(9))))
        print(" ".join(map(str, pids)), flush=True)
        time.sleep(120)
"""


def _alive(pid):
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(handle, ctypes.byref(code))
        k32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # An exited orphan stays a zombie until init reaps it, and kill(pid, 0)
    # still succeeds on a zombie: the full suite caught one this way.
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False     # reaped between the two checks


@pytest.mark.parametrize("method", sorted(multiprocessing.get_all_start_methods()))
def test_no_pool_worker_outlives_a_parent_killed_from_outside(tmp_path, method):
    script = tmp_path / "killed_parent.py"
    script.write_text(_KILLED_PARENT_SCRIPT)
    child = subprocess.Popen([sys.executable, str(script), method],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True,
                             # Its own process group, so a failing run can take
                             # down every worker, including one that never ran a
                             # task and so never reported its pid.
                             start_new_session=(sys.platform != "win32"))
    workers = [int(p) for p in child.stdout.readline().split()]
    assert workers, "the pool reported no workers"
    child.kill()  # SIGKILL / TerminateProcess: no cleanup runs in the parent
    try:
        _, err = child.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        survivors = [p for p in workers if _alive(p)]
        for p in survivors:
            try:
                os.kill(p, 9)
            except OSError:
                pass
        if sys.platform != "win32":
            try:
                os.killpg(child.pid, 9)
            except OSError:
                pass
        try:
            child.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        pytest.fail(f"{method}: pool workers {survivors} outlived their killed "
                    f"parent and held its pipe open for 30 s")
    # The pipe is closed, so every worker has exited; give the OS a moment to
    # finish tearing the processes down before checking them by pid.
    deadline = time.monotonic() + 10
    while [p for p in workers if _alive(p)] and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not [p for p in workers if _alive(p)]
    # The only message a killed lane leaves is the workers' own.
    assert "is gone without shutting the pool down" in err


def test_every_process_pool_in_src_comes_from_process_pool():
    """The watch in process_pool only helps the pools built through it: one
    bare ``ProcessPoolExecutor(`` elsewhere in src/ brings the orphans back."""
    src = Path(parallel.__file__).resolve().parents[1]
    offenders = [f"{f.relative_to(src)}:{n}"
                 for f in sorted(src.rglob("*.py"))
                 for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1)
                 if ("ProcessPoolExecutor(" in line or "multiprocessing.Pool(" in line)
                 and not line.lstrip().startswith("#")
                 and f.resolve() != Path(parallel.__file__).resolve()]
    assert not offenders, f"build process pools with parallel.process_pool: {offenders}"
