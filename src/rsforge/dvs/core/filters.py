"""DVS event noise filters.

Standard denoising methods from DVS literature. Each filter takes raw event
arrays and returns a boolean keep-mask (True = signal, False = noise).

Requires: numba (for JIT-compiled inner loops)
"""

from typing import Optional, Sequence

import numpy as np
import numba

from rsforge.dvs.core.events import EventBatch


@numba.jit(nopython=True, cache=True)
def _baf_loop(xi, yi, ti, pi, width, height,
              radius, dt_ns, min_neighbors, polarity_aware,
              last_t, last_p):
    """BAF inner loop — JIT compiled."""
    n = len(xi)
    keep = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        ex = xi[i]
        ey = yi[i]
        et = ti[i]
        ep = pi[i]

        x0 = max(0, ex - radius)
        x1 = min(width, ex + radius + 1)
        y0 = max(0, ey - radius)
        y1 = min(height, ey + radius + 1)

        count = 0
        for ny in range(y0, y1):
            for nx in range(x0, x1):
                if ny == ey and nx == ex:
                    continue
                if (et - last_t[ny, nx]) <= dt_ns:
                    if polarity_aware and last_p[ny, nx] != ep:
                        continue
                    count += 1
                    if count >= min_neighbors:
                        break
            if count >= min_neighbors:
                break

        keep[i] = count >= min_neighbors
        last_t[ey, ex] = et
        last_p[ey, ex] = ep

    return keep


def filter_background_activity(x: np.ndarray, y: np.ndarray, t: np.ndarray,
                               p: np.ndarray, width: int, height: int,
                               radius: int = 1, dt_ns: int = 7_000_000,
                               min_neighbors: int = 1,
                               polarity_aware: bool = False):
    """Background Activity Filter: keep events with recent neighbours.

    Events are visited in array order, which is taken to be time order. An
    event is kept when at least ``min_neighbors`` of the OTHER pixels in its
    ``(2 * radius + 1)`` square last fired no more than ``dt_ns`` before it;
    every event, kept or not, then becomes its pixel's last event. Isolated
    events are noise. Coordinates must lie inside ``width x height``.

    Ref: Guo & Delbruck 2022 (T-PAMI), the BAF.

    Parameters
    ----------
    x : np.ndarray
        Event columns.
    y : np.ndarray
        Event rows.
    t : np.ndarray
        Event timestamps, ns (int64).
    p : np.ndarray
        Event polarities.
    width : int
        Sensor width.
    height : int
        Sensor height.
    radius : int
        Neighbourhood radius: 1 is 3x3, 2 is 5x5. Default 1.
    dt_ns : int
        How recent a neighbour must be, ns. Default 7_000_000 (7 ms).
    min_neighbors : int
        Recent neighbours needed to keep an event. Default 1.
    polarity_aware : bool
        Count only neighbours whose last event had this event's polarity.
        Default False.

    Returns
    -------
    np.ndarray
        Boolean keep-mask, one entry per event (empty for no events).
    """
    n = len(x)
    if n == 0:
        return np.ones(0, dtype=np.bool_)

    t_init = int(t.min()) - dt_ns - 1
    last_t = np.full((height, width), t_init, dtype=np.int64)
    last_p = np.full((height, width), 255, dtype=np.uint8)

    return _baf_loop(
        x.astype(np.int32), y.astype(np.int32), t, p,
        width, height,
        radius, dt_ns, min_neighbors, polarity_aware,
        last_t, last_p,
    )


@numba.jit(nopython=True, cache=True)
def _refractory_loop(xi, yi, ti, width, height, period_ns, last_t):
    """Refractory inner loop — JIT compiled."""
    n = len(xi)
    keep = np.ones(n, dtype=np.bool_)

    for i in range(n):
        ex = xi[i]
        ey = yi[i]
        et = ti[i]

        if (et - last_t[ey, ex]) < period_ns:
            keep[i] = False
        else:
            last_t[ey, ex] = et

    return keep


def filter_refractory(x: np.ndarray, y: np.ndarray, t: np.ndarray, width: int,
                      height: int, period_ns: int = 1_000_000):
    """Refractory filter: drop an event too soon after its pixel's last kept one.

    Events are visited in array order. An event less than ``period_ns`` after
    the last KEPT event at its pixel is dropped and does not restart the
    period. Coordinates must lie inside ``width x height``.

    Parameters
    ----------
    x : np.ndarray
        Event columns.
    y : np.ndarray
        Event rows.
    t : np.ndarray
        Event timestamps, ns (int64).
    width : int
        Sensor width.
    height : int
        Sensor height.
    period_ns : int
        The refractory period, ns. Default 1_000_000 (1 ms).

    Returns
    -------
    np.ndarray
        Boolean keep-mask, one entry per event (empty for no events).
    """
    n = len(x)
    if n == 0:
        return np.ones(0, dtype=np.bool_)

    t_init = int(t.min()) - period_ns - 1
    last_t = np.full((height, width), t_init, dtype=np.int64)

    return _refractory_loop(
        x.astype(np.int32), y.astype(np.int32), t,
        width, height, period_ns, last_t,
    )


def filter_hot_pixels(x: np.ndarray, y: np.ndarray, width: int, height: int,
                      std_threshold: float = 4.0):
    """Hot-pixel filter: drop every event of a pixel that fires far too often.

    A pixel is hot when its event count exceeds ``mean + std_threshold *
    std`` of the counts over the pixels that fired at all; all its events are
    dropped (stuck or damaged pixels). Coordinates must lie inside
    ``width x height``.

    Parameters
    ----------
    x : np.ndarray
        Event columns.
    y : np.ndarray
        Event rows.
    width : int
        Sensor width.
    height : int
        Sensor height.
    std_threshold : float
        Standard deviations above the mean that make a pixel hot. Default 4.0.

    Returns
    -------
    tuple
        ``(keep, n_hot)``: the boolean keep-mask, one entry per event, and the
        number of hot pixels (0, keeping everything, when no pixel fired).
    """
    counts = np.zeros((height, width), dtype=np.int64)
    xi = x.astype(np.int32)
    yi = y.astype(np.int32)
    np.add.at(counts, (yi, xi), 1)

    active = counts[counts > 0]
    if len(active) == 0:
        return np.ones(len(x), dtype=np.bool_), 0

    mean_c = active.mean()
    std_c = active.std()
    threshold = mean_c + std_threshold * std_c

    hot_mask = counts > threshold
    n_hot = int(hot_mask.sum())

    keep = ~hot_mask[yi, xi]
    return keep, n_hot


def apply_filters(events: EventBatch, filter_names: Sequence[str],
                  params: Optional[dict] = None):
    """Apply filters to a batch in order, each to the previous one's output.

    Parameters
    ----------
    events : EventBatch
        The events.
    filter_names : Sequence[str]
        ``'baf'``, ``'refractory'`` and/or ``'hot-pixel'``, in the order to
        apply them. Any other name filters nothing and reports 0 removed.
    params : Optional[dict]
        Filter settings: ``baf_radius``, ``baf_dt_ns``, ``baf_min_neighbors``,
        ``baf_polarity_aware``, ``refractory_period_ns``, ``hot_pixel_std``;
        a missing key takes the filter's own default. Default None, all
        defaults.

    Returns
    -------
    tuple
        ``(filtered, stats)``: the filtered EventBatch, and per filter name
        ``{'removed': n}`` (plus ``'hot_pixels'`` for the hot-pixel filter).
        A name given twice keeps only its last run's stats.
    """
    params = params or {}
    stats = {}
    current = events

    for name in filter_names:
        before = current.num_events

        if name == 'baf':
            mask = filter_background_activity(
                current.x, current.y, current.t, current.p,
                current.width, current.height,
                radius=params.get('baf_radius', 1),
                dt_ns=params.get('baf_dt_ns', 7_000_000),
                min_neighbors=params.get('baf_min_neighbors', 1),
                polarity_aware=params.get('baf_polarity_aware', False),
            )
            current = current.filter_mask(mask)

        elif name == 'refractory':
            mask = filter_refractory(
                current.x, current.y, current.t,
                current.width, current.height,
                period_ns=params.get('refractory_period_ns', 1_000_000),
            )
            current = current.filter_mask(mask)

        elif name == 'hot-pixel':
            mask, n_hot = filter_hot_pixels(
                current.x, current.y,
                current.width, current.height,
                std_threshold=params.get('hot_pixel_std', 4.0),
            )
            current = current.filter_mask(mask)
            stats[name] = {'removed': before - current.num_events,
                           'hot_pixels': n_hot}
            continue

        # FIXME: an unknown filter name falls through to here, filters
        # nothing and reports {'removed': 0} -- a typo in a programmatic call
        # is a silent no-op (the CLI's --filter choices keep it out there).
        stats[name] = {'removed': before - current.num_events}

    return current, stats
