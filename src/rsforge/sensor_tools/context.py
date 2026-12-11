"""Print the declared-context stretches of a capture (``rsforge context``).

One tab-separated row per stretch -- a key holding one value over consecutive
TrackedActors frames (RS ADR-0047; :func:`rsforge.common.context.context_stretches`)
-- with its first and last frame and ``capture_end_ns``.

The key and the value are each written as a JSON string literal, ASCII only
(``json.dumps``): RS refuses only NUL and lone surrogates in a value, so a
value may hold tabs and newlines, and written raw they would split a row. So
every row is one line of exactly six tab-separated fields, ``json.loads`` of
the first two gives the key and value back, and any console encoding prints
it. The reader's progress line goes to stderr; stdout is the table alone.

Usage:
    uv run rsforge context <session_dir>
"""

import argparse
import json
import sys
from pathlib import Path

from rsforge.common.context import context_stretches, read_properties

_COLUMNS = ("key", "value", "first_frame", "last_frame",
            "first_capture_end_ns", "last_capture_end_ns")
_QUOTED = frozenset(("key", "value"))


def _field(stretch, column):
    """One field of a row: a JSON string for the key and value, else the number."""
    value = getattr(stretch, column)
    return json.dumps(value) if column in _QUOTED else str(value)


def main():
    """Read the session's TrackedActors and print its context stretches.

    A session with no TrackedActors, or with no declared context (a capture
    from before RS ADR-0047, or one that declared nothing), prints one line
    saying so and exits 0. A ``session_dir`` that does not exist exits 2 with
    a message on stderr.

    Returns
    -------
    None
        Nothing; the stretches are printed.
    """
    ap = argparse.ArgumentParser(
        prog="rsforge context",
        description="Print the declared-context stretches (RS ADR-0047) of a "
                    "capture, one tab-separated row each: key, value, "
                    "first/last frame and capture_end_ns. The key and value "
                    "are JSON strings (ASCII, quoted, tabs and newlines "
                    "escaped), so a row is always one line of six fields; "
                    "json.loads gives them back. Progress goes to stderr.")
    ap.add_argument("session_dir", help="the capture session (any folder "
                                        "above its TrackedActors/)")
    args = ap.parse_args()
    if not Path(args.session_dir).is_dir():
        ap.error(f"no such directory: {args.session_dir}")

    frames = read_properties(args.session_dir, progress=sys.stderr)
    if not frames:
        print(f"no TrackedActors under {args.session_dir}")
        return
    stretches = context_stretches(frames)
    if not stretches:
        n = len(frames)
        print(f"no declared context in {n} TrackedActors "
              f"frame{'s' if n != 1 else ''}")
        return
    print("\t".join(_COLUMNS))
    for s in stretches:
        print("\t".join(_field(s, c) for c in _COLUMNS))
