"""The filter flags: token rules, validation and the one row-membership test.

Tokens are validated against the capture's own universes; ``_keep`` is the
membership test.

A named filter is a CONTRACT. Part of ``fuse-annotate``
(:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import NamedTuple, Sequence, Union


# actor_name given to a raster instance id that is absent from instance_map.
# Filterable like any other name, so --exclude-actors must ACCEPT it even though
# it appears in no capture file.
UNKNOWN_ACTOR = "(unknown)"


def capture_class_list(seg_dir: Union[str, Path]) -> list[dict]:
    """Read the capture's OWN ``semantic_config.class_list``.

    Read from the capture every time; NEVER from a constant in our code. The
    palette is per-capture and was renumbered between two ``series0`` captures
    four hours apart (``ForkLiftForks`` moved 18 -> 8, capture-input hazard), so
    a table baked in here would validate the wrong universe and silently reject
    a legitimate class name.

    Parameters
    ----------
    seg_dir : Union[str, Path]
        The segmentation sensor, whose ``sensor_config.json`` holds the list.

    Returns
    -------
    list[dict]
        The palette entries as stored; ``[]`` when there is no config or no
        list.

    Raises
    ------
    ValueError
        If an entry is not a dict carrying ``class_id`` and ``class_name``,
        even when no filter was passed.
    """
    from rsforge.common.config import load_sensor_config

    cfg = load_sensor_config(seg_dir) or {}
    raw = list((cfg.get("semantic_config") or {}).get("class_list") or [])
    for i, c in enumerate(raw):
        # The CLI catches ValueError and prints a message; a bare KeyError from
        # indexing a malformed entry would surface as a traceback instead.
        #
        # DELIBERATE BLAST RADIUS (decided 2026-08-19): this raises even when no
        # filter was passed, so a capture that previously annotated fine now
        # fails outright on a malformed palette. That is the project's
        # established shape, not an oversight — ABSENT degrades (a missing
        # instance_map falls back to raster labels; a missing class_list skips
        # class validation and says so), MALFORMED/WRONG raises (a schema-1
        # instance_map raises rather than annotate corrupt class data). A palette
        # entry without class_id/class_name is WRONG, not absent: every row's
        # class_name would be silently mislabelled.
        if not isinstance(c, dict) or "class_id" not in c or "class_name" not in c:
            raise ValueError(
                f"malformed class_list entry #{i} in {Path(seg_dir).name}'s "
                f"sensor_config (needs class_id and class_name): {c!r}")
    return raw


# Chosen so a class PALETTE prints in full (both known captures: 20 and 29) while
# an actor list cannot run away (808 on series0). Not a round number for its own
# sake — the two real palettes set the floor and the actor count sets the ceiling.
_LISTING_CAP = 30          # names shown in a fail-loud message before eliding


def _capped_listing(names: list[str], cap: int = _LISTING_CAP,
                    hint: str = "--list-classes") -> str:
    """Names for an error message, elided once the list stops being readable.

    Measured 2026-08-20: on the series0 capture `--exclude-actors <typo>` printed
    every one of 808 actor names — a 15,823-character error. Correct, unusable,
    and invisible on the 8-actor capture the check was written against (the
    capture-derived-constants hazard, one layer out: the CHECK was fine, its
    OUTPUT was sized by a capture-specific count). A fail-loud message has to
    stay readable at the size the capture actually is.
    """
    if len(names) <= cap:
        return ", ".join(names)
    return (f"{', '.join(names[:cap])} … and {len(names) - cap} more "
            f"(see {hint})")


# ── filter TOKEN classification (one explicit rule, not an incidental union) ──
#
# Owner-approved 2026-08-20. Before this there was no id-vs-name rule at all:
# validation built a flat ``valid_ids | valid_names`` and ``_keep`` tested every
# token against BOTH the stringified class id and the class name. That was
# accidental, and it makes ``1*`` unanswerable — id 1? ids 10-19? any name
# starting "1"? The rule is now decided by the token's SHAPE, and each shape
# reaches exactly ONE universe:
#
#   ``^\d+$``        an exact CLASS ID           — ids only
#   ``^\d+-\d+$``    an inclusive CLASS ID RANGE — ids only; there is NO name range
#   anything else    a NAME — names only; a GLOB if it holds a glob character,
#                    else a literal. There is NO id glob (that is what kills
#                    the ``1*`` ambiguity).
#
# ``--actors``/``--exclude-actors`` have no id form AT ALL — an annotation row
# carries ``actor_name`` and no actor id — so EVERY actor token is a name and a
# purely-numeric actor name is just a name, never a range or an id.
_ID_RE = re.compile(r"^\d+$")
_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")
# ',' cannot actually reach the classifier — _split_filter_tokens splits on it
# first, so `--classes 1-7,10` is two tokens before either is classified. It is
# listed anyway because the rule is STATED with it: if the comma split is ever
# moved or dropped, "a,b" must not quietly become a literal class name.
_GLOB_CHARS = "*?[,"

#: The four filterable universes, and where a reader is sent when a listing of
#: one of them is elided. Classes have their own command; actors are printed in
#: full by --dry-run; component names and instance ids are printed by neither,
#: so they point at the capture file that holds them.
_PLURAL = {"class": "classes", "actor": "actors",
           "component": "components", "instance": "instances"}
_LISTING_HINT = {"class": "--list-classes", "actor": "--dry-run",
                 "component": "the capture's instance_map.json",
                 "instance": "the capture's instance_map.json"}


class _Filters(NamedTuple):
    """Resolved filter sets + the record of how they were reached.

    ``classes``/``exclude_classes`` carry BOTH the stringified class id and the
    class name of every resolved class, because ``_keep`` tests both and the two
    are not interchangeable on the raster path: ``class_id`` is decoded from the
    raster itself, while ``class_name`` is looked up in ``instance_map`` and is
    ``""`` for an instance the map does not carry. Matching on ids alone would
    change which rows an existing ``--classes Car`` keeps; matching on names
    alone would miss the unmapped ones. Both halves are pinned positively by
    ``test_the_resolved_class_set_carries_both_the_id_and_the_name``.

    ``record`` is what ships in ``_index.json``/``_summary.json``: the raw
    tokens under their original key names, plus a ``*_resolved`` sibling that is
    **the published mirror of what ``_keep`` tests** — literally
    ``sorted(<that set>)``, never a parallel computation.

    ``instances`` holds ints, not strings: ``instance_id`` is an integer on
    every row and in ``instance_map``, and stringifying it here would need a
    matching stringify in ``_keep`` for no gain. ``components`` holds names —
    ``component_name`` has no id form, exactly like ``actor_name``.

    Attributes
    ----------
    classes : set
        ``--classes`` resolved: class ids (as strings) and names.
    exclude_classes : set
        ``--exclude-classes`` resolved, likewise.
    actors : set
        ``--actors`` resolved: actor names.
    exclude_actors : set
        ``--exclude-actors`` resolved: actor names.
    instances : set
        ``--instances`` resolved: instance ids (ints).
    components : set
        ``--components`` resolved: component names.
    record : dict
        The raw tokens and their ``*_resolved`` mirrors, for the output files.
    notes : list
        Skip and expansion notes for the caller to print.
    """

    classes: set
    exclude_classes: set
    actors: set
    exclude_actors: set
    instances: set
    components: set
    record: dict          # goes verbatim into _index.json / _summary.json
    notes: list           # printed by the caller unless --quiet


def _split_filter_tokens(tokens: Sequence[str]) -> list[str]:
    """One CLI token may carry several: ``--classes 1-7,10 Tree*`` is three.

    Split before classification, so a comma never has to mean anything to the
    shape rules above.
    """
    out = []
    for t in tokens:
        for part in str(t).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _is_glob(token: str) -> bool:
    return any(ch in token for ch in _GLOB_CHARS)


def _expansion_note(flag: str, token: str, kind: str, names: list[str]) -> str:
    """One line saying what a pattern or range actually selected.

    ``--actors 'Cylinder_00*'`` quietly selecting 56 actors (MEASURED on the
    2026-08-20 series0 capture; the 96 this once said was an estimate) is the same shape of
    silent over-selection this tool fails loud about everywhere else, so a
    pattern SAYS what it meant. A printed NOTICE, never a prompt: the harness
    runs main() in-process and run-all pipes stdout, and a prompt on a lane CLI's
    default path hangs both.
    """
    unit = kind if len(names) == 1 else _PLURAL[kind]
    # --list-classes lists CLASSES; an elided actor list must not send the
    # reader to a command that cannot show them. Component names and instance
    # ids are listed by NEITHER command, so their elision points at the file
    # that does hold them rather than at a command that would not answer.
    return (f"{flag} {token} -> {len(names)} {unit}: "
            f"{_capped_listing(names, hint=_LISTING_HINT[kind])}")


def _class_listing(class_list: list) -> str:
    return _capped_listing([f"{c['class_name']}({c['class_id']})"
                            for c in sorted(class_list, key=lambda c: c["class_id"])])


def _miss_report(flag: str, problems: list, listing: str, tail: str = "") -> str:
    """ONE message for every token that matched nothing, not just the first.

    Collect-then-raise-once, restored 2026-08-20 after the pattern rewrite
    regressed it to first-error-only: `--classes Tre Nope` reported `Tre`, and a
    user with three typos paid three run/fix cycles to learn about all three.
    Literals, globs and ranges share this report and this shape — the two flags
    printed two different formats for the same failure until they did.
    """
    n = len(problems)
    detail = "; ".join(f"{tok!r} ({why})" for tok, why in problems)
    return (f"{flag}: {n} token{'' if n == 1 else 's'} matched nothing in this "
            f"capture: {detail}. Valid: {listing}{tail}")


def _resolve_class_tokens(flag: str, tokens: list[str], class_list: list):
    """Resolve class tokens to ``(palette entries, expansion notes)``; raise on any miss.

    STRICT/LENIENT ASYMMETRY, DELIBERATE — a later session will read this as a
    bug and "fix" it, so: a **literal** name or id is a CONTRACT and must exist
    (a typo is a usage error, the silent-empty-dataset defect this validation
    exists to kill). A **pattern or range** is a QUERY: ``1-7`` against a palette
    with no id 3 and no id 5 selects the five that do exist and is a success. A
    query that matches NOTHING is still fail-loud — the owner's call, 2026-08-20:
    "if it returns none we can still fail as before" — because a pattern nobody's
    capture matches is a typo wearing a wildcard.

    Every miss is collected and reported together (``_miss_report``); the first
    one does not short-circuit the rest.
    """
    by_id = {}
    for c in class_list:
        by_id.setdefault(int(c["class_id"]), c)
    listing = _class_listing(class_list)
    n_cls = len(class_list)
    id_span = f"{min(by_id, default=0)}-{max(by_id, default=0)}"
    hit: dict[int, dict] = {}
    notes: list[str] = []
    problems: list[tuple] = []

    def label(entries):
        return [f"{c['class_name']}({c['class_id']})"
                for c in sorted(entries, key=lambda c: int(c["class_id"]))]

    for tok in tokens:
        m = _RANGE_RE.match(tok)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            found = [by_id[i] for i in sorted(by_id) if lo <= i <= hi]
            if not found:
                problems.append((tok, f"id range matched 0 of this capture's "
                                      f"{n_cls} classes; present ids {id_span}"))
                continue
            notes.append(_expansion_note(flag, tok, "class", label(found)))
        elif _ID_RE.match(tok):
            c = by_id.get(int(tok))
            if c is None:
                problems.append((tok, f"no such class id among this capture's "
                                      f"{n_cls} classes; present ids {id_span}"))
                continue
            found = [c]
        elif _is_glob(tok):
            found = [c for c in class_list
                     if fnmatch.fnmatchcase(str(c["class_name"]), tok)]
            if not found:
                problems.append((tok, f"pattern matched 0 of this capture's "
                                      f"{n_cls} class names"))
                continue
            notes.append(_expansion_note(flag, tok, "class", label(found)))
        else:
            found = [c for c in class_list if str(c["class_name"]) == tok]
            if not found:
                problems.append((tok, f"no such class name among this capture's "
                                      f"{n_cls} classes"))
                continue
        for c in found:
            hit[int(c["class_id"])] = c
    if problems:
        raise ValueError(_miss_report(flag, problems, listing))
    return [hit[k] for k in sorted(hit)], notes


def _resolve_name_tokens(flag: str, tokens: list[str], valid: set, kind: str,
                         extra_literals: Sequence[str] = (), tail: str = ""):
    """Resolve name tokens to ``(names, expansion notes)``; raise on any miss. NAMES ONLY.

    The name-universe half of the token rules, shared by ``--actors`` and
    ``--components`` because it is ONE rule, not two that happen to agree today
    — a rule copied per flag only drifts, and a sabotage of it must redden both
    callers. (The class side is genuinely different: it carries an id universe
    as well, so it stays its own function rather than being folded in here.)

    There is no id form on either caller — an annotation row carries
    ``actor_name`` and ``component_name`` and no id for either — so a numeric
    token is a NAME and ``1-7`` is a name too, not a range. That is why a
    missing ``1-7`` is reported as "no such actor/component" and never as a
    rejected range: the failure MODE is the pin, since both the right and the
    wrong implementation raise a ValueError mentioning the token.

    ``extra_literals`` are accepted as literals but kept OUT of the glob
    universe (``UNKNOWN_ACTOR`` labels raster ids the map does not carry: those
    rows are real and filterable, but ``--exclude-actors '*'`` should not need
    to know the sentinel exists).

    Every miss is collected and reported together, same shape as the class side.
    """
    allowed = set(valid) | set(extra_literals)
    listing = _capped_listing(sorted(x for x in valid if x),
                              hint=_LISTING_HINT[kind])
    hit: set = set()
    notes: list[str] = []
    problems: list[tuple] = []
    for tok in tokens:
        if _is_glob(tok):
            found = sorted(a for a in valid
                           if a and fnmatch.fnmatchcase(a, tok))
            if not found:
                problems.append((tok, f"pattern matched 0 of this capture's "
                                      f"{len(valid)} {_PLURAL[kind]}"))
                continue
            notes.append(_expansion_note(flag, tok, kind, found))
        else:
            if tok not in allowed:
                problems.append((tok, f"no such {kind} among this capture's "
                                      f"{len(valid)} {_PLURAL[kind]}"))
                continue
            found = [tok]
        hit.update(found)
    if problems:
        raise ValueError(_miss_report(flag, problems, listing, tail))
    return sorted(hit), notes


def _resolve_actor_tokens(flag: str, tokens: list[str], valid_actors: set):
    """``--actors``/``--exclude-actors``: names and globs over ``actor_name``."""
    return _resolve_name_tokens(
        flag, tokens, valid_actors, "actor", extra_literals=(UNKNOWN_ACTOR,),
        tail=f" (plus {UNKNOWN_ACTOR!r} for unmapped raster ids)")


def _resolve_component_tokens(flag: str, tokens: list[str], valid: set):
    """``--components``: names and globs over ``component_name``.

    NO ``UNKNOWN_ACTOR`` equivalent, deliberately. A raster id the map does not
    carry has ``component_name: null`` (the class id comes from the raster; the
    component name can only come from ``instance_map``), and a null is not a
    name to allow-list — such a row is simply not selected. There is no
    sentinel to filter on and inventing one would publish a name the export does
    not contain.
    """
    return _resolve_name_tokens(flag, tokens, valid, "component")


def _instance_shape_error(flag: str, bad: list[str]) -> ValueError:
    """Build the `--instances` token-SHAPE usage error. ONE spelling.

    Deliberately NOT routed through ``_miss_report``: that wrapper opens with
    "matched nothing in this capture", which frames the problem as a question
    about the capture's contents. ``--instances Blocks`` is not a question about
    the capture — no capture could answer it — it is a usage error, and this
    project's failure semantics keep those apart (a usage error raises BEFORE
    any per-target work, and does not depend on what the capture holds). Shared
    by the validated path and the no-instance_map path so the two cannot drift
    into describing one rule two ways.
    """
    return ValueError(
        f"{flag}: {len(bad)} token(s) are not instance ids: "
        f"{_capped_listing(bad)}. {flag} takes ids (10) and inclusive ranges "
        "(1-7) only, never names or globs: an id is not a name.")


def _resolve_instance_tokens(flag: str, tokens: list[str], valid_ids: set):
    """``--instances``: ids and inclusive ranges over ``instance_id``. IDS ONLY.

    ``instance_id`` is the only UNIQUE per-object identity in the export — it is
    what the raster's G/B channels carry, one per component. ``actor_name``
    names a whole actor (618 of capture A's 808 own several components) and
    ``component_name`` repeats across actors (``Blocks`` is hundreds of distinct
    objects there), so neither addresses one object. This does.

    So the CLASS-side token machinery applies, minus its name half: an exact id,
    or an inclusive range, comma-split; a range with gaps selects what exists
    and one matching nothing still fails loud (the same strict/lenient asymmetry
    ``_resolve_class_tokens`` documents). There is deliberately NO glob and no
    name: an id is not a name, and ``1*`` is the exact ambiguity ``_ID_RE`` and
    ``_GLOB_CHARS`` were written to kill. A token of the wrong SHAPE raises
    ``_instance_shape_error`` before any capture question is asked — that is a
    usage error, not a miss (see there).
    """
    listing = _capped_listing([str(i) for i in sorted(valid_ids)],
                              hint=_LISTING_HINT["instance"])
    n = len(valid_ids)
    hit: set = set()
    notes: list[str] = []
    problems: list[tuple] = []
    # A usage error is not a capture question, so it is collected separately and
    # raised FIRST — `--instances Blocks 9999` is a misuse of the flag whatever
    # ids the capture happens to hold, and reporting it as "matched nothing in
    # this capture" would invite the reader to go looking for id `Blocks`.
    shape_errors = [t for t in tokens
                    if not (_RANGE_RE.match(t) or _ID_RE.match(t))]
    if shape_errors:
        raise _instance_shape_error(flag, shape_errors)
    for tok in tokens:
        m = _RANGE_RE.match(tok)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            found = sorted(i for i in valid_ids if lo <= i <= hi)
            if not found:
                problems.append((tok, f"id range matched 0 of this capture's "
                                      f"{n} registered instances"))
                continue
            notes.append(_expansion_note(flag, tok, "instance",
                                         [str(i) for i in found]))
        elif _ID_RE.match(tok):
            if int(tok) not in valid_ids:
                problems.append((tok, f"no such instance id among this "
                                      f"capture's {n} registered instances"))
                continue
            found = [int(tok)]
        hit.update(found)
    if problems:
        raise ValueError(_miss_report(flag, problems, listing))
    return sorted(hit), notes


def _assert_class_names_are_filterable(class_list: list) -> None:
    r"""Refuse the two palette shapes that make the class-token rules unusable.

    **Purely-numeric name.** ``--classes 10`` would be readable as "class id 10"
    or "the class named 10", and no rule can pick one.

    **Empty or missing name.** ``""`` enters the resolved set, and ``_keep``'s
    ``(ann.get("class_name") or "")`` then matches EVERY row whose class_name is
    missing — a filter that silently widens instead of narrowing. ``_ID_RE`` is
    ``^\d+$`` and does not match ``""``, so the numeric check alone let this
    through; it is one predicate away and worth closing (F4).

    Neither is present in either available palette (verified 2026-08-20: 0 of the
    20-class series0 palette, 0 of the 29-class CARLA one), so this costs nothing
    today. Checked only when a class filter was actually passed: with none,
    ``_keep`` short-circuits before consulting the class sets, so there is no
    ambiguity to resolve and breaking an otherwise-fine annotation run over an
    unused shorthand would be a blast radius nobody asked for.
    """
    empty = [c for c in class_list
             if c["class_name"] is None or str(c["class_name"]).strip() == ""]
    if empty:
        raise ValueError(
            "this capture cannot use class filters: its palette contains "
            f"{len(empty)} class(es) with an empty class_name (ids "
            f"{_capped_listing([str(c['class_id']) for c in empty])}) — an empty "
            "name matches every row whose class_name is missing, widening the "
            "filter instead of narrowing it. Fix the class_name in the capture.")
    numeric = [c for c in class_list if _ID_RE.match(str(c["class_name"]))]
    if numeric:
        named = _capped_listing([f"{c['class_name']!r} (id {c['class_id']})"
                                 for c in numeric])
        raise ValueError(
            "this capture cannot use numeric class tokens: its palette contains "
            f"the purely-numeric class name(s) {named} — a numeric "
            "--classes/--exclude-classes token cannot be told from a class id. "
            "Rename the class in the capture.")


def _validate_filters(class_list: list, actors: dict, *, classes, exclude_classes,
                      exclude_actors, actors_filter=(), instances_map=None,
                      instances_filter=(), components=()) -> _Filters:
    """Raise ``ValueError`` for any filter name absent from THIS capture.

    A named filter is a contract (explicitness rule): the alternative, measured
    on the owner capture before this check existed, is
    ``--classes Karr --exclude-actors NoSuchActor`` producing 0 boxes at **exit
    0** — an empty dataset that looks like a successful run.

    Two things this must NOT do:

    * **Reject a legitimately-absent class.** ``Truck`` is one of the capture's
      29 CARLA classes with no instances present; that is a real (empty) query,
      not a typo. Validation is against the PALETTE, never against which classes
      happen to have instances.
    * **Skip the exclusions.** A typo'd ``--exclude-*`` silently fails to
      exclude, which is the more dangerous direction — the run looks fine and
      the unwanted rows are still in the dataset.

    Tokens are classified by SHAPE (see ``_ID_RE``/``_RANGE_RE``/``_GLOB_CHARS``)
    and patterns/ranges are EXPANDED here, against the capture's own universe,
    so ``_keep`` never learns what a pattern is — it receives plain resolved
    sets and keeps its exact-membership tests.

    ABSENT != WRONG: a capture with no ``class_list`` or no ``instance_map``
    cannot be validated against, so that dimension is skipped rather than
    rejecting every name. Only a universe we can actually read is enforced.
    Returns the resolved sets plus the skip/expansion notes — discovery SKIPS and
    REPORTS, so a silent revert to pre-validation behaviour is not acceptable;
    the caller prints these.

    ``instances_map`` is ``instance_map``'s ``{instance_id: record}`` — the
    universe BOTH new dimensions are validated against (``--instances`` its
    keys, ``--components`` the ``component_name`` values). It is separate from
    ``actors`` because an actor record does not carry its components' names.
    """
    notes: list[str] = []
    cls_tokens = _split_filter_tokens(classes)
    excluded_cls_tokens = _split_filter_tokens(exclude_classes)
    act_tokens = _split_filter_tokens(actors_filter)
    inst_tokens = _split_filter_tokens(instances_filter)
    comp_tokens = _split_filter_tokens(components)
    excluded_act_tokens = _split_filter_tokens(exclude_actors)

    def unexpandable(tokens):
        return sorted({t for t in tokens if _is_glob(t) or _RANGE_RE.match(t)})

    keep_classes: set = set()
    excluded_classes: set = set()

    if not class_list and (cls_tokens or excluded_cls_tokens):
        note = ("class filters NOT validated: this capture's sensor_config "
                "declares no semantic_config.class_list")
        pats = unexpandable(cls_tokens + excluded_cls_tokens)
        if pats:
            note += (f" — patterns/ranges {pats} cannot be expanded and will "
                     "match nothing")
        notes.append(note)
        # Pre-validation behaviour: pass the raw tokens through untouched.
        keep_classes = set(cls_tokens)
        excluded_classes = set(excluded_cls_tokens)
    elif class_list:
        if cls_tokens or excluded_cls_tokens:
            _assert_class_names_are_filterable(class_list)
        for flag, tokens in (("--classes", cls_tokens),
                             ("--exclude-classes", excluded_cls_tokens)):
            found, exp = _resolve_class_tokens(flag, tokens, class_list)
            notes.extend(exp)
            resolved = set()
            for c in found:
                resolved.add(str(c["class_id"]))
                resolved.add(str(c["class_name"]))
            if flag == "--classes":
                keep_classes = resolved
            else:
                excluded_classes = resolved

    keep_actors: set = set()
    excluded_actors: set = set()

    if not actors and (excluded_act_tokens or act_tokens):
        note = ("actor filters NOT validated: this capture has no "
                "instance_map.json actor list")
        pats = unexpandable(act_tokens + excluded_act_tokens)
        if pats:
            note += (f" — patterns {pats} cannot be expanded and will match "
                     "nothing")
        notes.append(note)
        keep_actors = set(act_tokens)
        excluded_actors = set(excluded_act_tokens)
    elif actors:
        valid_actors = {a.get("actor_name") for a in actors.values()}
        for flag, tokens in (("--exclude-actors", excluded_act_tokens),
                             ("--actors", act_tokens)):
            found, exp = _resolve_actor_tokens(flag, tokens, valid_actors)
            notes.extend(exp)
            if flag == "--actors":
                keep_actors = set(found)
            else:
                excluded_actors = set(found)

    # ── the per-COMPONENT dimensions (both new 2026-08-21) ─────────────────
    # Same ABSENT != WRONG rule as above, one universe further in: these two are
    # validated against instance_map's INSTANCE records, not its actor records,
    # so a capture with actors but no instances still skips-and-reports rather
    # than rejecting every token.
    keep_instances: set = set()
    keep_components: set = set()
    imap_instances = instances_map or {}

    if not imap_instances and (inst_tokens or comp_tokens):
        # A usage error first, and independent of the capture: the shape rule
        # holds whether or not there is a map to check ids against. Shared
        # spelling with the validated path (`_instance_shape_error`) — and the
        # SAME predicate: a RANGE is a valid shape here too, it just cannot be
        # expanded without a universe (which the note below says). Testing
        # `_ID_RE` alone rejected `1-7` as "not an instance id", which is a
        # different and wrong complaint; caught by
        # test_an_unexpandable_instance_range_says_it_will_match_nothing.
        bad = [t for t in inst_tokens
               if not (_RANGE_RE.match(t) or _ID_RE.match(t))]
        if bad:
            raise _instance_shape_error("--instances", bad)
        note = ("instance/component filters NOT validated: this capture has no "
                "instance_map.json instance list")
        if comp_tokens:
            # STRONGER than "cannot be expanded": without the map EVERY row's
            # `component_name` is null (it can only come from the map), so this
            # filter is guaranteed to select nothing at all — literal names
            # included, not just globs. Saying only "patterns cannot be
            # expanded" here would let a literal `--components Blocks` read as
            # working while it silently kept zero rows.
            note += (f" — --components {comp_tokens} will match NOTHING: with "
                     "no map every row's component_name is null, so no name can "
                     "match")
        ranges = sorted({t for t in inst_tokens if _RANGE_RE.match(t)})
        if ranges:
            note += (f" — --instances ranges {ranges} cannot be expanded "
                     "(there is no universe to expand them against) and will "
                     "match nothing")
        notes.append(note)
        # Pre-validation behaviour, one shape per dimension: component NAMES
        # pass through as typed, exactly like actors. Instance IDS are CAST TO
        # INT, because `instance_id` is an int on every row and a string token
        # can never equal one — `--instances 5` would keep zero rows at exit 0,
        # the silent-empty-dataset defect this whole validation exists to kill.
        keep_instances = {int(t) for t in inst_tokens if _ID_RE.match(t)}
        keep_components = set(comp_tokens)
    elif imap_instances:
        if inst_tokens:
            found, exp = _resolve_instance_tokens(
                "--instances", inst_tokens, set(imap_instances))
            notes.extend(exp)
            keep_instances = set(found)
        if comp_tokens:
            valid_components = {e.get("component_name")
                                for e in imap_instances.values()}
            found, exp = _resolve_component_tokens(
                "--components", comp_tokens, valid_components)
            notes.extend(exp)
            keep_components = set(found)

    # An output directory should say both what was ASKED FOR and what it MEANT.
    #
    # ``classes``/``actors``/``exclude_*`` KEEP THEIR ORIGINAL MEANING — the raw
    # tokens the caller passed, comma-split. They meant that before patterns
    # existed and they mean it still; an existing key must not change meaning
    # under a feature that was specified as additive, and the first cut of this
    # feature silently turned `--classes 14` from `["14"]` into `["Car"]`.
    #
    # Each gains a ``*_resolved`` sibling: THE PUBLISHED MIRROR OF WHAT ``_keep``
    # TESTS, taken from that very set rather than re-derived beside it. A
    # parallel computation is not a witness — the record and the set drifted
    # apart in the first cut and no test could see it, because every positive
    # assertion looked at the record and every assertion on the set was negative.
    # `--actors 'Cylinder_00*'` is unreadable six months later without the 56
    # names it stood for, and the 56 names alone hide that a pattern was used.
    #
    # When a dimension could not be validated (no class_list / no instance_map)
    # the sets hold the raw tokens, so the mirror does too — no special case.
    record = {
        "classes": cls_tokens,
        "classes_resolved": sorted(keep_classes),
        "exclude_classes": excluded_cls_tokens,
        "exclude_classes_resolved": sorted(excluded_classes),
        "actors": act_tokens,
        "actors_resolved": sorted(keep_actors),
        "exclude_actors": excluded_act_tokens,
        "exclude_actors_resolved": sorted(excluded_actors),
        "instances": inst_tokens,
        "instances_resolved": sorted(keep_instances),
        "components": comp_tokens,
        "components_resolved": sorted(keep_components),
    }
    return _Filters(classes=keep_classes, exclude_classes=excluded_classes,
                    actors=keep_actors, exclude_actors=excluded_actors,
                    instances=keep_instances, components=keep_components,
                    record=record, notes=notes)


# ── filtering ──────────────────────────────────────────────────────────────

def _keep(ann: dict, *, exclude_actors: set, exclude_classes: set,
          classes: set, min_pixels: int, actors: set = frozenset(),
          min_bbox_area: int = 0, instances: set = frozenset(),
          components: set = frozenset()) -> bool:
    """Test one row against the filters: AND across flags; OR within one.

    Excludes are tested BEFORE the allow-lists and return immediately, so an
    exclusion beats an inclusion.

    `actors` and `classes` are INDEPENDENT allow-lists, not alternatives: class
    lives on the COMPONENT, actor on the object that owns it, and on the
    2026-08-20 series0 capture 618 of 808 actors span more than one class
    (`Vehicle_run1` carries ForkLift + ForkLiftForks + Pallet). So `--actors X`
    alone keeps every component of X, and isolating one object's one part is
    `--actors X --classes Y` — which this AND already gives without new logic.

    `instances` and `components` are two more independent axes on the same row.
    `instance_id` is the only UNIQUE per-object identity here; `component_name`
    is a role name that repeats across actors, so it selects a KIND of part
    across the whole scene. A row whose `component_name` is null (a raster id
    `instance_map` does not carry) is never selected by `components`: it has no
    name to match, and matching it on the empty string would widen the filter
    instead of narrowing it — the same defect `_assert_class_names_are_filterable`
    exists to prevent one universe over.
    """
    if min_pixels and (ann.get("pixels") or 0) < min_pixels:
        return False
    if min_bbox_area and ann.get("bbox_2d") is not None:
        x0, y0, x1, y1 = ann["bbox_2d"]
        if (x1 - x0) * (y1 - y0) < min_bbox_area:
            return False
    if ann.get("actor_name") in exclude_actors:
        return False
    # A row with NO class_id has no id to match. `str(None)` would otherwise be
    # "None", which collides with the class literally NAMED "None" that BOTH
    # known palettes carry at id 0 — so `--classes 0` (resolving to {"0",
    # "None"}) would keep every id-less row. Unreachable on either capture
    # today (both always carry class_id); one line to close (F5).
    cid = "" if ann.get("class_id") is None else str(ann["class_id"])
    if cid in exclude_classes or (ann.get("class_name") or "") in exclude_classes:
        return False
    if classes and not (cid in classes or (ann.get("class_name") or "") in classes):
        return False
    if actors and (ann.get("actor_name") or "") not in actors:
        return False
    if instances and ann.get("instance_id") not in instances:
        return False
    if components and (ann.get("component_name") or "") not in components:
        return False
    return True
