"""Guard: the published field reference must not drift from the code.

The repo's FIRST doc-guard test. It exists because of the third lesson of the 2026-08-19 ML-label-export work —
a requirement stated in prose is enforced by nothing. `TECHNICAL.md` is written to
be consumed by a later documentation effort; a silently
stale source is worse than no source, so adding a row key without documenting it
turns the suite red.

SCOPE, deliberately narrow (owner call 2026-08-20): the annotation-row keys
only — however many ``_ROW_KEYS`` holds — not all 87 documented fields. The row
IS the product and the set a consumer's code breaks on; the index/summary/header
fields move far less often and a stale line there is an annoyance, not a broken
pipeline.

The count is deliberately NOT restated here. This docstring said "the 17
annotation-row keys" and went stale the moment ``component_name`` made it 18 —
a number that no longer names what it names, in the file whose whole job is
catching exactly that.
"""
import re
from pathlib import Path

from rsforge.fusion.annotate_rows import _ROW_KEYS

DOC = Path(__file__).resolve().parents[1] / "src" / "rsforge" / "fusion" / "TECHNICAL.md"
HEADING = "### Annotation row fields"


def _documented_row_fields() -> list[str]:
    """Field names from the first column of the table under HEADING.

    Stops at the next heading so a later table cannot silently contribute names.
    """
    text = DOC.read_text()
    assert HEADING in text, f"{DOC.name} lost its {HEADING!r} section"
    after = text.split(HEADING, 1)[1]
    section = re.split(r"\n#{1,3} ", after, maxsplit=1)[0]
    names = []
    for line in section.splitlines():
        m = re.match(r"\|\s*`([a-z_0-9]+)`\s*\|", line)
        if m:
            names.append(m.group(1))
    return names


def test_technical_md_documents_exactly_the_annotation_row_keys():
    """Every row key documented, nothing documented that no longer exists."""
    documented = _documented_row_fields()
    assert documented, "no field rows parsed — the table shape changed"
    missing = [k for k in _ROW_KEYS if k not in documented]
    extra = [k for k in documented if k not in _ROW_KEYS]
    assert not missing, f"row keys missing from {DOC.name}: {missing}"
    assert not extra, f"{DOC.name} documents fields that no longer exist: {extra}"


def test_documented_field_order_matches_the_emitted_order():
    """The table reads in emission order, so a reader can follow a real record."""
    assert _documented_row_fields() == list(_ROW_KEYS)
