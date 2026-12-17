"""docs/sources.md and the data stay in step: every number is listed, and every cited number is verified there."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import NamedTuple

import pytest

from easybite.condition import list_presets, load_condition
from easybite.person import Person
from easybite.values import Sourced, load_defaults

SOURCES_MD = Path(__file__).resolve().parents[1] / "docs" / "sources.md"
HEADER = ("key", "value", "source", "where in the source", "status")
STATUSES = ("verified", "estimate", "definition")


class Row(NamedTuple):
    value: float | tuple[float, ...]
    source: str
    status: str


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _value(text: str) -> float | tuple[float, ...]:
    if text.startswith("[") and text.endswith("]"):
        return tuple(float(x) for x in text[1:-1].split(","))
    return float(text)


def parse_sources_md(path: Path = SOURCES_MD) -> dict[str, Row]:
    """Every row of every table in ``path`` whose header is ``key | value | source | where in the source | status``."""
    rows: dict[str, Row] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and tuple(_cells(lines[i])) == HEADER:
            i += 2                                            # the header and its |---| line
            while i < len(lines) and lines[i].startswith("|"):
                cells = _cells(lines[i])
                assert len(cells) == len(HEADER), f"line {i + 1}: {len(cells)} cells"
                key = cells[0].strip("`")
                assert key not in rows, f"line {i + 1}: {key} listed twice"
                assert cells[4] in STATUSES, f"line {i + 1}: status {cells[4]!r}"
                rows[key] = Row(_value(cells[1]), cells[2], cells[4])
                i += 1
        else:
            i += 1
    return rows


def _walk(node: dict, prefix: str):
    for k, v in node.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, Sourced):
            yield key, v
        elif isinstance(v, dict):
            yield from _walk(v, key)


def all_sourced_numbers() -> list[tuple[str, Sourced]]:
    """Every number of defaults.toml and of every packaged condition preset, by dotted key."""
    numbers = list(_walk(load_defaults(), ""))
    for name in list_presets():
        c = load_condition(name)
        numbers += _walk(c.joint, f"conditions.{name}.joint")
        if isinstance(c.hand_posture, dict):
            numbers += _walk(c.hand_posture, f"conditions.{name}.hand_posture")
    return numbers


def _person_numbers() -> list[tuple[str, Sourced]]:
    """The default person's code constants, listed in sources.md as estimates."""
    defaults = {f.name: f.default for f in dataclasses.fields(Person)}
    return [(f"person.{k}", Sourced(float(defaults[k]), "estimate")) for k in ("height_cm", "weight_kg")]


def _status(source: str) -> str:
    """The status a number's source asks for: ``estimate`` also for ``"estimate (ranks from …)"``.

    That form is an estimate informed by a retrieved source (the joint
    weights: ranks from Kee and Karwowski 2003 mapped by judgement onto the
    model's joints, and for people with these conditions still an estimate,
    spec section 6). It is counted with the estimates, not as a citation.
    """
    if source == "estimate" or (source.startswith("estimate (") and source.endswith(")")):
        return "estimate"
    return source if source == "definition" else "verified"


def _same(a, b) -> bool:
    if isinstance(a, tuple) or isinstance(b, tuple):
        return isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) \
            and all(x == pytest.approx(y) for x, y in zip(a, b))
    return a == pytest.approx(b)


def test_every_cited_number_is_listed_as_verified():
    rows = parse_sources_md()
    cited = [(k, s) for k, s in all_sourced_numbers() if _status(s.source) == "verified"]
    assert cited                                                   # Task 18 verified some
    for key, s in cited:
        assert rows[key].status == "verified", key
        assert _same(rows[key].value, s.value), key


def test_every_number_is_listed():
    assert {k for k, _ in all_sourced_numbers()} <= set(parse_sources_md())


def test_every_row_matches_the_data():
    data = dict(all_sourced_numbers() + _person_numbers())
    for key, row in parse_sources_md().items():
        assert key in data, f"{key} is listed but is not a number of the model"
        s = data[key]
        assert _same(row.value, s.value) and row.source == s.source, key
        assert row.status == _status(s.source), key


def test_parse_reads_only_the_sources_tables(tmp_path):
    md = tmp_path / "s.md"
    md.write_text("\n".join([
        "| model joint | weight |", "|---|---|", "| `elbow_bend` | 1 |", "",
        "| key | value | source | where in the source | status |", "|---|---|---|---|---|",
        "| `a.b` | 2 | estimate | Not checked. | estimate |",
        "| `a.c` | [0.1, 0.2] | Someone 1999 | Table 1 | verified |", "",
        "text | with a bar",
    ]), encoding="utf-8")
    assert parse_sources_md(md) == {"a.b": Row(2.0, "estimate", "estimate"),
                                    "a.c": Row((0.1, 0.2), "Someone 1999", "verified")}


def test_the_joint_weights_are_estimates_informed_by_their_source():
    # Spec section 6: for people with arthritis the weights stay marked "estimate" though they have a citation.
    rows = parse_sources_md()
    weights = {k: s for k, s in all_sourced_numbers() if k.startswith("joints.") and k.endswith(".weight")}
    assert len(weights) == 11
    for key, s in weights.items():
        assert s.source == "estimate (ranks from Kee and Karwowski 2003)", key
        assert rows[key].status == "estimate" and "[KK]" in SOURCES_MD.read_text(encoding="utf-8")
    assert _status("estimate (ranks from Kee and Karwowski 2003)") == "estimate"
    assert _status("Kee and Karwowski 2003") == "verified" and _status("estimate") == "estimate"
