"""The decision document of every planner, `mixdyn.decision` version 2 (`mixdyn.api`, ADR 0105).

Each of the seven plan types has a plan built by hand from a fixed seed, so every number has all
its bits, and a golden document and page under `tests/golden/decision_v2/`: the document is
`dumps`'s text, every number written to the last bit, and each number on it is the plan's own,
compared bit by bit. A reliability entry enters only by a name `RELIABILITY` lists, whose records
are in the repository and measure what the registry states; a version 1 document still reads.
After a change that moves a golden file on purpose, write them again from the tree's root:

    PYTHONPATH=src:tests python tests/test_decision_v2.py
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import math
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

import readme_record
from mixdyn import NATIONAL, Cadence, Channel, Geo, MediaPanel, Revenue
from mixdyn.api import (
    DECISION,
    DECISION_V2,
    RELIABILITY,
    Compute,
    Decision,
    DecisionV2,
    Event,
    GainInterval,
    Reliability,
    SchemaError,
    Search,
    Spend,
    Unfilled,
    decision_v2,
    dumps,
    loads,
    render_v2,
)
from mixdyn.api.serialize import load, save
from mixdyn.decisions import (
    CvarPlan,
    FlightPlan,
    GeoPlan,
    MarginPlan,
    PooledGeoPlan,
    PosteriorPlan,
    Range,
    RobustPlan,
    plan_cvar,
    plan_flighting,
    plan_posterior,
    plan_robust,
)
from mixdyn.decisions import posterior as posterior_module
from mixdyn.decisions.posterior import _searched
from mixdyn.decisions.scored import ANCHORED_FLOORED, ANCHORED_HELD, GEO_EB, MARGIN_HELD
from test_factsheet import _in_order, _keys, _panel, _readings

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).parent / "golden" / "decision_v2"
V1 = Path(__file__).parent / "golden" / "decision_v1.json"
TV, SEARCH = Channel("tv"), Channel("search")
NORTH, SOUTH = Geo("north"), Geo("south")
MARGIN_COVERAGE = "margin held: the 90 % gain interval's coverage on M4's and M5's worlds"


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(20261210 + seed)


def _pair(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(10.0, 90.0, 2)


def _posterior() -> PosteriorPlan:
    rng = _rng(1)
    return PosteriorPlan(
        channels=(TV, SEARCH),
        periods=4,
        spend=_pair(rng),
        current=_pair(rng),
        budget=float(rng.uniform(300.0, 400.0)),
        gain=float(rng.uniform(400.0, 500.0)),
        current_gain=float(rng.uniform(400.0, 500.0)),
        grid=64,
        unidentified=(SEARCH,),
        stopped="closed",
        limit=None,
        gap=float(rng.uniform(0.0, 1e-7)),
    )


def _cvar() -> CvarPlan:
    rng = _rng(2)
    return CvarPlan(
        channels=(TV, SEARCH),
        periods=4,
        spend=_pair(rng),
        against=_pair(rng),
        budget=float(rng.uniform(300.0, 400.0)),
        level=0.1,
        gain=rng.normal(5.0, 3.0, 8),
        cvar=float(rng.uniform(0.0, 2.0)),
        bound=float(rng.uniform(2.0, 3.0)),
        stopped="cap",
        limit="rounds",
        gap=float(rng.uniform(0.0, 1.0)),
    )


def _robust() -> RobustPlan:
    rng = _rng(3)
    return RobustPlan(
        channels=(TV, SEARCH),
        periods=4,
        spend=_pair(rng),
        against=_pair(rng),
        budget=float(rng.uniform(300.0, 400.0)),
        scale=1.1,
        gain=float(rng.uniform(1.0, 5.0)),
        worst=float(rng.uniform(-1.0, 1.0)),
        grid=64,
        stopped="cap",
        limit="max_boxes",
        gap=float(rng.uniform(0.0, 1.0)),
    )


def _flight() -> FlightPlan:
    rng = _rng(4)
    schedule = rng.uniform(10.0, 90.0, (4, 2))
    return FlightPlan(
        channels=(TV, SEARCH),
        periods=4,
        budget=float(schedule.sum()),
        reading="median",
        level=0.9,
        schedule=schedule,
        continuous=_pair(rng),
        current=_pair(rng),
        gains=rng.uniform(400.0, 500.0, (3, 8)),
        expected=rng.uniform(400.0, 500.0, 3),
        intervals=np.sort(rng.uniform(400.0, 500.0, (3, 2)), axis=1),
        edge=rng.normal(0.0, 1.0, 8),
        edge_interval=np.sort(rng.normal(0.0, 1.0, 2)),
        worth=float(rng.uniform(900.0, 1000.0)),
        bound=float(rng.uniform(1000.0, 1001.0)),
        stopped="cap",
        limit="local",
        tolerance=1e-9,
        recommendation="flighted",
    )


def _geo() -> GeoPlan:
    rng = _rng(5)
    return GeoPlan(
        geos=(NORTH, SOUTH),
        channels=(TV, SEARCH),
        periods=4,
        spend=rng.uniform(10.0, 90.0, (2, 2)),
        current=rng.uniform(10.0, 90.0, (2, 2)),
        budget=float(rng.uniform(600.0, 800.0)),
        gain=float(rng.uniform(800.0, 900.0)),
        current_gain=float(rng.uniform(800.0, 900.0)),
        shortfall=float(rng.uniform(0.0, 1e-6)),
        price=float(rng.uniform(0.5, 1.5)),
        geo_prices=MappingProxyType({NORTH: 0.0, SOUTH: 0.0}),
        channel_prices=MappingProxyType({TV: 0.0, SEARCH: 0.0}),
        unidentified=((SOUTH, TV),),
        stopped="closed",
        limit=None,
    )


def _margin(record: str | None = MARGIN_HELD, periods: int = 13) -> MarginPlan:
    rng = _rng(6)
    current = _pair(rng)
    gain = float(rng.uniform(10.0, 50.0))
    return MarginPlan(
        channels=(TV, SEARCH),
        periods=periods,
        spend=_pair(rng),
        current=current,
        budget=periods * float(current.sum()),
        margins=_pair(rng) / 30.0,
        cov=np.diag(_pair(rng) / 1e3),
        gain=gain,
        interval=(gain - float(rng.uniform(5.0, 9.0)), gain + float(rng.uniform(5.0, 9.0))),
        held=(),
        record=record,
    )


def _pooled() -> PooledGeoPlan:
    rng = _rng(7)
    return PooledGeoPlan(
        cells=((NORTH, TV), (SOUTH, TV), (None, SEARCH)),
        periods=13,
        spend=rng.uniform(10.0, 90.0, 3),
        current=rng.uniform(10.0, 90.0, 3),
        budget=float(rng.uniform(1000.0, 2000.0)),
        price=float(rng.uniform(0.5, 1.5)),
        record=GEO_EB,
    )


def _geo_panel() -> MediaPanel:
    weeks, rng = 20, _rng(8)
    return MediaPanel(
        dates=np.datetime64("2024-01-01") + np.timedelta64(7, "D") * np.arange(weeks),
        cadence=Cadence.WEEK,
        geos=(NORTH, SOUTH),
        channels=(TV, SEARCH),
        controls=(),
        kpi=rng.uniform(900.0, 1100.0, (2, weeks)),
        kpi_unit=Revenue(),
        spend=rng.uniform(10.0, 90.0, (2, weeks, 2)),
        currency="EUR",
        control_values=np.zeros((2, weeks, 0)),
        filled=np.zeros((2, weeks), dtype=bool),
    )


PLANS = {
    "PosteriorPlan": _posterior,
    "CvarPlan": _cvar,
    "RobustPlan": _robust,
    "FlightPlan": _flight,
    "GeoPlan": _geo,
    "MarginPlan": _margin,
    "PooledGeoPlan": _pooled,
}


def document(kind: str) -> DecisionV2:
    """The decision document of the hand-built plan of type `kind`, with no record beside it."""
    plan = PLANS[kind]()
    panel = _geo_panel() if isinstance(plan, GeoPlan | PooledGeoPlan) else _panel()
    return decision_v2(panel, plan, title=f"a {kind} by hand")


def _expected(plan: Any) -> list[tuple[str, float]]:
    """Each number a document of `plan` prints, with the plan's own value for it, in the
    document's order: the budget, each cell's current and planned spend, the gain's values, the
    interval's ends and the search's gap, and a schedule's spends."""
    out = [("budget", plan.budget)]
    match plan:
        case GeoPlan():
            pairs = [(plan.current[g, c], plan.spend[g, c]) for g in range(2) for c in range(2)]
        case FlightPlan():
            pairs = list(zip(plan.current, plan.continuous, strict=True))
        case CvarPlan() | RobustPlan():
            pairs = list(zip(plan.against, plan.spend, strict=True))
        case _:
            pairs = list(zip(plan.current, plan.spend, strict=True))
    for i, (now, then) in enumerate(pairs):
        out += [(f"cells[{i}].current", now), (f"cells[{i}].planned", then)]
    gains = {
        PosteriorPlan: lambda p: [p.gain, p.current_gain],
        GeoPlan: lambda p: [p.gain, p.current_gain],
        CvarPlan: lambda p: [p.cvar],
        RobustPlan: lambda p: [p.gain, p.worst],
        FlightPlan: lambda p: list(p.expected),
        MarginPlan: lambda p: [p.gain],
        PooledGeoPlan: lambda _: [],
    }[type(plan)](plan)
    out += [(f"gain[{i}]", g) for i, g in enumerate(gains)]
    if isinstance(plan, MarginPlan):
        out += [("interval.low", plan.interval[0]), ("interval.high", plan.interval[1])]
    gap = {
        PosteriorPlan: lambda p: p.gap,
        CvarPlan: lambda p: p.gap,
        RobustPlan: lambda p: p.gap,
        GeoPlan: lambda p: p.shortfall,
        FlightPlan: lambda p: p.bound - p.worth,
    }.get(type(plan))
    if gap is not None:
        out.append(("search.gap", gap(plan)))
    if isinstance(plan, FlightPlan):
        out += [(f"schedule[{t}][{c}]", plan.schedule[t, c]) for t in range(4) for c in range(2)]
    return out


def _printed(decided: DecisionV2) -> list[tuple[str, float]]:
    """Each number the document holds of its plan, as `_expected` orders them."""
    out = [("budget", decided.budget)]
    for i, cell in enumerate(decided.cells):
        out += [(f"cells[{i}].current", cell.current), (f"cells[{i}].planned", cell.planned)]
    if not isinstance(decided.gain, Unfilled):
        out += [(f"gain[{i}]", g) for i, g in enumerate(decided.gain.values.values())]
    if isinstance(decided.interval, GainInterval):
        out += [("interval.low", decided.interval.low), ("interval.high", decided.interval.high)]
    if isinstance(decided.search, Search):
        out.append(("search.gap", decided.search.gap))
    if not isinstance(decided.schedule, Unfilled):
        out += [
            (f"schedule[{t}][{c}]", x)
            for t, row in enumerate(decided.schedule.spend)
            for c, x in enumerate(row)
        ]
    return out


def _labels(value: Any, depth: int) -> list[str]:
    """The line each field of `value` starts on its page, in order, as `render_v2` writes it: a
    field under its name, indented two spaces a level, an item of a tuple after a dash, an
    unfilled field with its reason, and a mapping's keys under it."""
    pad, out = "  " * depth, []
    for f in dataclasses.fields(value):
        item = getattr(value, f.name)
        if isinstance(item, Unfilled):
            out.append(f"{pad}{f.name}: unfilled: {item.reason}")
        elif dataclasses.is_dataclass(item):
            out += [f"{pad}{f.name}:", *_labels(item, depth + 1)]
        elif isinstance(item, tuple | dict | MappingProxyType) and not item:
            out.append(f"{pad}{f.name}: none")
        elif isinstance(item, tuple) and dataclasses.is_dataclass(item[0]):
            out.append(f"{pad}{f.name}:")
            for element in item:
                inner = _labels(element, depth + 2)
                out += [f"{pad}  - {inner[0].lstrip()}", *inner[1:]]
        elif isinstance(item, tuple):
            out += [f"{pad}{f.name}:", *(f"{pad}  - " for _ in item)]
        elif isinstance(item, dict | MappingProxyType):
            out += [f"{pad}{f.name}:", *(f"{pad}  {k}: " for k in item)]
        else:
            out.append(f"{pad}{f.name}: ")
    return out


def _bits(pairs: list[tuple[str, Any]]) -> list[tuple[str, str]]:
    return [(where, float(x).hex()) for where, x in pairs]


@pytest.mark.parametrize("kind", PLANS)
def test_each_plan_type_s_document_is_its_golden_document_and_page(kind: str) -> None:
    decided = document(kind)
    text = dumps(decided, DECISION_V2)
    assert text == (GOLDEN / f"{kind}.json").read_text(encoding="utf-8").rstrip("\n")
    assert render_v2(decided) == (GOLDEN / f"{kind}.txt").read_text(encoding="utf-8")
    assert decided.plan == kind


@pytest.mark.parametrize("kind", PLANS)
def test_every_number_a_document_prints_is_the_plan_s_own_to_the_last_bit(kind: str) -> None:
    """As built and as read back from its golden document."""
    plan = PLANS[kind]()
    expected = _bits(_expected(plan))
    assert _bits(_printed(document(kind))) == expected
    golden = (GOLDEN / f"{kind}.json").read_text(encoding="utf-8")
    assert _bits(_printed(loads(golden, DECISION_V2))) == expected


@pytest.mark.parametrize("kind", PLANS)
def test_every_field_is_on_the_page_in_the_document_and_saved(kind: str, tmp_path: Path) -> None:
    decided = document(kind)
    page = render_v2(decided)
    assert page.splitlines()[0] == "decisionv2"
    assert _in_order(page, _labels(decided, 0)) == []
    text = dumps(decided, DECISION_V2)
    assert _keys(decided, json.loads(text)["data"], "data") == []
    assert loads(text, DECISION_V2) == decided
    save(decided, tmp_path / "decision")
    assert load(tmp_path / "decision") == decided


def test_every_field_is_named_in_its_class_s_docstring() -> None:
    seen: set[tuple[type, str]] = set()

    def visit(value: Any) -> None:
        for f in dataclasses.fields(value):
            seen.add((type(value), f.name))
            item = getattr(value, f.name)
            for element in item if isinstance(item, tuple) else (item,):
                if dataclasses.is_dataclass(element):
                    visit(element)

    for kind in PLANS:
        visit(document(kind))
    unnamed = {f"{c.__name__}.{n}" for c, n in seen if f"`{n}`" not in (c.__doc__ or "")}
    assert sorted(unnamed) == []


def test_only_margin_held_s_interval_enters_and_with_its_measured_coverage() -> None:
    """`margin held`'s interval passed its record on M4's and M5's worlds together, and enters
    with the coverage read there; every other planner's page carries no reliability, and states
    why its interval is left out."""
    held = document("MarginPlan")
    plan = _margin()
    assert held.interval == GainInterval(0.9, *plan.interval)
    (entry,) = held.reliability
    assert entry.name == MARGIN_COVERAGE
    assert entry.basis == RELIABILITY[MARGIN_COVERAGE]
    assert held.record == MARGIN_HELD
    for kind in set(PLANS) - {"MarginPlan"}:
        other = document(kind)
        assert other.reliability == ()
        assert isinstance(other.interval, Unfilled)
    assert document("PooledGeoPlan").gain == Unfilled("the rule claims no gain (ADR 0090)")


def test_a_margin_rule_s_interval_is_left_out_where_its_record_failed_or_did_not_read_it() -> None:
    panel = _panel()
    floored = decision_v2(panel, _margin(ANCHORED_FLOORED), title="t")
    assert floored.reliability == ()
    assert isinstance(floored.interval, Unfilled)
    assert "3427 of 5368 worlds (0.638)" in floored.interval.reason
    for record in (ANCHORED_HELD, None):
        unread = decision_v2(panel, _margin(record), title="t")
        assert unread.reliability == ()
        assert isinstance(unread.interval, Unfilled)
        assert "no run of the benchmark recorded this setting" in unread.interval.reason
    year = decision_v2(panel, _margin(periods=52), title="t")
    assert year.reliability == ()
    assert isinstance(year.interval, Unfilled)
    assert "plans of 13 weeks at the status quo's budget" in year.interval.reason
    budget = decision_v2(panel, dataclasses.replace(_margin(), budget=1e6), title="t")
    assert budget.reliability == ()


def _arm(arm: str) -> list[list[Any]]:
    """Every world's row of `arm` over M4's and M5's gain readings."""
    rows = []
    for run in ("m4", "m5"):
        reading = json.loads((ROOT / "evidence" / "results" / f"{run}_gain.json").read_text())
        rows += [row for read in reading["reads"] if read["arm"] == arm for row in read["rows"]]
    return rows


def test_every_registered_reliability_has_its_records_in_the_repository() -> None:
    assert RELIABILITY
    for name, basis in RELIABILITY.items():
        assert basis, name
        missing = [path for path in basis if not (ROOT / path).is_file()]
        assert missing == [], name


def test_the_registered_coverage_is_what_the_records_read_and_it_passes_plan_28_s_rule() -> None:
    """The share is the covered worlds' count over the worlds', its interval Clopper and
    Pearson's as the benchmark page's script reads it; the share is in the band 0.88 to 0.95 and
    the mean uplift's Hall interval holds 0, plan 28's rule. `anchored floored`'s fails it, at
    the numbers its refusal states."""
    rows = _arm("margin held")
    covered = sum(1 for row in rows if row[readme_record.COVERED])
    entry = Reliability(MARGIN_COVERAGE, *_entry(MARGIN_COVERAGE))
    assert (covered, len(rows)) == (5374, 6088)
    assert entry.value == covered / len(rows)
    ends = readme_record.clopper_pearson(covered, len(rows))
    assert entry.interval == pytest.approx(ends, rel=1e-12)
    assert 0.88 <= entry.value <= 0.95
    low, high = readme_record.hall_interval([row[readme_record.UPLIFT] for row in rows])
    assert low <= 0.0 <= high
    floored = _arm("anchored floored")
    held = sum(1 for row in floored if row[readme_record.COVERED])
    assert (held, len(floored), round(held / len(floored), 3)) == (3427, 5368, 0.638)


def _entry(name: str) -> tuple[float, tuple[float, float], tuple[str, ...]]:
    entry = document("MarginPlan").reliability[0]
    assert entry.name == name
    return entry.value, entry.interval, entry.basis


def test_an_entry_whose_name_is_not_registered_or_whose_values_differ_is_refused() -> None:
    value, interval, basis = _entry(MARGIN_COVERAGE)
    with pytest.raises(ValueError, match="no reliability RELIABILITY lists"):
        Reliability("probability of improvement", 0.7, (0.6, 0.8), basis)
    with pytest.raises(ValueError, match="registers"):
        Reliability(MARGIN_COVERAGE, 0.95, interval, basis)
    with pytest.raises(ValueError, match="registers"):
        Reliability(MARGIN_COVERAGE, value, interval, ("evidence/results/m4_gain.json",))
    document_ = json.loads(dumps(document("MarginPlan"), DECISION_V2))
    document_["data"]["reliability"][0]["name"] = "probability of improvement"
    with pytest.raises(SchemaError, match=r"data\.reliability\[0\]: Reliability refuses"):
        loads(json.dumps(document_), DECISION_V2)


def _v1() -> Decision:
    unfilled = Unfilled("not recorded by hand")
    plan = _posterior()
    return Decision(
        title="by hand, before version 2",
        geo=str(NATIONAL),
        currency="EUR",
        periods=plan.periods,
        budget=plan.budget,
        gain=plan.gain,
        current_gain=plan.current_gain,
        spend=tuple(
            Spend(str(c), float(a), float(b))
            for c, a, b in zip(plan.channels, plan.current, plan.spend, strict=True)
        ),
        health=unfilled,
        reconciliation=unfilled,
        next_test=unfilled,
        events=(Event(dt.date(2026, 12, 1), "planned"),),
        compute=Compute("cpu", 1.5),
        unidentified=("search",),
    )


def test_a_version_1_document_still_reads_and_writes_the_same() -> None:
    text = V1.read_text(encoding="utf-8").rstrip("\n")
    read = loads(text, DECISION)
    assert read == _v1()
    assert dumps(read, DECISION) == text
    with pytest.raises(SchemaError, match="version 1; this engine reads version 2"):
        loads(text, DECISION_V2)
    with pytest.raises(SchemaError, match="version 2; this engine reads version 1"):
        loads(dumps(document("PosteriorPlan"), DECISION_V2), DECISION)


def test_the_geo_is_the_plan_s_or_the_panel_s_one() -> None:
    panel, geo_panel = _panel(), _geo_panel()
    assert decision_v2(panel, _posterior(), title="t", geo=NATIONAL).cells[0].geo == "national"
    with pytest.raises(ValueError, match="takes no geo"):
        decision_v2(geo_panel, _geo(), title="t", geo=NORTH)
    with pytest.raises(ValueError, match="name the geo the plan is of"):
        decision_v2(geo_panel, _posterior(), title="t")
    with pytest.raises(ValueError, match="the panel has no geo 'east'"):
        decision_v2(geo_panel, _posterior(), title="t", geo=Geo("east"))
    with pytest.raises(ValueError, match="a margin rule plans a panel of one geo"):
        decision_v2(geo_panel, _margin(), title="t", geo=NORTH)
    with pytest.raises(ValueError, match="thresholds"):
        decision_v2(panel, _posterior(), title="t", thresholds={"rhat": 1.2})


def test_a_plan_saved_before_its_search_was_recorded_says_so() -> None:
    bare = dataclasses.replace(_posterior(), stopped=None, limit=None, gap=None)
    decided = decision_v2(_panel(), bare, title="t")
    assert decided.search == Unfilled("the plan was saved before its search's status was recorded")


def _limits(panel: MediaPanel) -> dict[Channel, Range]:
    current = panel.spend[0, -4:].mean(axis=0)
    pairs = zip(panel.channels, current, strict=True)
    return {c: Range(0.5 * float(x), 1.5 * float(x)) for c, x in pairs}


def test_the_planners_plans_read_into_their_documents_number_for_number() -> None:
    """On the tiny world of `test_factsheet`, each planner of one geo's plan as it returns it:
    every number on its document is its own, its search closed, and it reads back the same."""
    panel, readings = _panel(), _readings()
    limits = _limits(panel)
    current = panel.spend[0, -4:].mean(axis=0)
    budget = 4.0 * float(current.sum())
    posterior = plan_posterior(panel, NATIONAL, readings, budget, 4, limits, grid=64)
    plans = [
        posterior,
        plan_cvar(panel, NATIONAL, readings, budget, 4, limits, against=current, draws=16),
        plan_robust(panel, NATIONAL, readings, budget, 4, limits, scale=1.2, grid=64),
        plan_flighting(panel, NATIONAL, readings, budget, 4, limits),
    ]
    for plan in plans:
        decided = decision_v2(panel, plan, title="the tiny world")
        assert _bits(_printed(decided)) == _bits(_expected(plan)), type(plan).__name__
        assert isinstance(decided.search, Search)
        assert decided.reliability == ()
        assert loads(dumps(decided, DECISION_V2), DECISION_V2) == decided
    assert (posterior.stopped, posterior.limit) == ("closed", None)
    assert posterior.gap is not None
    assert math.isfinite(posterior.gap)


def test_a_search_stopped_at_its_cap_states_it_on_the_plan(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """S-shaped means whose search needs more than two boxes: with the cap at two, the search
    stops with its gap open and says so, as it logs."""
    rates = np.tile(np.linspace(0.0, 10.0, 41), (3, 1))
    means = np.vstack([w / (1.0 + np.exp(-(rates[0] - m))) for w, m in ((5, 4), (6, 5), (7, 6))])
    _, _, closed = _searched(rates, means, 12.0, 12.0, 0.0, {})
    assert (closed.stopped, closed.limit) == ("closed", None)
    monkeypatch.setattr(posterior_module, "_BOXES", 2)
    with caplog.at_level(logging.WARNING, logger="mixdyn.decisions.posterior"):
        _, _, capped = _searched(rates, means, 12.0, 12.0, 0.0, {})
    assert (capped.stopped, capped.limit) == ("cap", "max_boxes")
    assert capped.gap > closed.gap
    assert any(message.startswith("the plan stopped at") for message in caplog.messages)


def _write() -> None:
    import jax

    jax.config.update("jax_enable_x64", True)
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for kind in PLANS:
        decided = document(kind)
        (GOLDEN / f"{kind}.json").write_text(dumps(decided, DECISION_V2) + "\n", encoding="utf-8")
        (GOLDEN / f"{kind}.txt").write_text(render_v2(decided), encoding="utf-8")
    V1.write_text(dumps(_v1(), DECISION) + "\n", encoding="utf-8")
    sys.stdout.write(f"wrote {len(PLANS)} golden documents and the version 1 document\n")


if __name__ == "__main__":
    _write()
