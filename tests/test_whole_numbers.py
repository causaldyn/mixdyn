"""A count given as a NumPy integer reads as the `int` it holds.

Every public function, method and class that checks a whole number it takes, a count, a length, a
period, an index or a seed, and the cheap ones that hand theirs on, is called once with NumPy
integers and once with Python's, and returns the same to the bit, its types too: no NumPy scalar
is held past the boundary that reads it. The fits whose draws and chains no check reads, as
`fit_bayes`'s and `fit_dlm`'s, are not called twice. A bool, a float and a NumPy bool are not
whole numbers, though Python reads `True` as 1.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest

from gs_worlds import WORLDS as TESTED
from margin_worlds import PARITY
from mixdyn import NATIONAL, Channel, MediaPanel
from mixdyn._whole import whole
from mixdyn.calibration import lift_table, read_lift_table
from mixdyn.decisions import (
    GeoLimits,
    Range,
    Scenario,
    compare_scenarios,
    media_difference,
    plan_anchored_margins,
    plan_breakdown,
    plan_cvar,
    plan_flighting,
    plan_geos,
    plan_margins,
    plan_pooled_geos,
    plan_posterior,
    plan_robust,
    plan_table,
    readings,
    stacked_readings,
    worths,
)
from mixdyn.decisions.posterior import Readings
from mixdyn.experiments import (
    GeoDesign,
    GeoTest,
    GroupNoise,
    PlaceboNoise,
    Refit,
    Within,
    assign,
    audit_power,
    carryover_order,
    choose_tests,
    designs,
    pair_geos,
    power,
    read_did,
    read_pairs,
    read_switchback,
    read_synthetic_control,
    read_tbr,
    seesaw,
    stratified_design,
    switchback_design,
    value_of_tests,
)
from mixdyn.models import (
    decompose_dlm,
    fit_pooled_geos,
    forecast_dlm,
    forecast_draws,
    search_media,
)
from mixdyn.models.bayes_mmm import (
    BayesFit,
    BayesMedia,
    BayesSpec,
    RoiPrior,
    UniformStart,
    fit_bayes,
    forecast_bayes,
    holdout_bayes,
)
from mixdyn.models.dlm_choice import within
from mixdyn.transforms import (
    Geometric,
    Hill,
    HillShape,
    TanhShape,
    Transform,
    channel,
    robyn_weibull,
)
from test_dlm_media import COARSE, EFFECTS, alone, fitted, one_channel, panel, signed
from test_lift_tables import GEO_LIFT_TABLE, PANEL
from test_nested import TV_ON_SEARCHES, mediation_world
from test_roundtrip import SHORT, geo_panel, identical
from test_scenarios import HORIZON, draws, history, plan
from test_scored import go_darks, national, ranges

type Whole = Callable[[int], int]
"""How a case writes a whole number: as Python's `int`, or as a NumPy integer."""


def numpy_int(n: int) -> int:
    """`n` as a NumPy integer, typed as the `int` it stands for."""
    return cast("int", np.int64(n))


def assert_alike(case: Callable[[Whole], Any]) -> None:
    assert identical(case(numpy_int), case(int)) == []


# ------------------------------------------------------------------------------------ the reader


@pytest.mark.parametrize(
    "value", [np.int64(3), np.int32(3), np.uint8(3), np.intp(3), np.array(3), 3]
)
def test_an_integer_of_any_kind_reads_as_a_python_int(value: Any) -> None:
    read = whole(value)
    assert read == 3
    assert type(read) is int


@pytest.mark.parametrize(
    "value", [True, False, np.True_, np.False_, 3.0, np.float64(3.0), "3", None, np.array([3])]
)
def test_what_is_not_a_whole_number_reads_as_none(value: Any) -> None:
    assert whole(value) is None


def test_a_bool_is_still_refused_where_a_count_is_read() -> None:
    with pytest.raises(ValueError, match="horizon must be a positive integer, got True"):
        forecast_dlm(fitted(), True, {})
    with pytest.raises(ValueError, match=r"horizon must be a positive integer, got np\.True_"):
        forecast_dlm(fitted(), cast("int", np.True_), {})


# ----------------------------------------------------------------------- a Bayesian fit's readers


@dataclasses.dataclass(frozen=True)
class Posterior:
    panel: MediaPanel
    fit: BayesFit
    read: Readings
    current: np.ndarray
    limits: dict[Channel, Range]

    @property
    def budget(self) -> float:
        return 4.0 * float(self.current.sum())

    @property
    def plan(self) -> dict[str, np.ndarray]:
        return {"tv": np.full(4, 50.0), "search": np.full(4, 30.0)}


@pytest.fixture(scope="module")
def posterior() -> Posterior:
    panel = mediation_world()
    spec = BayesSpec((BayesMedia("tv", RoiPrior(0.0, 1.0)), BayesMedia("search")))
    fit = fit_bayes(panel, NATIONAL, spec, seed=3, estimates={"tv": [TV_ON_SEARCHES]}, **SHORT)
    current = panel.spend[0, -4:].mean(axis=0)
    limits = {
        c: Range(0.5 * float(x), 2.0 * float(x))
        for c, x in zip(panel.channels, current, strict=True)
    }
    return Posterior(panel, fit, readings(fit, draws=10), current, limits)


def _candidates(p: Posterior, n: Whole) -> tuple[Any, ...]:
    return designs(
        p.panel,
        NATIONAL,
        p.panel.channels[:1],
        GroupNoise(5.0),
        when=Within(n(p.panel.dates.size - 8)),
        multipliers=(0.0, 2.0),
        durations=(n(2),),
        cooldown=n(2),
        shares=(0.2,),
    )


POSTERIOR: dict[str, Callable[[Posterior, Whole], Any]] = {
    "readings": lambda p, n: readings(p.fit, draws=n(10)),
    "stacked_readings": lambda p, n: stacked_readings([p.fit, p.fit], draws=n(10)),
    "Readings": lambda p, n: dataclasses.replace(p.read, length=n(p.read.length)),
    "worths": lambda p, n: worths(p.panel, NATIONAL, p.read, n(4), p.limits, grid=n(16)),
    "plan_posterior": lambda p, n: plan_posterior(
        p.panel, NATIONAL, p.read, p.budget, n(4), p.limits, grid=n(64)
    ),
    "plan_table": lambda p, n: plan_table(
        p.panel, NATIONAL, p.read, 1.1 * p.current, n(4), limits=p.limits
    ),
    "plan_breakdown": lambda p, n: plan_breakdown(p.panel, NATIONAL, p.read, 1.1 * p.current, n(4)),
    "plan_cvar": lambda p, n: plan_cvar(
        p.panel, NATIONAL, p.read, p.budget, n(4), p.limits, against=p.current, draws=n(10)
    ),
    "plan_robust": lambda p, n: plan_robust(
        p.panel, NATIONAL, p.read, p.budget, n(4), p.limits, scale=1.1, grid=n(32)
    ),
    "plan_flighting": lambda p, n: plan_flighting(
        p.panel, NATIONAL, p.read, p.budget, n(4), p.limits
    ),
    "plan_flighting at a draw": lambda p, n: plan_flighting(
        p.panel, NATIONAL, p.read, p.budget, 4, p.limits, reading=n(3)
    ),
    "forecast_bayes": lambda p, n: forecast_bayes(p.fit, n(4), p.plan, draws=n(10), seed=n(1)),
    "compare_scenarios": lambda p, n: compare_scenarios(
        p.fit,
        [Scenario("now", p.plan), Scenario("more", {k: 2.0 * v for k, v in p.plan.items()})],
        baseline="now",
        horizon=n(4),
        draws=n(10),
        seed=n(1),
    ),
    "BayesFit.channel_draws": lambda p, n: p.fit.channel_draws(n(5)),
    "BayesSpec": lambda p, n: BayesSpec(p.fit.spec.media, kernel=n(8)),
    "designs": _candidates,
    "seesaw": lambda p, n: seesaw(
        p.panel,
        NATIONAL,
        p.panel.channels[:1],
        GroupNoise(5.0),
        when=Within(n(p.panel.dates.size - 12)),
        block=n(2),
        blocks=n(4),
        cooldown=n(2),
        shares=(0.2,),
    ),
    "value_of_tests": lambda p, n: value_of_tests(
        p.panel,
        NATIONAL,
        p.read,
        _candidates(p, n),
        p.budget,
        n(4),
        p.limits,
        seed=n(1),
        draws=n(8),
        grid=n(16),
    ),
    "choose_tests": lambda p, n: choose_tests(
        p.panel,
        NATIONAL,
        p.read,
        _candidates(p, n),
        p.budget,
        n(4),
        p.limits,
        test_budget=1e9,
        seed=n(1),
        draws=n(8),
        exhaustive=n(256),
        grid=n(16),
    ),
    "Refit": lambda p, n: Refit(n(2), lambda _: p.read).draws,
}


@pytest.mark.parametrize("case", POSTERIOR)
def test_a_posterior_s_reader_reads_a_numpy_integer_as_the_int_it_holds(
    posterior: Posterior, case: str
) -> None:
    assert_alike(lambda n: POSTERIOR[case](posterior, n))


def test_a_holdout_reads_a_numpy_integer_as_the_int_it_holds(posterior: Posterior) -> None:
    def held(n: Whole) -> Any:
        return holdout_bayes(
            posterior.panel,
            NATIONAL,
            posterior.fit.spec,
            periods=n(6),
            seed=n(5),
            chains=n(2),
            warmup=n(60),
            draws=n(40),
            start=UniformStart(),
        )

    assert_alike(held)


# -------------------------------------------------------------- the dynamic linear model's readers


def _plan(columns: Any) -> dict[str, np.ndarray]:
    return {e.column: np.full(4, 30.0) for e in columns}


def _over_one_geo(n: Whole) -> Any:
    current = panel().spend[0, -8:].mean(axis=0)
    cells = {
        (NATIONAL, c): Range(0.5 * float(x), 2.0 * float(x))
        for c, x in zip(panel().channels, current, strict=True)
    }
    responses = {NATIONAL: {Channel(k): v for k, v in fitted().channels().items()}}
    return plan_geos(panel(), responses, 8.0 * float(current.sum()), n(8), GeoLimits(cells=cells))


DLM: dict[str, Callable[[Whole], Any]] = {
    "decompose_dlm": lambda n: decompose_dlm(fitted(), draws=n(20), seed=n(3)),
    "decompose_dlm, signed": lambda n: decompose_dlm(signed(), draws=n(20), seed=n(3)),
    "DlmFit.channels": lambda n: fitted().channels(at=n(50)),
    "forecast_dlm": lambda n: forecast_dlm(fitted(), n(4), _plan(fitted().spec.effects)),
    "forecast_draws": lambda n: forecast_draws(
        fitted(), n(4), _plan(fitted().spec.effects), n(10), n(1)
    ),
    "DlmChoice.readings": lambda n: alone(fitted()).readings(n(10), n(1)),
    "DlmChoice.forecast": lambda n: alone(fitted()).forecast(
        n(4), _plan(fitted().spec.effects), n(10), n(1)
    ),
    "TransformGrid.refined": lambda n: COARSE.refined(n(1)),
    "search_media": lambda n: search_media(
        panel(), NATIONAL, one_channel("tv"), COARSE, EFFECTS, refinements=n(0), fitted=n(1)
    ),
    "within": lambda n: within(np.array([0.0, -0.5, -4.0]), n(1), 0.9),
    "Transform": lambda n: Transform(0.6, 120.0, TanhShape(), n(8)),
    "channel": lambda n: channel(Geometric(0.5), Hill(1.5, 0.5), 80.0, 2.0, n(8)),
    "robyn_weibull": lambda n: robyn_weibull(1.5, 0.5, n(8)),
    "plan_geos": lambda n: _over_one_geo(n),
    "media_difference": lambda n: media_difference(
        draws(1), history(1), plan(1), plan(2), n(HORIZON)
    ),
    "lift_table": lambda n: lift_table(
        PANEL,
        read_lift_table(PANEL, GEO_LIFT_TABLE, periods=4, cooldown=2),
        periods=n(4),
        cooldown=n(2),
    ),
    "read_lift_table": lambda n: read_lift_table(
        PANEL, GEO_LIFT_TABLE, periods=n(4), cooldown=n(2)
    ),
}


@pytest.mark.parametrize("case", DLM)
def test_a_model_s_reader_reads_a_numpy_integer_as_the_int_it_holds(case: str) -> None:
    assert_alike(DLM[case])


# ----------------------------------------------------------------- the scored rules' planners


def _over_geos(n: Whole) -> Any:
    geos = geo_panel()
    current = geos.spend[:, -8:].mean(axis=1)
    limits = GeoLimits(
        cells={
            (geo, c): Range(0.5 * float(current[g, j]), 2.0 * float(current[g, j]))
            for g, geo in enumerate(geos.geos)
            for j, c in enumerate(geos.channels)
        }
    )
    return plan_pooled_geos(geos, {}, None, n(8), limits, kernel=n(4))


SCORED: dict[str, Callable[[Whole], Any]] = {
    "plan_margins": lambda n: plan_margins(
        national(PARITY[0]), None, n(13), ranges(PARITY[0]), kernel=n(PARITY[0]["kernel_length"])
    ),
    "plan_anchored_margins": lambda n: plan_anchored_margins(
        national(TESTED[0]),
        go_darks(TESTED[0]),
        None,
        n(13),
        ranges(TESTED[0]),
        kernel=n(PARITY[0]["kernel_length"]),
    ),
    "plan_pooled_geos": _over_geos,
    "fit_pooled_geos": lambda n: fit_pooled_geos(geo_panel(), {}, n(4)),
}


@pytest.mark.parametrize("case", SCORED)
def test_a_scored_rule_reads_a_numpy_integer_as_the_int_it_holds(case: str) -> None:
    assert_alike(SCORED[case])


# ---------------------------------------------------------------------- the experiments' designs


def _test(geos: MediaPanel) -> GeoTest:
    planned = np.full(8, 50.0)
    return GeoTest(
        Channel("tv"),
        geos.geos[0::2],
        geos.geos[1::2],
        geos.dates[36],
        geos.dates[39],
        np.r_[planned[:4], 2.0 * planned[4:]],
        planned,
        4,
    )


def _switchback(n: Whole) -> Any:
    return switchback_design(geo_panel(geos=2).dates, n(4), n(1), seed=n(1))


def _switched(read: Callable[[np.ndarray, np.ndarray, Any], Any]) -> Any:
    design = switchback_design(geo_panel(geos=2).dates, 4, 1, seed=1)
    spend = np.where(np.repeat(design.on, 4), 100.0, 0.0)
    return read(geo_panel(geos=2).kpi, spend, design)


SIX = geo_panel(geos=6, weeks=40)
TWELVE = geo_panel(geos=12, weeks=40)
PAIRS = list(zip(TWELVE.geos[0::2], TWELVE.geos[1::2], strict=True))
LIFTS = np.array([0.0, 0.1])

EXPERIMENTS: dict[str, Callable[[Whole], Any]] = {
    "GeoDesign": lambda n: GeoDesign((n(0), n(2)), (n(1),)),
    "pair_geos": lambda n: pair_geos(np.arange(6.0), size=n(2)),
    "assign": lambda n: assign(pair_geos(np.arange(6.0)), n(1)),
    "power": lambda n: power(
        SIX.kpi, assign(pair_geos(np.arange(6.0)), 1), n(4), LIFTS, pre=n(24), reps=n(5), seed=n(1)
    ),
    "audit_power": lambda n: audit_power(
        SIX.kpi, assign(pair_geos(np.arange(6.0)), 1), n(2), LIFTS, pre=n(16)
    ),
    "stratified_design": lambda n: stratified_design(
        SIX.kpi, n(2), pre=n(16), seed=n(1), candidates=n(20), size=n(2)
    ),
    "read_did": lambda n: read_did(SIX, _test(SIX), warmup=n(8), seed=n(1)),
    "read_tbr": lambda n: read_tbr(SIX, _test(SIX), warmup=n(8), seed=n(1)),
    "read_synthetic_control": lambda n: read_synthetic_control(SIX, _test(SIX), blank=n(8)),
    "read_pairs": lambda n: read_pairs(TWELVE, _test(TWELVE), PAIRS, seed=n(1)),
    "switchback_design": _switchback,
    "SwitchbackDesign": lambda n: dataclasses.replace(
        _switchback(int), block=n(4), washout=n(1), seed=n(1)
    ),
    "read_switchback": lambda n: _switched(
        lambda kpi, spend, design: read_switchback(kpi, spend, design, burn_in=n(1))
    ),
    "carryover_order": lambda n: _switched(
        lambda kpi, _, design: carryover_order(kpi, design, order=n(1))
    ),
    "GroupNoise.se": lambda n: GroupNoise(5.0).se(n(4), 0.2),
    "GroupNoise.covariance": lambda n: GroupNoise(5.0).covariance(n(4), 0.2),
    "PlaceboNoise": lambda n: PlaceboNoise(np.sin(np.arange(40.0)), pre=n(8)).se(n(4), 0.2),
}


@pytest.mark.parametrize("case", EXPERIMENTS)
def test_an_experiment_s_design_reads_a_numpy_integer_as_the_int_it_holds(case: str) -> None:
    assert_alike(EXPERIMENTS[case])


def test_a_count_stays_a_count_where_the_class_holds_it() -> None:
    """A class that holds a count holds Python's `int`, not the NumPy integer it was given."""
    held = [
        Transform(0.6, 120.0, HillShape(1.5), numpy_int(8)).length,
        GeoDesign((numpy_int(0),), (numpy_int(1),)).treated[0],
        PlaceboNoise(np.sin(np.arange(40.0)), pre=numpy_int(8)).pre,
        _switchback(numpy_int).block,
        _switchback(numpy_int).seed,
    ]
    assert [type(x) for x in held] == [int] * len(held)
