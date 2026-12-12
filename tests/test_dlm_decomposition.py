"""The decomposition's draws against the smoothed decomposition, and its windows by hand.

The world is `seasonal_world`'s history: 156 weeks of `y = 100 + s + 0.5 x + N(0, 1)`, `s` two
harmonics of 52 weeks, so every component's truth is known.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from mixdyn import NATIONAL, Cadence, Channel, MediaPanel, Revenue
from mixdyn.models import (
    DlmDecomposition,
    DlmFit,
    DlmSpec,
    Effect,
    Season,
    Trend,
    decompose_dlm,
    fit_dlm,
)
from seasonal_world import CONTRIBUTION, HISTORY, SEASON, history

SPEC = DlmSpec((Effect("x", 0.95),), trend=Trend(1, 0.95), season=Season(52.0, 2, 0.98))
DRAWS = 4000


@functools.cache
def fit(spec: DlmSpec = SPEC) -> DlmFit:
    return fit_dlm(history(), NATIONAL, spec)


@functools.cache
def decomposition(spec: DlmSpec = SPEC) -> DlmDecomposition:
    return decompose_dlm(fit(spec), draws=DRAWS, seed=20261001)


def within_monte_carlo(draws: np.ndarray, expected: np.ndarray) -> float:
    """The largest standardised gap between the draws' mean and `expected`, period by period."""
    error = draws.std(axis=0) / np.sqrt(draws.shape[0])
    return float(np.max(np.abs(draws.mean(axis=0) - expected) / error))


def test_the_draws_average_to_the_smoothed_decomposition() -> None:
    smoothed, draws = fit(), decomposition().draws
    assert smoothed.base is not None
    assert draws.base is not None
    assert smoothed.seasonality is not None
    assert draws.seasonality is not None
    assert draws.base.shape == (DRAWS, HISTORY)
    assert within_monte_carlo(draws.base, smoothed.base) < 4.5
    assert within_monte_carlo(draws.seasonality, smoothed.seasonality) < 4.5
    assert within_monte_carlo(draws.contributions["x"], smoothed.contributions["x"]) < 4.5
    assert within_monte_carlo(draws.total(), smoothed.estimated) < 4.5


def test_a_window_totals_each_component_over_its_periods_both_ends_included() -> None:
    whole = decomposition()
    dates = whole.dates
    totals = whole.window(dates[10], dates[19])
    assert totals.base is not None
    assert whole.draws.base is not None
    np.testing.assert_allclose(totals.base, whole.draws.base[:, 10:20].sum(axis=1), rtol=1e-12)
    expected = whole.draws.contributions["x"][:, 10:20].sum(axis=1)
    np.testing.assert_allclose(totals.contributions["x"], expected, rtol=1e-12)
    np.testing.assert_allclose(
        totals.total(), whole.draws.total()[:, 10:20].sum(axis=1), rtol=1e-12
    )


def test_a_change_is_the_difference_of_the_windows_means_per_period() -> None:
    whole = decomposition()
    dates = whole.dates
    moved = whole.change((dates[0], dates[25]), (dates[26], dates[38]))
    x = whole.draws.contributions["x"]
    expected = x[:, 26:39].mean(axis=1) - x[:, :26].mean(axis=1)
    scale = float(np.abs(x).max())
    np.testing.assert_allclose(moved.contributions["x"], expected, rtol=0.0, atol=1e-12 * scale)


def test_the_spend_s_and_the_season_s_window_intervals_cover_their_truths() -> None:
    """Over the 156 weeks, x contributes `0.5 Σ x` and the season, three whole cycles, nothing."""
    whole = decomposition()
    totals = whole.window(whole.dates[0], whole.dates[-1])
    spend = float(np.sum(CONTRIBUTION[:HISTORY]))
    lower, upper = np.quantile(totals.contributions["x"], [0.05, 0.95])
    assert lower <= spend <= upper
    assert totals.seasonality is not None
    lower, upper = np.quantile(totals.seasonality, [0.05, 0.95])
    truth = float(np.sum(SEASON[:HISTORY]))
    assert lower <= truth <= upper


def test_a_component_the_spec_lacks_has_no_draws() -> None:
    effects_only = DlmSpec((Effect("x", 0.95),))
    draws = decomposition(effects_only).draws
    assert draws.base is None
    assert draws.seasonality is None
    np.testing.assert_allclose(draws.total(), draws.contributions["x"])


def test_a_window_outside_the_fit_is_refused_with_its_span() -> None:
    whole = decomposition()
    with pytest.raises(ValueError, match="no period of the fit lies from 2030-01-01"):
        whole.window(np.datetime64("2030-01-01"), np.datetime64("2030-12-31"))


WEEKS, NOISE = 156, 0.09
NEAR_CONSTANT = DlmSpec((Effect("price", 0.9),), trend=Trend(1, 0.95))


def beside_a_level(seed: int) -> tuple[MediaPanel, np.ndarray]:
    """156 weeks of `y = l + 0.5 x + N(0, 0.09)`, `l` a level that walks from 2 and `x` a price
    held at 3 but for noise of 0.001, and the KPI's mean path `l + 0.5 x`; chc's DLM-1 world."""
    rng = np.random.default_rng(seed)
    level = 2.0 + np.cumsum(0.02 * rng.standard_normal(WEEKS))
    price = 3.0 + 1e-3 * rng.standard_normal(WEEKS)
    mean = level + 0.5 * price
    panel = MediaPanel(
        dates=np.datetime64("2024-01-01") + np.timedelta64(7, "D") * np.arange(WEEKS),
        cadence=Cadence.WEEK,
        geos=(NATIONAL,),
        channels=(Channel("tv"),),
        controls=("price",),
        kpi=(mean + np.sqrt(NOISE) * rng.standard_normal(WEEKS))[None],
        kpi_unit=Revenue(),
        spend=np.zeros((1, WEEKS, 1)),
        currency="EUR",
        control_values=price[None, :, None],
        filled=np.zeros((1, WEEKS), dtype=bool),
    )
    return panel, mean


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DLM-1: DlmSpec's default form is chc's 'additive', component discounting, under which a "
        "level and a near-constant regressor seen only through their sum wind up; chc's default "
        "moved to 'directional' for it (chc ADR 0121), mixdyn's did not. The fix moves a public "
        "default and widens DlmSpec.form's Literal, which ADR 0103 allows only in a minor and a "
        "major release."
    ),
)
def test_a_level_beside_a_near_constant_regressor_decomposes_to_a_total_that_covers() -> None:
    """DLM-1. Only the level's and the price's sum is seen, so the split between them is wide, but
    their total is the KPI's mean path, and its 90 % interval covers it in about 90 % of the
    weeks after the first year, the variance read near its truth. Under component discounting
    the fit reads the variance at 0.04 of its truth and the total covers 0.26 of the weeks; under
    the directional form, 0.96 and 0.93 (20 worlds, 400 draws each)."""
    read, covered = [], []
    for seed in range(8):
        panel, mean = beside_a_level(seed)
        fitted = fit_dlm(panel, NATIONAL, NEAR_CONSTANT)
        total = decompose_dlm(fitted, draws=400, seed=seed).draws.total()
        low, high = np.quantile(total[:, 52:], [0.05, 0.95], axis=0)
        covered.append(float(np.mean((low <= mean[52:]) & (mean[52:] <= high))))
        read.append(float(fitted.filtered.scale[-1]) / NOISE)
    assert 0.5 < float(np.median(read)) < 2.0
    assert float(np.mean(covered)) > 0.8
