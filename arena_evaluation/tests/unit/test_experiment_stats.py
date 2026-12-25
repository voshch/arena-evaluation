from __future__ import annotations

import math

import numpy as np
import polars as pl

from arena_evaluation.experiments.stats import (
    cluster_bootstrap,
    paired_differences,
    summarize_family,
)


import pytest
from arena_evaluation.experiments.stats import holm


def test_holm_matches_the_textbook_example() -> None:
    assert holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])


def test_holm_skips_nan_and_caps_at_one() -> None:
    out = holm([0.5, float("nan"), 0.6])
    assert out[0] == pytest.approx(1.0) and out[2] == pytest.approx(1.0)
    assert np.isnan(out[1])


def test_bootstrap_excludes_zero_for_a_clear_shift() -> None:
    rng = np.random.default_rng(1)
    clusters = [rng.normal(1.0, 0.3, size=3) for _ in range(15)]
    res = cluster_bootstrap(clusters, n_boot=2000, rng=np.random.default_rng(2))
    assert res.ci_low > 0 and res.p < 0.01
    assert res.n_scenarios == 15 and res.n_pairs == 45


def test_bootstrap_of_a_null_contains_zero() -> None:
    clusters = [np.array([-1.0, 1.0, 0.0])] * 12
    res = cluster_bootstrap(clusters, n_boot=500)
    assert res.estimate == 0.0 and res.ci_low <= 0.0 <= res.ci_high and res.p == 1.0


def test_bootstrap_resamples_whole_scenarios() -> None:
    clusters = [np.array([10.0, 10.0, 10.0])] + [np.zeros(3)] * 9
    res = cluster_bootstrap(clusters, n_boot=4000, rng=np.random.default_rng(0))
    assert res.estimate == pytest.approx(1.0)
    assert res.ci_low == 0.0


def test_p_below_alpha_iff_interval_excludes_zero() -> None:
    rng = np.random.default_rng(3)
    for shift in (0.0, 0.2, 0.5, 1.0):
        res = cluster_bootstrap([rng.normal(shift, 1.0, size=3) for _ in range(12)], n_boot=1000, rng=rng)
        assert (res.p < 0.05) == (res.ci_low > 0 or res.ci_high < 0)


def test_paired_differences_and_family_summary() -> None:
    rows = []
    for planner in ("dwb", "mppi"):
        for scenario in range(6):
            for seed in range(3):
                rows.append(
                    {
                        "planner": planner,
                        "scenario": scenario,
                        "seed": seed,
                        "arm": "contact",
                        "stalls": 3.0 if planner == "dwb" else 1.0,
                    }
                )
                rows.append(
                    {
                        "planner": planner,
                        "scenario": scenario,
                        "seed": seed,
                        "arm": "locomotion",
                        "stalls": 1.0,
                    }
                )
    rows.append({"planner": "dwb", "scenario": 0, "seed": 9, "arm": "contact", "stalls": 5.0})
    df = pl.DataFrame(rows)
    diffs = paired_differences(
        df,
        cell=["planner"],
        metric="stalls",
        arm="arm",
        treatment="contact",
        control="locomotion",
    )
    assert diffs.height == 36
    summary = summarize_family(diffs, cell=["planner"], n_boot=500).sort("planner")
    assert summary["estimate"].to_list() == pytest.approx([2.0, 0.0])
    assert summary["excludes_zero"].to_list() == [True, False]
    assert summary["p_holm"][0] <= 2 * summary["p"][0]


def test_bootstrap_without_finite_pairs_is_undefined() -> None:
    for clusters in ([], [np.array([float("nan")])]):
        res = cluster_bootstrap(clusters, n_boot=10)
        assert math.isnan(res.estimate) and math.isnan(res.ci_low) and math.isnan(res.p)
        assert (res.n_scenarios, res.n_pairs) == (0, 0)


def test_bootstrap_keeps_the_estimate_when_every_draw_is_undefined() -> None:
    calls: list[int] = []

    def statistic(drawn: list[np.ndarray]) -> float:
        calls.append(len(drawn))
        return 1.0 if len(calls) == 1 else float("nan")

    res = cluster_bootstrap([np.ones(2), np.ones(3)], statistic, n_boot=10)
    assert res.estimate == 1.0
    assert math.isnan(res.ci_low) and math.isnan(res.ci_high) and math.isnan(res.p)
    assert (res.n_scenarios, res.n_pairs) == (2, 5)


def test_paired_differences_without_both_arms_keeps_the_key_schema() -> None:
    df = pl.DataFrame(
        {
            "planner": ["dwb"],
            "scenario": [0],
            "seed": [0],
            "arm": ["contact"],
            "stalls": [1.0],
        }
    )
    diffs = paired_differences(
        df,
        cell=["planner"],
        metric="stalls",
        arm="arm",
        treatment="contact",
        control="locomotion",
    )
    assert diffs.height == 0
    assert dict(diffs.schema) == {
        "planner": pl.String,
        "scenario": pl.Int64,
        "seed": pl.Int64,
        "diff": pl.Float64,
    }
    assert summarize_family(diffs, cell=["planner"], n_boot=10).height == 0
