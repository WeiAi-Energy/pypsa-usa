"""Nh averaging and representative periods in add_extra_components instead of prepare_network."""

import numpy as np
import pandas as pd
import pypsa
import pytest
from _helpers import get_multiindex_snapshots
from prepare_network import (
    aggregate_snapshots,
    apply_dynamic_line_rating,
    average_every_nhours,
    check_upstream_aggregation,
    mean_over_snapshot_hours,
)
from select_representative_periods import upstream_temporal_aggregation

REP = {"enable": True, "period_length": 24, "number": 7, "region": "nerc_reg"}


def _config(opts, resolution=False, rep=None):
    return {
        "scenario": {"opts": opts},
        "clustering": {"temporal": {"resolution_elec": resolution, "representative_periods": rep or {}}},
    }


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_config(["TCT-RPS-ERM-2h"], rep=REP), {"enable": True, "offset": "2h"}),
        (_config(["TCT-RPS-ERM-4H"]), {"enable": True, "offset": "4h"}),
        (_config(["TCT-RPS"], rep=REP), {"enable": True, "offset": None}),
        (_config(["TCT-RPS"]), {"enable": False, "offset": None}),
        # resolution_elec applies where opts has no Nh, opts wins where it has one
        (_config(["TCT"], resolution="3h"), {"enable": True, "offset": "3h"}),
        (_config(["TCT-2h"], resolution="3h"), {"enable": True, "offset": "2h"}),
        # left to prepare_network
        (_config(["TCT-2h", "TCT-4h"], rep=REP), {"enable": False, "offset": None}),
        (_config(["TCT-2h", "TCT"], rep=REP), {"enable": False, "offset": None}),
        (_config(["TCT-100SEG"]), {"enable": False, "offset": None}),
    ],
)
def test_upstream_temporal_aggregation(config, expected):
    assert upstream_temporal_aggregation(config) == expected


def test_check_upstream_aggregation():
    check_upstream_aggregation({"offset": "2h", "representative": dict(REP)}, "2h", REP)
    check_upstream_aggregation({"offset": None, "representative": None}, False, {})
    with pytest.raises(ValueError, match="rebuild"):
        check_upstream_aggregation({"offset": "2h", "representative": dict(REP)}, "4h", REP)
    with pytest.raises(ValueError, match="rebuild"):
        check_upstream_aggregation({"offset": "2h", "representative": dict(REP)}, "2h", {**REP, "number": 3})
    with pytest.raises(ValueError, match="rebuild"):
        check_upstream_aggregation({"offset": "2h", "representative": None}, "2h", REP)


def _network_with_lines():
    """Three buses, two lines and an AC link, two investment periods of two hourly days."""
    n = pypsa.Network()
    n.set_snapshots(
        get_multiindex_snapshots(
            {"start": "2030-01-01 00:00", "end": "2030-01-02 23:00", "inclusive": "both"},
            [2030, 2035],
        ),
    )
    n.set_investment_periods([2030, 2035])
    for bus in ["a", "b", "c"]:
        n.add("Bus", bus)
    n.add("Line", "ab", bus0="a", bus1="b", s_nom=100, x=0.1, s_max_pu=0.7)
    n.add("Line", "bc", bus0="b", bus1="c", s_nom=100, x=0.1, s_max_pu=0.7)
    n.add("Link", "ac", bus0="a", bus1="c", p_nom=50, carrier="AC", p_max_pu=0.9)
    return n


def _rating_file(tmp_path):
    hours = pd.date_range("2012-01-01 00:00", "2012-01-02 23:00", freq="h")
    rng = np.random.default_rng(1)
    rating = pd.DataFrame(rng.uniform(0.8, 1.4, (len(hours), 3)), index=hours, columns=["ab", "bc", "ac"])
    fn = tmp_path / "rating.csv"
    rating.to_csv(fn)
    return fn, rating


def test_mean_over_snapshot_hours_is_the_hour_on_hourly_snapshots(tmp_path):
    n = _network_with_lines()
    _, rating = _rating_file(tmp_path)
    mean = mean_over_snapshot_hours(rating, n)
    expected = np.vstack([rating.to_numpy(), rating.to_numpy()])  # the same weather year in both periods
    np.testing.assert_array_equal(mean.to_numpy(), expected)


@pytest.mark.parametrize("offset", [None, "2h", "3h"])
def test_line_rating_after_aggregation_matches_rating_before(tmp_path, offset):
    """prepare_network now rates the aggregated snapshots: same as rating every hour and averaging."""
    fn, _ = _rating_file(tmp_path)

    def reduce(n):
        if offset:
            n = average_every_nhours(n, offset)
        # keep the second day of each period, as a representative period would
        n.set_snapshots(n.snapshots[n.snapshots.get_level_values("timestep").day == 2])
        return n

    before = _network_with_lines()
    apply_dynamic_line_rating(before, fn)
    before = reduce(before)

    after = reduce(_network_with_lines())
    apply_dynamic_line_rating(after, fn)

    for attr, dynamic in [("s_max_pu", "lines_t"), ("p_max_pu", "links_t")]:
        pd.testing.assert_frame_equal(
            getattr(after, dynamic)[attr].sort_index(axis=1),
            getattr(before, dynamic)[attr].sort_index(axis=1),
            check_freq=False,
            rtol=1e-12,
        )


def test_aggregate_snapshots_without_representative_periods_only_averages():
    n = _network_with_lines()
    m, meta = aggregate_snapshots(n, "2h", {})
    assert meta is None
    assert len(m.snapshots) == len(n.snapshots) // 2
    assert (m.snapshot_weightings.stores == 2).all()
