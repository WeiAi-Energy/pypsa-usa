"""Ramp limits that cannot bind or carry no data are dropped (opts.ramp_limits)."""

import numpy as np
import pandas as pd
import pypsa
import pytest
from opts.ramp_limits import drop_ineffective_ramp_limits


def _network():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=6, freq="4h"))
    n.add("Bus", ["a", "b"])
    kw = {"bus": "a", "p_nom": 100.0, "marginal_cost": 10.0}
    n.add("Generator", "solar", **kw, ramp_limit_up=0.0, ramp_limit_down=0.0, carrier="solar")
    n.add("Generator", "loose", **kw, ramp_limit_up=1.0, ramp_limit_down=1.0)
    n.add("Generator", "tight", **kw, ramp_limit_up=0.3, ramp_limit_down=0.3)
    n.add("Generator", "derated", **kw, p_max_pu=0.5, ramp_limit_up=0.6)
    n.add("Generator", "must_run", **kw, p_min_pu=0.5, ramp_limit_up=0.6)
    n.add("Generator", "committed", **kw, committable=True, ramp_limit_up=1.0)
    n.add("Generator", "started", **kw, p_init=50.0, ramp_limit_up=1.0)
    n.add("Link", "two_way", bus0="a", bus1="b", p_nom=100.0, p_min_pu=-1.0, ramp_limit_up=1.0)
    n.add("Link", "one_way", bus0="a", bus1="b", p_nom=100.0, ramp_limit_up=1.0)
    return n


def test_limits_dropped_only_where_they_cannot_bind():
    n = _network()
    drop_ineffective_ramp_limits(n)
    g, links = n.generators, n.links
    # 0 is missing data, 1 cannot bind with output in [0, p_nom]
    assert g.loc[["solar", "loose"], ["ramp_limit_up", "ramp_limit_down"]].isna().all().all()
    assert g.at["tight", "ramp_limit_up"] == pytest.approx(0.3)
    # output within [0, 0.5 p_nom]: a limit of 0.6 cannot bind
    assert np.isnan(g.at["derated", "ramp_limit_up"])
    # the first snapshot ramps from 0 up to at least 0.5 p_nom, so 0.6 can bind
    assert g.at["must_run", "ramp_limit_up"] == pytest.approx(0.6)
    # committable units and a given p_init keep their limits
    assert g.at["committed", "ramp_limit_up"] == pytest.approx(1.0)
    assert g.at["started", "ramp_limit_up"] == pytest.approx(1.0)
    # a link swinging from -p_nom to p_nom can change by 2 p_nom
    assert links.at["two_way", "ramp_limit_up"] == pytest.approx(1.0)
    assert np.isnan(links.at["one_way", "ramp_limit_up"])


def test_time_varying_limits():
    n = _network()
    n.generators_t.ramp_limit_up = pd.DataFrame({"tight": [0.3, 1.0, 0.0, 0.3, 0.3, 0.3]}, index=n.snapshots)
    drop_ineffective_ramp_limits(n)
    up = n.generators_t.ramp_limit_up["tight"]
    assert up.isna().tolist() == [False, True, True, False, False, False]


def test_zero_limit_no_longer_freezes_solar():
    """A ramp limit of 0 kept solar at zero; dropped, solar produces and the ramp rows shrink."""

    def solve(drop):
        n = pypsa.Network()
        n.set_snapshots(pd.date_range("2030-01-01", periods=12, freq="4h"))
        n.add("Bus", "a")
        load = pd.Series([30, 80, 120, 60, 20, 140, 90, 40, 100, 130, 10, 70], index=n.snapshots, dtype=float)
        n.add("Load", "load", bus="a", p_set=load)
        cf = pd.Series(np.tile([0.0, 0.2, 0.9, 0.7, 0.1, 0.0], 2), index=n.snapshots)
        n.add("Generator", "solar", bus="a", p_nom=200.0, p_max_pu=cf, ramp_limit_up=0.0, ramp_limit_down=0.0)
        n.add("Generator", "gas", bus="a", p_nom=150.0, marginal_cost=50.0, ramp_limit_up=1.0, ramp_limit_down=1.0)
        n.add("Generator", "coal", bus="a", p_nom=60.0, marginal_cost=20.0, ramp_limit_up=0.2, ramp_limit_down=0.2)
        n.add("Generator", "shed", bus="a", p_nom=1e4, marginal_cost=1e4)
        if drop:
            drop_ineffective_ramp_limits(n)
        n.optimize.create_model()
        rows = sum(int((n.model.constraints[c].labels != -1).sum()) for c in n.model.constraints if "ramp_limit" in c)
        n.optimize.solve_model(solver_name="highs")
        return n, rows

    frozen, rows_before = solve(drop=False)
    cleaned, rows_after = solve(drop=True)
    # a limit of 0 freezes solar, whose output is zero at night, at zero all day
    assert rows_after < rows_before
    assert cleaned.generators_t.p["solar"].max() > 0
    assert frozen.generators_t.p["solar"].max() == pytest.approx(0.0)


def test_same_optimum_when_only_redundant_limits_drop():
    """A network whose limits are all >= the output span solves to the same objective."""

    def solve(drop):
        n = pypsa.Network()
        n.set_snapshots(pd.date_range("2030-01-01", periods=12, freq="4h"))
        n.add("Bus", "a")
        load = pd.Series([30, 80, 120, 60, 20, 140, 90, 40, 100, 130, 10, 70], index=n.snapshots, dtype=float)
        n.add("Load", "load", bus="a", p_set=load)
        n.add("Generator", "gas", bus="a", p_nom=150.0, marginal_cost=50.0, ramp_limit_up=1.0, ramp_limit_down=1.0)
        n.add("Generator", "peaker", bus="a", p_nom=80.0, p_max_pu=0.5, marginal_cost=70.0, ramp_limit_up=0.5)
        n.add("Generator", "coal", bus="a", p_nom=60.0, marginal_cost=20.0, ramp_limit_up=0.2, ramp_limit_down=0.2)
        n.add("Generator", "shed", bus="a", p_nom=1e4, marginal_cost=1e4)
        if drop:
            drop_ineffective_ramp_limits(n)
        n.optimize(solver_name="highs")
        return n

    assert solve(True).objective == pytest.approx(solve(False).objective, rel=1e-9)
