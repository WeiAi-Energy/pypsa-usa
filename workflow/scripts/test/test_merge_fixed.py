"""Identical fixed assets solved as one in each myopic horizon (opts.merge_fixed, ``merge_fixed_assets``)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pypsa
import pytest
import solve_network as sn_module
from opts.merge_fixed import merge_fixed_assets, split_merged_assets

pytestmark = pytest.mark.fast

PERIODS = [2030, 2035, 2040]
SUN = [0.0, 0.7, 1.0, 0.3]
LOAD = [60.0, 90.0, 120.0, 80.0]
GROWTH = {2030: 1.0, 2035: 1.3, 2040: 1.6}
# CCGT heat rate and VOM improve between the ATB years, so its vintages differ in cost
CCGT = {2030: (0.545, 2.19), 2035: (0.553, 2.07), 2040: (0.553, 2.03)}


def network() -> pypsa.Network:
    """
    Two buses, a load at ``b`` that grows by period, and a vintage per period of solar at ``a``,
    OCGT, CCGT and a 4-hour battery at ``b``; a fixed existing solar plant at ``a``, two identical
    gas units at ``b`` built in different years and two hydro units with inflow at ``a``.
    """
    n = pypsa.Network()
    hours = pd.date_range("2030-01-01", periods=len(SUN), freq="h")
    n.set_snapshots(pd.MultiIndex.from_product([PERIODS, hours], names=["period", "timestep"]))
    n.set_investment_periods(PERIODS)
    weightings = pd.DataFrame(2190.0, index=n.snapshots, columns=n.snapshot_weightings.columns)
    weightings["stores"] = 1.0
    n.snapshot_weightings = weightings
    n.investment_period_weightings["years"] = 5.0
    n.investment_period_weightings["objective"] = pd.Series({2030: 1.0, 2035: 0.9, 2040: 0.8})

    n.add("Carrier", ["AC", "solar", "OCGT", "CCGT", "gas", "battery", "hydro"])
    n.add("Bus", ["a", "b"], carrier="AC")
    n.add("Line", "ab", bus0="a", bus1="b", x=0.1, r=0.01, s_nom=150.0, carrier="AC")
    load = pd.Series([v * GROWTH[p] for p in PERIODS for v in LOAD], index=n.snapshots)
    n.add("Load", "b load", bus="b", p_set=load)

    sun = pd.Series(SUN * len(PERIODS), index=n.snapshots)
    n.add(
        "Generator",
        "a solar existing",
        bus="a",
        carrier="solar",
        p_nom=20.0,
        p_max_pu=sun,
        build_year=2020,
        lifetime=30,
    )
    n.add(
        "Generator",
        ["b gas 1", "b gas 2"],
        bus="b",
        carrier="gas",
        p_nom=[15.0, 25.0],
        marginal_cost=70.0,
        efficiency=0.4,
        ramp_limit_up=0.5,
        ramp_limit_down=0.5,
        build_year=[2010, 2012],
        lifetime=40,
    )
    n.add(
        "StorageUnit",
        ["a hydro 1", "a hydro 2"],
        bus="a",
        carrier="hydro",
        p_nom=10.0,
        max_hours=6.0,
        inflow=3.0,
        cyclic_state_of_charge=True,
        build_year=1980,
        lifetime=100,
    )
    for i, year in enumerate(PERIODS):
        efficiency, vom = CCGT[year]
        n.add(
            "Generator",
            f"a solar {year}",
            bus="a",
            carrier="solar",
            p_nom_extendable=True,
            p_nom_max=150.0,
            p_max_pu=sun,
            capital_cost=45000.0 - 5000.0 * i,
            build_year=year,
            lifetime=30,
        )
        n.add(
            "Generator",
            f"b OCGT_{year}",
            bus="b",
            carrier="OCGT",
            p_nom_extendable=True,
            capital_cost=60000.0,
            marginal_cost=50.0,
            efficiency=0.351,
            build_year=year,
            lifetime=55,
        )
        n.add(
            "Generator",
            f"b CCGT_{year}",
            bus="b",
            carrier="CCGT",
            p_nom_extendable=True,
            capital_cost=95000.0,
            marginal_cost=16.845 / efficiency + vom,
            efficiency=efficiency,
            build_year=year,
            lifetime=55,
        )
        n.add(
            "StorageUnit",
            f"b battery_{year}",
            bus="b",
            carrier="battery",
            p_nom_extendable=True,
            capital_cost=50000.0 - 4000.0 * i,
            max_hours=4.0,
            efficiency_store=0.92,
            efficiency_dispatch=0.92,
            marginal_cost=0.1,
            cyclic_state_of_charge=True,
            cyclic_state_of_charge_per_period=True,
            build_year=year,
            lifetime=30,
        )
    n.generators["land_region"] = ""
    return n


def built_until(n: pypsa.Network, period: int) -> pypsa.Network:
    """The vintages before ``period`` fixed, as freeze_prior_periods leaves them."""
    capacity = {"solar": 30.0, "OCGT": 12.0, "CCGT": 8.0, "battery": 6.0}
    for c in (n.components["Generator"], n.components["StorageUnit"]):
        prior = c.static.p_nom_extendable & (c.static.build_year < period)
        c.static.loc[prior, "p_nom"] = c.static.loc[prior, "carrier"].map(capacity) * (
            1 + c.static.loc[prior, "build_year"].sub(2030) / 10
        )
        c.static.loc[prior, "p_nom_extendable"] = False
    return n


def horizon(n: pypsa.Network, period: int) -> pd.MultiIndex:
    return n.snapshots[n.snapshots.get_level_values(0) == period]


def test_vintages_and_identical_fleet_units_merge():
    n = built_until(network(), 2040)
    state = merge_fixed_assets(n, 2040, horizon(n, 2040))

    gens = n.generators
    merged = gens.index[gens.index.str.endswith("merged)")]
    assert sorted(merged) == ["a solar existing (+2 merged)", "b OCGT_2030 (+1 merged)", "b gas 1 (+1 merged)"]
    # different heat rate and VOM: the CCGT vintages stay apart
    assert {"b CCGT_2030", "b CCGT_2035"} <= set(gens.index)
    assert gens.at["a solar existing (+2 merged)", "p_nom"] == pytest.approx(20.0 + 30.0 + 30.0 * 1.5)
    # built with the last member, retired with the first: active in 2040 like all of them
    assert gens.at["a solar existing (+2 merged)", "build_year"] == 2035
    assert gens.at["a solar existing (+2 merged)", "lifetime"] == pytest.approx(2050 - 2035)
    assert gens.at["b gas 1 (+1 merged)", "build_year"] == 2012

    storage = n.storage_units
    assert "b battery_2030 (+1 merged)" in storage.index
    # inflow: the hydro units stay apart
    assert {"a hydro 1", "a hydro 2"} <= set(storage.index)
    assert state.summary() == {
        "Generator": {"assets": 7, "merged_into": 3},
        "StorageUnit": {"assets": 2, "merged_into": 1},
    }


def test_merge_then_split_restores_the_network():
    n = built_until(network(), 2040)
    before = n.copy()
    state = merge_fixed_assets(n, 2040, horizon(n, 2040))
    split_merged_assets(n, state, solved=False)

    for name in ("Generator", "StorageUnit"):
        c, b = n.components[name], before.components[name]
        pd.testing.assert_frame_equal(c.static, b.static)
        for attr, df in b.dynamic.items():
            pd.testing.assert_frame_equal(c.dynamic[attr][df.columns], df, check_names=False)


def test_split_shares_dispatch_by_capacity_and_copies_duals():
    n = built_until(network(), 2040)
    sns = horizon(n, 2040)
    n.generators_t.p = pd.DataFrame(1.0, index=n.snapshots, columns=n.generators.index)
    state = merge_fixed_assets(n, 2040, sns)

    name = "b OCGT_2030 (+1 merged)"
    dispatch = pd.Series([4.0, 8.0, 12.0, 16.0], index=sns)
    n.generators_t.p.loc[sns, name] = dispatch
    n.generators_t.mu_upper = pd.DataFrame(np.nan, index=n.snapshots, columns=n.generators.index)
    n.generators_t.mu_upper.loc[sns, name] = -3.0
    split_merged_assets(n, state)

    capacity = n.generators.loc[["b OCGT_2030", "b OCGT_2035"], "p_nom"]
    share = capacity / capacity.sum()
    for member in capacity.index:
        np.testing.assert_allclose(n.generators_t.p.loc[sns, member], dispatch * share[member])
        np.testing.assert_allclose(n.generators_t.mu_upper.loc[sns, member], -3.0)
        # earlier horizons keep what they had
        assert (n.generators_t.p.loc[horizon(n, 2030), member] == 1.0).all()
    assert (n.generators.loc[capacity.index, "p_nom_opt"] == capacity).all()
    assert not n.generators.index.str.endswith("merged)").any()


def test_inputs_must_be_equal_over_the_horizon_only():
    n = built_until(network(), 2040)
    sns = horizon(n, 2040)
    # the 2030 vintage's profile differs, but only before 2040
    n.generators_t.p_max_pu.loc[horizon(n, 2030), "a solar 2030"] = 0.5
    # the 2035 battery cannot store in the horizon's last hour
    n.storage_units_t.p_min_pu = pd.DataFrame(-1.0, index=n.snapshots, columns=["b battery_2035"])
    n.storage_units_t.p_min_pu.loc[sns[-1], "b battery_2035"] = 0.0
    merge_fixed_assets(n, 2040, sns)

    assert "a solar existing (+2 merged)" in n.generators.index
    assert {"b battery_2030", "b battery_2035"} <= set(n.storage_units.index)


@pytest.mark.parametrize(
    "change",
    [
        lambda n: n.generators.__setitem__("committable", n.generators.index == "b gas 2"),
        lambda n: n.generators.__setitem__("p_init", np.where(n.generators.index == "b gas 2", 10.0, np.nan)),
        lambda n: setattr(n.generators_t, "p_set", pd.DataFrame(5.0, index=n.snapshots, columns=["b gas 2"])),
        lambda n: n.generators.__setitem__("ramp_limit_up", np.where(n.generators.index == "b gas 2", 0.3, 0.5)),
    ],
    ids=["committable", "p_init", "p_set", "ramp_limit"],
)
def test_units_that_do_not_scale_with_capacity_stay_apart(change):
    n = built_until(network(), 2040)
    change(n)
    merge_fixed_assets(n, 2040, horizon(n, 2040))
    assert {"b gas 1", "b gas 2"} <= set(n.generators.index)


def test_growth_groups_keep_vintages_apart_from_the_fleet():
    n = built_until(network(), 2040)
    config = {"costs": {"max_growth": {"fleet_year": 2025, "carriers": {"solar": {"rate": 1.2}}}}}
    merge_fixed_assets(n, 2040, horizon(n, 2040), config)

    assert "a solar existing" in n.generators.index
    assert "a solar 2030 (+1 merged)" in n.generators.index


def test_tct_target_of_an_earlier_period_keeps_build_years_apart(tmp_path):
    path = tmp_path / "tct.csv"
    pd.DataFrame(
        {"name": ["cap"], "planning_horizon": [2035], "region": ["all"], "carrier": ["OCGT"], "min": [0], "max": [100]},
    ).to_csv(path, index=False)
    n = built_until(network(), 2040)
    config = {"electricity": {"technology_capacity_targets": str(path)}}
    merge_fixed_assets(n, 2040, horizon(n, 2040), config, opts=["TCT"])
    assert {"b OCGT_2030", "b OCGT_2035"} <= set(n.generators.index)

    # a target of the horizon itself counts what is active in it, as the merged asset is
    n = built_until(network(), 2040)
    pd.DataFrame(
        {"name": ["cap"], "planning_horizon": [2040], "region": ["all"], "carrier": ["OCGT"], "min": [0], "max": [100]},
    ).to_csv(path, index=False)
    merge_fixed_assets(n, 2040, horizon(n, 2040), config, opts=["TCT"])
    assert "b OCGT_2030 (+1 merged)" in n.generators.index


def solve(n: pypsa.Network, merge: bool) -> pypsa.Network:
    config = {
        "electricity": {},
        "model_topology": {},
        "solving": {"options": {}},
        "lines": {},
        "costs": {},
    }
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": True, "merge_fixed_assets": merge},
    }
    mock = MagicMock()
    mock.params.foresight = "myopic"
    with patch.object(sn_module, "snakemake", mock, create=True):
        return sn_module.solve_network(n, config=config, solving=solving, opts=[])


@pytest.fixture(scope="module")
def solved():
    return solve(network(), merge=False), solve(network(), merge=True)


def test_every_horizon_has_the_same_optimum(solved):
    plain, merged = solved
    records = plain.meta[sn_module.MYOPIC_META_KEY]
    merged_records = merged.meta[sn_module.MYOPIC_META_KEY]
    for period in map(str, PERIODS):
        assert merged_records[period]["objective"] == pytest.approx(records[period]["objective"], rel=1e-7)
        assert merged_records[period]["total"] == pytest.approx(records[period]["total"], rel=1e-7)
    assert merged.objective == pytest.approx(plain.objective, rel=1e-7)
    # the later horizons merged something
    assert "merged_assets" in merged_records["2040"]


def test_the_merged_run_returns_every_asset(solved):
    plain, merged = solved
    for name in ("Generator", "StorageUnit"):
        p, m = plain.components[name], merged.components[name]
        assert m.static.index.equals(p.static.index)
        np.testing.assert_allclose(m.static.p_nom_opt, p.static.p_nom_opt, atol=1e-4)
    # every member dispatches within its own capacity and serves the same load
    p_max = merged.get_switchable_as_dense("Generator", "p_max_pu") * merged.generators.p_nom_opt
    active = pd.concat(
        {period: merged.components["Generator"].get_active_assets(investment_period=period) for period in PERIODS},
        axis=1,
    ).T
    bound = p_max.where(active.reindex(p_max.index, level=0).to_numpy(), 0.0)
    assert (merged.generators_t.p <= bound + 1e-6).all().all()
    supply = merged.generators_t.p.sum(axis=1) + merged.storage_units_t.p.sum(axis=1)
    plain_supply = plain.generators_t.p.sum(axis=1) + plain.storage_units_t.p.sum(axis=1)
    np.testing.assert_allclose(supply, plain_supply, atol=1e-4)
