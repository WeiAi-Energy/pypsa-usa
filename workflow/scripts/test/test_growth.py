"""Tests for the capacity growth limits (``costs: max_growth``, opts/growth.py)."""

import numpy as np
import pandas as pd
import pypsa
import pytest
from _helpers import get_multiindex_snapshots
from opts.growth import add_growth_limits, group_carriers, period_years, read_growth_limits

PERIODS = [2030, 2035, 2040]


def growth_network(periods=PERIODS):
    """One bus, a large load, an expensive gas plant and cheap wind and battery vintages."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 02:00", "inclusive": "both"},
        invest_periods=periods,
    )
    n.set_investment_periods(periods=periods)
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=1000.0)
    n.add("Generator", "gas", bus="bus", carrier="CCGT", p_nom=2000, marginal_cost=100, build_year=2000, lifetime=100)
    # the existing fleet: 100 MW of wind (split out as "existing"), 50 MW of batteries
    n.add("Generator", "wind existing", bus="bus", carrier="onwind", p_nom=100, build_year=2015, lifetime=100)
    # build_year 0: no build year in the fleet data, standing in fleet_year
    n.add("StorageUnit", "battery fleet", bus="bus", carrier="battery", p_nom=50, max_hours=4, build_year=0)
    for p in periods:
        n.add(
            "Generator",
            f"wind {p}",
            bus="bus",
            carrier="onwind",
            p_nom_extendable=True,
            capital_cost=1.0,
            build_year=p,
            lifetime=100,
        )
        n.add(
            "StorageUnit",
            f"bus 4hr_battery_storage_{p}",
            bus="bus",
            carrier="4hr_battery_storage",
            p_nom_extendable=True,
            capital_cost=1.0,
            max_hours=4,
            marginal_cost=-1.0,  # makes building batteries attractive
            build_year=p,
            lifetime=100,
        )
    return n


def solve(n, max_growth):
    n.config = {"costs": {"max_growth": max_growth}}
    n.optimize(
        multi_investment_periods=True,
        solver_name="highs",
        extra_functionality=lambda n, sns: add_growth_limits(n, n.config),
    )
    return n


def built(n, prefix):
    gens = pd.concat([n.generators.p_nom_opt, n.storage_units.p_nom_opt])
    return pd.Series({p: gens[f"{prefix}{p}"] for p in PERIODS})


def test_period_years_starts_at_fleet_year():
    assert period_years(PERIODS, 2026).tolist() == [4.0, 5.0, 5.0]
    with pytest.raises(ValueError):
        period_years(PERIODS, 2030)


def test_read_growth_limits():
    limits, fleet_year = read_growth_limits({"fleet_year": 2026, "carriers": {"onwind": {"rate": 1.08}}})
    assert fleet_year == 2026
    assert limits.loc["onwind"].tolist() == [0.0, 1.08]
    with pytest.raises(ValueError):
        read_growth_limits({"fleet_year": 2026, "carriers": {"onwind": {}}})


def test_group_takes_every_carrier_containing_the_key():
    carriers = pd.Index(["battery", "4hr_battery_storage", "8hr_battery_storage", "solar", "onwind", "offwind"])
    groups = group_carriers(pd.Index(["battery", "onwind"]), carriers)
    assert sorted(groups.index[groups == "battery"]) == ["4hr_battery_storage", "8hr_battery_storage", "battery"]
    assert groups.index[groups == "onwind"].tolist() == ["onwind"]
    with pytest.raises(ValueError):
        group_carriers(pd.Index(["wind", "onwind"]), carriers)


def test_stock_grows_at_most_by_rate():
    n = solve(growth_network(), {"fleet_year": 2026, "carriers": {"onwind": {"rate": 1.1}, "battery": {"rate": 1.5}}})

    wind = built(n, "wind ")
    expected, stock = [], 100.0
    for years in [4, 5, 5]:
        expected.append(stock * (1.1**years - 1))
        stock *= 1.1**years
    np.testing.assert_allclose(wind.to_numpy(), expected, rtol=1e-6)

    # the battery group counts the 50 MW fleet of carrier "battery" as its stock
    battery = built(n, "bus 4hr_battery_storage_")
    expected, stock = [], 50.0
    for years in [4, 5, 5]:
        expected.append(stock * (1.5**years - 1))
        stock *= 1.5**years
    np.testing.assert_allclose(battery.to_numpy(), expected, rtol=1e-6)


def test_base_only_caps_each_period():
    n = solve(growth_network(), {"fleet_year": 2026, "carriers": {"onwind": {"base": 10}, "battery": {"base": 1}}})
    np.testing.assert_allclose(built(n, "wind ").to_numpy(), [40.0, 50.0, 50.0], rtol=1e-6)
    np.testing.assert_allclose(built(n, "bus 4hr_battery_storage_").to_numpy(), [4.0, 5.0, 5.0], rtol=1e-6)


def test_rate_and_base_add_up():
    n = solve(
        growth_network(),
        {"fleet_year": 2026, "carriers": {"onwind": {"rate": 1.1, "base": 10}, "battery": {"base": 1}}},
    )
    expected, stock = [], 100.0
    for years in [4, 5, 5]:
        expected.append(stock * (1.1**years - 1) + 10 * years)
        stock += expected[-1]
    np.testing.assert_allclose(built(n, "wind ").to_numpy(), expected, rtol=1e-6)


def test_planned_fleet_is_a_fixed_build_of_its_period():
    """A fleet unit built after fleet_year is not stock but a fixed new build of its period."""
    n = growth_network()
    n.add("Generator", "wind planned", bus="bus", carrier="onwind", p_nom=20, build_year=2028, lifetime=100)
    n = solve(n, {"fleet_year": 2026, "carriers": {"onwind": {"rate": 1.1}, "battery": {"base": 1}}})

    expected, stock = [], 100.0
    for years in [4, 5, 5]:
        expected.append(stock * (1.1**years - 1))
        stock *= 1.1**years
    expected[0] -= 20.0  # the planned 20 MW take part of the 2030 allowance
    np.testing.assert_allclose(built(n, "wind ").to_numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("build_year", [2032, 2035])
def test_exogenous_build_counts_in_its_period(build_year):
    """A fixed unit built within (2030, 2035] is a new build of 2035 and enters the stock from then on."""
    n = growth_network()
    n.add("Generator", "wind planned", bus="bus", carrier="onwind", p_nom=20, build_year=build_year, lifetime=100)
    n = solve(n, {"fleet_year": 2026, "carriers": {"onwind": {"rate": 1.1}, "battery": {"base": 1}}})

    c2030 = 100.0 * 1.1**4
    c2035 = c2030 * 1.1**5
    expected = [c2030 - 100.0, c2035 - c2030 - 20.0, c2035 * (1.1**5 - 1)]
    np.testing.assert_allclose(built(n, "wind ").to_numpy(), expected, rtol=1e-6)


def test_no_limits_without_carriers():
    n = growth_network()
    n.storage_units.marginal_cost = 0.0
    n = solve(n, {"fleet_year": 2026, "carriers": None})
    assert "GrowthLimit-capacity" not in n.model.constraints
