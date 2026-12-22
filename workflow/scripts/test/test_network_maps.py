"""Capacities drawn on the maps of each investment period (plot_network_maps.py)."""

import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import plot_network_maps
from test_summary_statistics import GENERATORS, PERIODS, STORAGE, expected, network


def map_network():
    n = network()
    n.storage_units["bus"] = "b"
    n.buses["x"], n.buses["y"] = [-90.0, -80.0], [40.0, 41.0]
    n.add("Carrier", "DC", nice_name="Dc")
    n.add("Link", "dc", bus0="a", bus1="b", carrier="DC", p_nom=10.0)
    n.links.loc["dc", ["p_nom_2030_opt", "p_nom_opt"]] = [25.0, 60.0]  # a staged branch
    return n


@pytest.fixture
def drawn(monkeypatch):
    """The bus capacities handed to each horizon's axis, without drawing them."""
    maps = []
    monkeypatch.setattr(
        plot_network_maps,
        "_plot_capacity_on_ax",
        lambda n, bus_values, *args, **kwargs: maps.append(bus_values),
    )
    return maps


CARRIERS = ["coal", "onwind", "battery", "DC"]


def test_optimal_map_takes_each_periods_capacity(drawn, tmp_path):
    plot_network_maps.plot_opt_capacity_map(map_network(), None, CARRIERS, tmp_path / "map.png")
    assert len(drawn) == len(PERIODS)
    for period, dc, values in zip(PERIODS, (25.0, 60.0), drawn):
        assert values["a", "coal"] == pytest.approx(expected(GENERATORS, "coal", period)[0])
        assert values["a", "onwind"] == pytest.approx(expected(GENERATORS, "onwind", period)[0])
        assert values["b", "battery"] == pytest.approx(expected(STORAGE, "battery", period)[0])
        assert values["a", "DC"] == values["b", "DC"] == pytest.approx(dc)


def test_new_map_takes_the_capacity_of_the_period_it_was_built_in(drawn, tmp_path):
    n = map_network()
    # part of the 2030 vintage is gone by 2040
    n.generators.loc["wind_2030", ["p_nom_2040_opt", "p_nom_opt"]] = 35.0
    plot_network_maps.plot_new_capacity_map(n, None, CARRIERS, tmp_path / "map.png")
    at_2030, at_2040 = drawn
    assert at_2030.to_dict() == pytest.approx({("a", "onwind"): 40.0, ("b", "battery"): 10.0})
    assert at_2040.to_dict() == pytest.approx({("a", "onwind"): 500.0, ("b", "battery"): 70.0})


def test_base_map_shows_the_capacity_before_the_solve(drawn, tmp_path):
    plot_network_maps.plot_base_capacity_map(map_network(), None, CARRIERS, tmp_path / "map.png")
    assert [values["a", "coal"] for values in drawn] == [100.0, 100.0]
    assert [values["a", "DC"] for values in drawn] == [10.0, 10.0]


def test_period_without_its_own_column_takes_the_final_capacity():
    """Perfect foresight: an asset has one capacity in the periods it is active in."""
    n = network(period_columns=False)
    for period, wind in ((2030, 50.0 + 40.0), (2040, 40.0 + 500.0)):
        values = plot_network_maps._capacity_by_bus_carrier(n, period, "p_nom_opt").groupby(["bus", "carrier"]).sum()
        assert values["a", "onwind"] == pytest.approx(wind)
