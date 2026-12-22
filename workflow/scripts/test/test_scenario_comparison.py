"""System cost bar of scenario_comparison.py, from exported statistics tables."""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from scenario_comparison import load_scenario_data, plot_cost_comparison
from summary import statistics_with_staged_capacities

WEIGHTS = {2030: 4.8, 2040: 3.9}  # objective weights: discounted years of each period
HOURS = 4
HOURS_PER_SNAPSHOT = 2190.0
CAPITAL_COST = 50e3  # USD/MW/a
MARGINAL_COST = 20.0  # USD/MWh
CAPACITY = 40e3  # MW
DISPATCH = {2030: 10e3, 2040: 30e3}  # MW


def network(scale):
    """A "solved" two-period network with one plant; ``scale`` multiplies its size and dispatch."""
    n = pypsa.Network()
    n.set_snapshots(pd.MultiIndex.from_product([list(WEIGHTS), range(HOURS)], names=["period", "timestep"]))
    n.investment_periods = list(WEIGHTS)
    n.investment_period_weightings["years"] = 5.0
    n.investment_period_weightings["objective"] = pd.Series(WEIGHTS)
    n.snapshot_weightings[:] = HOURS_PER_SNAPSHOT
    n.add("Carrier", "gas", nice_name="Gas")
    n.add("Bus", "a")
    n.add(
        "Generator",
        "gas",
        bus="a",
        carrier="gas",
        build_year=2030,
        lifetime=30,
        capital_cost=CAPITAL_COST,
        marginal_cost=MARGINAL_COST,
    )
    n.generators.loc["gas", "p_nom_opt"] = scale * CAPACITY
    dispatch = [scale * DISPATCH[period] for period in WEIGHTS for _ in range(HOURS)]
    n.components["Generator"].dynamic["p"] = pd.DataFrame({"gas": dispatch}, index=n.snapshots).rename_axis(
        columns="name",
    )
    return n


def discounted_cost(scale):
    """Annual cost of each period times its objective weight, once, in billion USD."""
    annual = {
        period: CAPITAL_COST * CAPACITY + MARGINAL_COST * DISPATCH[period] * HOURS * HOURS_PER_SNAPSHOT
        for period in WEIGHTS
    }
    return scale * sum(WEIGHTS[period] * annual[period] for period in WEIGHTS) / 1e9


@pytest.fixture
def stats(tmp_path):
    """Tables of two scenarios, written as plot_statistics exports them and read back."""
    scenarios = []
    for name, scale in {"ref_opt": 1.0, "bill_opt": 1.5}.items():
        path = tmp_path / name
        (path / "statistics").mkdir(parents=True)
        table = statistics_with_staged_capacities(network(scale)).round(2)
        table.to_csv(path / "statistics" / "statistics.csv")
        scenarios.append({"name": name, "path": str(path)})
    yield load_scenario_data(scenarios)
    plt.close("all")


def plot(stats, path, **kwargs):
    plot_cost_comparison(stats, "System Costs", "$B", "Scenario Comparison", path, **kwargs)
    return plt.gca()


def test_cost_bar_weights_each_period_once(stats, tmp_path):
    ax = plot(stats, tmp_path)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["ref_opt", "bill_opt"]
    heights = [bar.get_height() for bar in ax.patches]
    assert heights == pytest.approx([discounted_cost(1.0), discounted_cost(1.5)])
    assert (tmp_path / "System Costs_comparison.png").exists()


def test_cost_table_has_the_values_of_the_bar(stats, tmp_path):
    plot(stats, tmp_path, reference_scenario="ref_opt")
    table = pd.read_csv(tmp_path / "System Costs_comparison.csv", index_col="Scenario")["statistics"]
    assert table["ref_opt"] == pytest.approx(discounted_cost(1.0))
    assert table["bill_opt"] == pytest.approx(discounted_cost(1.5))


def test_percentage_is_relative_to_the_reference(stats, tmp_path):
    """The second scenario costs 1.5 times the reference: +50 %, not 33 % of its own cost."""
    ax = plot(stats, tmp_path, reference_scenario="ref_opt")
    assert [bar.get_height() for bar in ax.patches] == pytest.approx([0.0, 50.0])
    table = pd.read_csv(tmp_path / "System Costs_pct_comparison.csv", index_col="Scenario")["statistics"]
    assert table["ref_opt"] == pytest.approx(0.0)
    assert table["bill_opt"] == pytest.approx(50.0)


@pytest.mark.parametrize("reference_scenario", [None, "ref_opt"])
def test_cost_axis_is_labelled_as_a_discounted_total(stats, tmp_path, reference_scenario):
    label = plot(stats, tmp_path, reference_scenario=reference_scenario).get_ylabel()
    assert "Discounted" in label
    assert "all periods" in label
    assert "Annual" not in label
