"""Exported statistics tables at the capacities of each investment period (summary.py)."""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import plot_statistics
from summary import statistics_with_staged_capacities, transmission_investment

PERIODS = [2030, 2040]
HOURS = 4
WEIGHT = 10.0  # hours each snapshot stands for
BY_NAME = ["name", "bus", "carrier"]

# asset: (carrier, build_year, lifetime, p_nom, capacity in 2030, in 2040, p_max_pu, p in 2030, in 2040)
GENERATORS = {
    # retires economically between the horizons
    "coal existing": ("coal", 2000, 100, 100.0, 80.0, 30.0, 1.0, 60.0, 30.0),
    # reaches the end of its life after 2030
    "wind old": ("onwind", 2005, 30, 50.0, 50.0, 0.0, 0.5, 20.0, 0.0),
    # one vintage per horizon
    "wind_2030": ("onwind", 2030, 30, 0.0, 40.0, 40.0, 0.5, 20.0, 15.0),
    "wind_2040": ("onwind", 2040, 30, 0.0, 0.0, 500.0, 0.5, 0.0, 240.0),
}
STORAGE = {
    "battery_2030": ("battery", 2030, 30, 0.0, 10.0, 10.0, 1.0, 4.0, 4.0),
    "battery_2040": ("battery", 2040, 30, 0.0, 0.0, 70.0, 1.0, 0.0, 50.0),
}
NICE = {"coal": "Coal", "onwind": "Onshore Wind", "battery": "Battery Storage", "DC": "Dc"}


def set_series(n, component, attr, values):
    """Write a result series as a solve does, with the assets on an axis called "name"."""
    series = pd.DataFrame(values, index=n.snapshots, dtype=float).rename_axis(columns="name")
    n.components[component].dynamic[attr] = series


def network(period_columns=True):
    """A "solved" two-period network; ``period_columns`` as a myopic solve writes them."""
    n = pypsa.Network()
    n.set_snapshots(pd.MultiIndex.from_product([PERIODS, range(HOURS)], names=["period", "timestep"]))
    n.investment_periods = PERIODS
    n.snapshot_weightings[:] = WEIGHT
    n.add("Carrier", list(NICE), nice_name=list(NICE.values()))
    n.add("Bus", ["a", "b"])
    for name, assets in (("Generator", GENERATORS), ("StorageUnit", STORAGE)):
        dispatch = {}
        for asset, (carrier, build_year, lifetime, p_nom, at_2030, at_2040, p_max_pu, p_2030, p_2040) in assets.items():
            n.add(
                name,
                asset,
                bus="a",
                carrier=carrier,
                build_year=build_year,
                lifetime=lifetime,
                p_nom=p_nom,
                p_max_pu=p_max_pu,
                capital_cost=2.0,
            )
            static = n.components[name].static
            # the last solve keeps the capacity of a plant that is no longer active
            static.loc[asset, "p_nom_opt"] = at_2040 or at_2030
            if period_columns:
                static.loc[asset, ["p_nom_2030_opt", "p_nom_2040_opt"]] = [at_2030, at_2040]
            dispatch[asset] = [p_2030] * HOURS + [p_2040] * HOURS
        set_series(n, name, "p", dispatch)
    set_series(n, "Bus", "marginal_price", {"a": 30.0, "b": 30.0})
    return n


def expected(assets, carrier, period):
    """(capacity, unused energy) of ``carrier`` in ``period``."""
    i = PERIODS.index(period)
    rows = [a for a in assets.values() if a[0] == carrier]
    capacity = sum(a[4 + i] for a in rows)
    return capacity, sum(a[4 + i] * a[6] - a[7 + i] for a in rows) * HOURS * WEIGHT


@pytest.mark.parametrize("period", PERIODS)
@pytest.mark.parametrize(
    ("component", "assets", "carrier"),
    [("Generator", GENERATORS, "coal"), ("Generator", GENERATORS, "onwind"), ("StorageUnit", STORAGE, "battery")],
)
def test_summary_takes_each_periods_capacity(component, assets, carrier, period):
    capacity, unused = expected(assets, carrier, period)
    # labelled by nice name, which the raw carrier names never match; zeros are blank
    row = statistics_with_staged_capacities(network()).loc[(component, NICE[carrier])].fillna(0.0)
    assert row["Optimal Capacity", period] == pytest.approx(capacity)
    assert row["Curtailment", period] == pytest.approx(unused)
    assert row["Capital Expenditure", period] == pytest.approx(2.0 * capacity)
    dispatched = sum(a[7 + PERIODS.index(period)] for a in assets.values() if a[0] == carrier)
    assert row["Capacity Factor", period] == pytest.approx(dispatched / capacity)


def test_plain_statistics_have_the_error_corrected_here():
    """The premise: PyPSA alone counts the final capacities, and the 2040 vintage, in 2030."""
    plain = network().statistics()
    assert plain.at[("Generator", "Coal"), ("Optimal Capacity", 2030)] == pytest.approx(30.0)
    assert plain.at[("Generator", "Onshore Wind"), ("Curtailment", 2030)] > 10 * expected(GENERATORS, "onwind", 2030)[1]


def test_disaggregated_table_adds_up_to_the_summary():
    n = network()
    by_name = statistics_with_staged_capacities(n, groupby=BY_NAME)
    summary = statistics_with_staged_capacities(n)
    # every asset has its own values (no column is blanked), and they sum to the summary
    assert by_name.at[("Generator", "coal existing", "a", "Coal"), ("Curtailment", 2030)] == pytest.approx(800.0)
    assert by_name.at[("Generator", "wind_2030", "a", "Onshore Wind"), ("Curtailment", 2040)] == pytest.approx(200.0)
    for metric in ("Optimal Capacity", "Curtailment", "Capital Expenditure"):
        total = by_name[metric].fillna(0.0).groupby(level=[0, 3]).sum()
        pd.testing.assert_frame_equal(total, summary[metric].fillna(0.0), check_names=False)


def test_other_statistics_and_the_network_are_untouched():
    n = network()
    before = n.generators.copy()
    stats, plain = statistics_with_staged_capacities(n), n.statistics()
    assert stats.columns.equals(plain.columns)
    assert stats.index.equals(plain.index)
    for metric in ("Installed Capacity", "Supply", "Energy Balance", "Operational Expenditure"):
        pd.testing.assert_frame_equal(stats[metric], plain[metric])
    pd.testing.assert_frame_equal(n.generators, before)


def test_perfect_foresight_counts_only_active_assets():
    """Without columns per period an asset has one capacity, in the periods it is active in."""
    stats = statistics_with_staged_capacities(network(period_columns=False))
    wind = stats.loc[("Generator", "Onshore Wind")]
    for period in PERIODS:
        capacity, unused = expected(GENERATORS, "onwind", period)
        assert wind["Optimal Capacity", period] == pytest.approx(capacity)
        assert wind["Curtailment", period] == pytest.approx(unused)


def test_single_period_network_is_left_as_it_is():
    n = pypsa.Network(snapshots=range(HOURS))
    n.add("Carrier", "coal", nice_name="Coal")
    n.add("Bus", "a")
    n.add("Generator", "coal", bus="a", carrier="coal", p_nom=10.0)
    n.generators["p_nom_opt"] = 10.0
    set_series(n, "Generator", "p", {"coal": 4.0})
    set_series(n, "Bus", "marginal_price", {"a": 30.0})
    pd.testing.assert_frame_equal(statistics_with_staged_capacities(n), n.statistics())


def add_hvdc(n):
    """Two corridors, one of two vintages, and a link without its reverse; 10 MW each before expansion."""
    built = {  # name: MW built by (2030, 2040)
        "x_fwd": (100.0, 300.0),
        "x_rev": (100.0, 300.0),
        "x_fwd_2040": (0.0, 50.0),
        "x_rev_2040": (0.0, 50.0),
        "single": (5.0, 7.0),
    }
    for name, (at_2030, at_2040) in built.items():
        n.add("Link", name, bus0="a", bus1="b", carrier="DC", p_nom=10.0, p_nom_min=10.0, p_nom_extendable=True)
        n.links.loc[name, "capital_cost"] = 3.0
        n.links.loc[name, ["p_nom_2030_opt", "p_nom_opt"]] = [10.0 + at_2030, 10.0 + at_2040]
    return built


def test_hvdc_corridor_is_counted_once():
    n = network()
    built = add_hvdc(n)
    table = transmission_investment(n)
    assert table.at["HVDC new build [MW]", 2030] == pytest.approx(100.0 + 5.0)
    assert table.at["HVDC new build [MW]", 2040] == pytest.approx(300.0 + 50.0 + 7.0)
    # each link of a pair carries half of the corridor's cost, so capex sums both
    for i, period in enumerate(PERIODS):
        both = sum(mw[i] for mw in built.values())
        assert table.at["HVDC new build capex [USD/a]", period] == pytest.approx(3.0 * both)


def test_no_hvdc_is_zero():
    table = transmission_investment(network())
    assert (table.loc["HVDC new build [MW]"] == 0.0).all()


def regional_network():
    """Generators in MISO and storage in SPP, as the regional tables read them."""
    n = network()
    n.buses["nerc_reg"] = ["MISO", "SPP"]
    n.storage_units["bus"] = "b"
    # a myopic solve caps an existing plant at what the last horizon kept of it
    n.generators["p_nom_max"] = n.generators["p_nom_opt"]
    n.carriers["color"] = "red"
    return n


REGIONAL = [("MISO", GENERATORS, "coal"), ("MISO", GENERATORS, "onwind"), ("SPP", STORAGE, "battery")]


def test_regional_table_takes_each_periods_capacity():
    table = plot_statistics.get_statistics(regional_network(), "Optimal Capacity")
    assert list(table.columns) == PERIODS
    for region, assets, carrier in REGIONAL:
        for period in PERIODS:
            assert table.at[(region, NICE[carrier]), period] == pytest.approx(expected(assets, carrier, period)[0])


def test_regional_supply_is_the_dispatch():
    table = plot_statistics.get_statistics(regional_network(), "Supply")
    for region, assets, carrier in REGIONAL:
        for i, period in enumerate(PERIODS):
            dispatched = sum(a[7 + i] for a in assets.values() if a[0] == carrier) * HOURS * WEIGHT
            assert table.at[(region, NICE[carrier]), period] == pytest.approx(dispatched)


def test_regional_capacity_csv_and_figure(tmp_path):
    for folder in ("system", "statistics"):
        (tmp_path / folder).mkdir()
    figure = tmp_path / "system" / "bar_regional_capacity_additions.pdf"
    plot_statistics.plot_regional_capacity_additions_bar(regional_network(), figure)
    assert figure.stat().st_size > 0
    table = pd.read_csv(tmp_path / "statistics" / "bar_regional_capacity.csv", index_col=[0, 1])
    assert table.loc[("MISO", "Coal")].tolist() == pytest.approx([80.0, 30.0])


def test_existing_capacity_is_the_one_before_the_solve():
    """Not ``p_nom_max``, which freeze_prior_periods lowers to the capacity kept."""
    n = regional_network()
    assert n.generators.at["coal existing", "p_nom_max"] == 30.0
    existing = plot_statistics.get_currently_installed_capacity(n)["Existing"]
    assert existing[("MISO", "Coal")] == pytest.approx(100.0)
    assert existing[("MISO", "Onshore Wind")] == pytest.approx(50.0)
    # stashed by the myopic loop, whose horizons overwrite p_nom
    n.generators["p_nom_initial"] = n.generators["p_nom"]
    n.generators["p_nom"] = n.generators["p_nom_opt"]
    assert plot_statistics.get_currently_installed_capacity(n).at[("MISO", "Coal"), "Existing"] == pytest.approx(100.0)


def test_capacity_additions_bar_takes_each_periods_capacity(tmp_path, monkeypatch):
    drawn = {}

    def bars(stats, *args):
        drawn.update(stats)
        return plt.figure()

    monkeypatch.setattr(plot_statistics, "stacked_bar_horizons", bars)
    plot_statistics.plot_capacity_additions_bar(regional_network(), [], tmp_path / "bar.pdf")
    table = drawn[""]
    assert list(table.columns) == ["Existing", *PERIODS]
    assert table.loc["Coal"].tolist() == pytest.approx([100.0, 80.0, 30.0])
    assert table.loc["Onshore Wind"].tolist() == pytest.approx([50.0, 90.0, 540.0])
    assert table.loc["Battery Storage"].tolist() == pytest.approx([0.0, 10.0, 80.0])


# line: (capacity in 2030, in 2040, uprate in 2030, in 2040), at a capital cost of 2 per MW
LINES = {"l1": (120.0, 150.0, 20.0, 40.0), "l2": (100.0, 130.0, 0.0, 10.0)}
RECONDUCTORING = 0.5  # cost per MW of uprate
OBJECTIVE_WEIGHTS = [5.0, 4.0]  # of the periods; PyPSA multiplies capex by them


def add_lines(n):
    n.investment_period_weightings["objective"] = OBJECTIVE_WEIGHTS
    n.add("Carrier", "AC", nice_name="Ac")
    for name, (at_2030, at_2040, uprate_2030, uprate_2040) in LINES.items():
        # the second line starts at the other bus, so that they are two rows by bus as well
        bus0, bus1 = ("a", "b") if name == "l1" else ("b", "a")
        n.add("Line", name, bus0=bus0, bus1=bus1, carrier="AC", s_nom=100.0, x=0.1, capital_cost=2.0)
        columns = ["s_nom_2030_opt", "s_nom_opt", "s_nom_uprate_2030_opt", "s_nom_uprate_opt"]
        n.lines.loc[name, columns] = [at_2030, at_2040, uprate_2030, uprate_2040]
        costs = [RECONDUCTORING * uprate_2030, RECONDUCTORING * uprate_2040]
        n.lines.loc[name, ["reconductor_cost_2030_opt", "reconductor_cost_opt"]] = costs
    for port in ("p0", "p1"):
        set_series(n, "Line", port, dict.fromkeys(LINES, 1.0))
    return n


def line_capex(name, period):
    """New build at the capital cost, the uprate at its reconductoring, weighted as the period."""
    i = PERIODS.index(period)
    capacity, uprate = LINES[name][i], LINES[name][2 + i]
    return OBJECTIVE_WEIGHTS[i] * (2.0 * (capacity - uprate) + RECONDUCTORING * uprate)


@pytest.mark.parametrize("groupby", [BY_NAME, ["carrier", "name"], "name", False])
def test_line_capex_by_name_charges_the_uprate_at_its_reconductoring(groupby):
    n = add_lines(network())
    by_name = statistics_with_staged_capacities(n, groupby=groupby).loc["Line"]
    summary = statistics_with_staged_capacities(n).loc[("Line", "Ac")]
    # n.statistics() does not name its index levels: find the one that holds the lines
    level = groupby.index("name") if isinstance(groupby, list) else 0
    for period in PERIODS:
        capex = by_name["Capital Expenditure", period]
        capex.index = capex.index.get_level_values(level)
        for name in LINES:
            assert capex[name] == pytest.approx(line_capex(name, period))
        assert capex.sum() == pytest.approx(summary["Capital Expenditure", period])


def test_line_capex_is_not_corrected_by_bus(caplog):
    """A carrier's correction cannot be split over buses: no row may take all of it."""
    n = add_lines(network())
    stats = statistics_with_staged_capacities(n, groupby=["bus", "carrier"])
    assert "Line capex correction skipped" in caplog.text
    assert "['component', 'bus', 'carrier']" in caplog.text
    plain = OBJECTIVE_WEIGHTS[1] * 2.0 * 150.0
    assert stats.at[("Line", "a", "Ac"), ("Capital Expenditure", 2040)] == pytest.approx(plain)
