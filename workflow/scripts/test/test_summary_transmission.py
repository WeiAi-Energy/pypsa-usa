"""Transmission per investment period in the postprocessing (summary.py)."""

import os
import sys

import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from summary import line_capex_correction, period_capacity, statistics_with_staged_capacities, transmission_investment
from test_line_upgrades import solve, triangle, volume_limit

pytestmark = pytest.mark.skipif(
    "s_nom_uprate_max" not in pypsa.Network().lines.columns,
    reason="needs pypsa-bill (staged capacities, uprate)",
)


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    n = triangle(periods=(2030, 2040), loads={2030: 110.0, 2040: 160.0})
    n.lines["s_nom_staged"] = True
    volume_limit(n)
    solve(n, reconductor=True, dlr=True, data={"reconductor_cost": 5.0, "dlr_cost": 1.0})
    # as the postprocessing reads it: from the solved network's file
    path = tmp_path_factory.mktemp("solved") / "network.nc"
    n.export_to_netcdf(path)
    return pypsa.Network(path)


def test_period_capacity_takes_each_periods_capacity(solved):
    lines = solved.lines
    assert "s_nom_2030_opt" in lines
    # the staged line takes its 2030 capacity, the others (not staged) their s_nom_opt
    at_2030 = period_capacity(lines, "s_nom", 2030)
    assert at_2030["ac"] == lines.at["ac", "s_nom_2030_opt"]
    assert at_2030[["ab", "bc"]].tolist() == lines.loc[["ab", "bc"], "s_nom_opt"].tolist()
    assert (period_capacity(lines, "s_nom", 2040) == lines.s_nom_opt).all()
    assert lines.at["ac", "s_nom_2030_opt"] <= lines.at["ac", "s_nom_opt"] + 1e-6


def test_investment_table_splits_the_added_capacity(solved):
    table = transmission_investment(solved)
    lines = solved.lines
    for period, suffix in ((2030, "_2030"), (2040, "")):
        added = period_capacity(lines, "s_nom", period)["ac"] - 100.0
        rec = lines.at["ac", f"reconductored{suffix}_opt"]
        assert table.at["AC lines: added [MW]", period] == pytest.approx(added, abs=1e-4)
        assert table.at["Reconductoring [MW]", period] == pytest.approx(rec, abs=1e-4)
        assert table.at["AC new build [MW]", period] == pytest.approx(added - rec, abs=1e-4)
        # piecewise per voltage class: 5 per class of S0 = 100 MW, times the share
        assert table.at["Reconductoring capex [USD/a]", period] == pytest.approx(5.0 * rec / 100.0, abs=1e-6)
        dlr = lines.at["ac", f"dlr_capacity{suffix}_opt"]
        assert table.at["DLR [MW of lines]", period] == pytest.approx(dlr, abs=1e-4)


def test_statistics_charge_the_uprate_at_its_reconductoring(solved):
    stats = statistics_with_staged_capacities(solved)
    plain = solved.statistics()
    row = stats.index[stats.index.get_level_values(0) == "Line"][0]
    for period, last in ((2030, False), (2040, True)):
        correction = float(line_capex_correction(solved, period, last).sum())
        lines = solved.lines
        capacity = period_capacity(lines, "s_nom", period)
        expected = float((capacity * lines.capital_cost).sum()) + correction
        assert stats.at[row, ("Capital Expenditure", period)] == pytest.approx(expected, rel=1e-6)
    # the earlier period no longer shows the last period's capacity
    assert stats.at[row, ("Optimal Capacity", 2030)] == pytest.approx(
        float(period_capacity(solved.lines, "s_nom", 2030).sum()), rel=1e-6
    )
    assert stats.at[row, ("Optimal Capacity", 2030)] < plain.at[row, ("Optimal Capacity", 2030)]
    assert plain.at[row, ("Optimal Capacity", 2030)] == pytest.approx(float(solved.lines.s_nom_opt.sum()), rel=1e-6)


def test_disaggregated_line_capex_sums_to_the_summary(solved):
    summary = statistics_with_staged_capacities(solved).loc["Line"]
    by_name = statistics_with_staged_capacities(solved, groupby=["name", "bus", "carrier"]).loc["Line"]
    plain = solved.statistics(groupby=["name", "bus", "carrier"]).loc["Line"]
    for period, last in ((2030, False), (2040, True)):
        key = ("Capital Expenditure", period)
        # PyPSA rounds each row to 0.01
        assert by_name[key].sum() == pytest.approx(summary[key].sum(), abs=0.02)
        correction = line_capex_correction(solved, period, last)
        assert abs(correction["ac"]) > 0.1  # well above the rounding
        if last:
            assert (by_name[key] - plain[key]).sum() == pytest.approx(correction.sum(), abs=1e-6)
