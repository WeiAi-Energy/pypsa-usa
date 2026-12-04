"""System cost table of the postprocessing (summary.system_costs), checked against the objective."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pypsa
import pytest
import solve_network as sn_module
from opts.line_upgrades import attach_line_upgrades
from prepare_network import attach_sssc
from summary import system_costs
from test_line_upgrades import N1, triangle, upgrade_data
from test_myopic_transmission import add_dc_pair, solve_myopic
from test_sssc_investment import SSSC

pytestmark = pytest.mark.skipif(
    "s_nom_uprate_max" not in pypsa.Network().lines.columns,
    reason="needs pypsa-bill (staged capacities, uprate, SSSC)",
)

WEIGHTS = {2030: 9.0, 2040: 7.5}  # discounted years of each 10-year period


def network() -> pypsa.Network:
    """
    Every cost the table splits: new build, a retirable existing plant, storage, HVDC, line upgrades, SSSC.

    Cheap generation at ``a``, the growing load at ``c``: transmission (reconductoring, DLR,
    SSSC, new build, HVDC, each capped) and the existing gas plant at ``c`` share the
    import; solar at ``c`` only shines in the first hour, which the battery shifts.
    """
    n = triangle(periods=(2030, 2040), loads={2030: 200.0, 2040: 420.0})
    n.lines["carrier"] = "AC"
    # each snapshot stands for half a year; storage moves energy hour to hour
    weightings = pd.DataFrame(4380.0, index=n.snapshots, columns=n.snapshot_weightings.columns)
    weightings["stores"] = 1.0
    n.snapshot_weightings = weightings
    n.investment_period_weightings["years"] = 10.0
    n.investment_period_weightings["objective"] = pd.Series(WEIGHTS)
    n.add("Carrier", ["AC", "solar", "gas", "battery"])
    n.generators["carrier"] = "gas"
    sun = pd.Series([1.0, 0.0] * 2, index=n.snapshots)
    n.add(
        "Generator",
        "solar",
        bus="c",
        carrier="solar",
        p_nom_extendable=True,
        p_nom_max=300.0,
        capital_cost=30000.0,
        p_max_pu=sun,
        build_year=2030,
        lifetime=100,
    )
    n.add(
        "Generator",
        "c gas existing",
        bus="c",
        carrier="gas",
        p_nom=40.0,
        p_nom_max=40.0,
        p_nom_extendable=True,
        capital_cost=500.0,  # its fixed O&M
        marginal_cost=60.0,
        build_year=2020,
        lifetime=100,
    )
    n.add(
        "StorageUnit",
        "battery",
        bus="c",
        carrier="battery",
        p_nom_extendable=True,
        p_nom_max=50.0,
        capital_cost=800.0,
        max_hours=4,
        marginal_cost=0.5,
        build_year=2030,
        lifetime=100,
    )
    add_dc_pair(n, capital_cost=400.0)
    n.links["p_nom_max"] = 30.0
    attach_sssc(n, SSSC)
    n.lines["capital_cost_sssc"] = 20.0
    n.lines["capital_cost"] = 600.0
    n.lines.loc["ac", "s_nom_max"] = 130.0  # 30 MW of new build, reconductoring on top
    n.generators["land_region"] = ""
    return n


def solve_perfect(n, boxed=False):
    config = {
        "electricity": {},
        "model_topology": {},
        "solving": {"options": {}},
        "lines": {"N1_derate": N1},
    }
    # fp fixes the lines in the final solve; slp boxes them (without the proximal term,
    # whose QP HiGHS does not solve reliably)
    method = {"iteration_method": "slp", "proximal_weight": 0.0} if boxed else {"iteration_method": "fp"}
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": False, "max_iterations": 3, **method},
    }
    mock = MagicMock()
    mock.params.foresight = "perfect"
    with patch.object(sn_module, "snakemake", mock, create=True):
        return sn_module.solve_network(n, config=config, solving=solving, opts=[])


# the final solve of the iterative expansion with the lines fixed, and boxed (final_capacity_box)
@pytest.fixture(scope="module", params=[False, True], ids=["fixed", "boxed"])
def solved(request):
    n = network()
    classes, per_line, hourly = upgrade_data(n, reconductor_cost=20.0, dlr_cost=5.0, dlr_new_cost=1.0, uprate=20.0)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    solve_perfect(n, boxed=request.param)
    assert n.final_solve == ("boxed" if request.param else "fixed")
    return n


def cost(costs, period, cost_type, technology):
    rows = costs[(costs.period == period) & (costs.cost_type == cost_type) & (costs.technology == technology)]
    return float(rows.annual_cost.sum())


def test_costs_in_the_objective_sum_to_it(solved):
    costs = system_costs(solved)
    total = costs.loc[costs.in_objective.astype(bool), "discounted_cost"].sum()
    expected = solved.objective
    if solved.final_solve == "boxed":
        # as with skip_iterations, the boxed final solve charges the extendable lines and DC
        # links on all their capacity, which the table does not count
        lines = solved.lines[solved.lines.s_nom_extendable]
        links = solved.links[solved.links.p_nom_extendable & (solved.links.carrier == "DC")]
        existing = (lines.capital_cost * lines.s_nom_min).sum() + (links.capital_cost * links.p_nom_min).sum()
        expected -= existing * solved.investment_period_weightings.objective.sum()
    assert total == pytest.approx(expected, rel=1e-6)


def test_discounting_and_period_lengths(solved):
    costs = system_costs(solved)
    assert (costs.discounted_cost == costs.annual_cost * costs.period.map(WEIGHTS)).all()
    assert (costs.undiscounted_cost == costs.annual_cost * 10.0).all()


def test_transmission_split(solved):
    costs = system_costs(solved)
    lines, links = solved.lines, solved.links
    for period, suffix in ((2030, "_2030"), (2040, "")):
        sssc = lines[f"sssc_nom{suffix}_opt"].sum() * 20.0
        assert cost(costs, period, "investment", "SSSC") == pytest.approx(sssc, rel=1e-9)
        rec = lines[f"reconductor_cost{suffix}_opt"].sum()
        assert cost(costs, period, "investment", "AC reconductoring") == pytest.approx(rec, rel=1e-9)
        assert cost(costs, period, "investment", "AC DLR") == pytest.approx(lines[f"dlr_cost{suffix}_opt"].sum())
        capacity = lines.at["ac", f"s_nom{suffix}_opt"] if suffix else lines.at["ac", "s_nom_opt"]
        uprate = lines.at["ac", f"s_nom_uprate{suffix}_opt"]
        new_build = 600.0 * max(capacity - 100.0 - uprate, 0.0)
        assert cost(costs, period, "investment", "AC new build") == pytest.approx(new_build, abs=1e-6)
        dc = links[f"p_nom_{period}_opt"] - 10.0
        assert cost(costs, period, "investment", "HVDC") == pytest.approx(400.0 * dc.sum(), abs=1e-6)


def test_assets_and_variable_costs(solved):
    costs = system_costs(solved)
    g = solved.generators
    for period in (2030, 2040):
        assert cost(costs, period, "investment", "solar") == pytest.approx(
            g.at["solar", "capital_cost"] * g.at["solar", "p_nom_opt"]
        )
        kept = 500.0 * g.at["c gas existing", "p_nom_opt"]
        assert cost(costs, period, "fixed O&M existing", "gas") == pytest.approx(kept)
        dispatch = solved.generators_t.p.loc[period]
        mc = solved.generators.marginal_cost
        gas = (dispatch[["cheap", "dear", "c gas existing"]] * mc[["cheap", "dear", "c gas existing"]]).sum().sum()
        assert cost(costs, period, "variable", "gas") == pytest.approx(4380.0 * gas, rel=1e-9)
    # the network builds every kind of cost the table splits
    built = costs[costs.annual_cost > 1.0].groupby(["cost_type", "technology"]).size().index
    for kind in [
        ("investment", t) for t in ("solar", "battery", "HVDC", "AC new build", "AC reconductoring", "AC DLR", "SSSC")
    ] + [("fixed O&M existing", "gas"), ("variable", "gas"), ("variable", "battery")]:
        assert kind in built, kind


def test_myopic_costs_per_horizon():
    n = network()
    n.lines["s_nom_extendable"] = False
    n.generators.loc["c gas existing", "p_nom_extendable"] = True
    solve_myopic(n)
    costs = system_costs(n)
    lines = n.lines
    for period in (2030, 2040):
        sssc = lines[f"sssc_nom_{period}_opt"].sum() * 20.0
        assert cost(costs, period, "investment", "SSSC") == pytest.approx(sssc, rel=1e-9)
        kept = 500.0 * n.generators.at["c gas existing", f"p_nom_{period}_opt"]
        assert cost(costs, period, "fixed O&M existing", "gas") == pytest.approx(kept)
    # what each horizon built is charged in every later period
    assert cost(costs, 2040, "investment", "SSSC") >= cost(costs, 2030, "investment", "SSSC") - 1e-6
