"""Transmission under myopic foresight: what one horizon builds, the next keeps and can extend."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pypsa
import pytest
import solve_network as sn_module
from prepare_network import attach_sssc
from summary import transmission_investment
from test_sssc_investment import SSSC, triangle

pytestmark = pytest.mark.skipif(
    "sssc_nom_extendable" not in pypsa.Network().lines.columns,
    reason="needs pypsa-bill (SSSC line attributes)",
)

PERIODS = [2030, 2040]


def solve_myopic(n):
    config = {"electricity": {}, "model_topology": {}, "solving": {"options": {}}, "lines": {"N1_derate": 1.0}}
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": True},
    }
    n.generators["land_region"] = ""  # as add_electricity leaves it: no land-use limit
    mock = MagicMock()
    mock.params.foresight = "myopic"
    with patch.object(sn_module, "snakemake", mock, create=True):
        return sn_module.solve_network(n, config=config, solving=solving, opts=[])


def add_dc_pair(n, p_nom=10.0, capital_cost=1.0):
    n.add("Carrier", "DC")
    for suffix, bus0, bus1 in (("fwd", "a", "c"), ("rev", "c", "a")):
        n.add(
            "Link",
            f"dc_{suffix}",
            bus0=bus0,
            bus1=bus1,
            carrier="DC",
            p_nom=p_nom,
            p_nom_min=p_nom,
            p_nom_extendable=True,
            capital_cost=capital_cost,
            build_year=PERIODS[0],
            lifetime=100,
        )


def test_sssc_built_in_one_horizon_stays_in_the_next():
    """The 2030 load needs SSSCs, the lower 2040 load does not: they are kept, not rebuilt from zero."""
    n = triangle(180, 90)
    attach_sssc(n, SSSC)
    n.lines["capital_cost_sssc"] = 1e-3
    solve_myopic(n)
    lines = n.lines
    built_2030 = lines.sssc_nom_2030_opt
    assert built_2030.sum() > 1.0
    assert (lines.sssc_nom_2040_opt >= built_2030 - 1e-6).all()
    assert (lines.sssc_nom_opt >= built_2030 - 1e-6).all()
    # the floor the loop raised is restored: no SSSC existed before the run
    assert lines.sssc_nom_min.to_numpy() == pytest.approx(0.0)
    assert "sssc_nom_min_initial" not in lines


def test_transmission_links_expand_after_the_first_horizon():
    """A DC link with build_year 2030 is not frozen after 2030: the 2040 load builds more of it."""
    n = triangle(100, 400)
    add_dc_pair(n)
    solve_myopic(n)
    links = n.links
    assert links.at["dc_fwd", "p_nom_2040_opt"] > links.at["dc_fwd", "p_nom_2030_opt"] + 100.0
    # the pair expands together, and the 2030 capacity is kept
    assert links.at["dc_rev", "p_nom_opt"] == pytest.approx(links.at["dc_fwd", "p_nom_opt"], rel=1e-6)
    assert links.at["dc_fwd", "p_nom_2040_opt"] >= links.at["dc_fwd", "p_nom_2030_opt"] - 1e-6
    # before expansion, as the summary reads it
    assert links.loc[["dc_fwd", "dc_rev"], "p_nom_min"].to_numpy() == pytest.approx(10.0)
    assert links.loc[["dc_fwd", "dc_rev"], "p_nom"].to_numpy() == pytest.approx(10.0)
    assert links.loc[["dc_fwd", "dc_rev"], "p_nom_extendable"].all()
    table = transmission_investment(n)
    built = links.at["dc_fwd", "p_nom_2040_opt"] - 10.0  # the pair is one corridor
    assert table.at["HVDC new build [MW]", 2040] == pytest.approx(built, rel=1e-6)


def test_links_other_than_transmission_are_still_frozen():
    n = triangle(100, 100)
    add_dc_pair(n)
    n.add("Carrier", "battery charger")
    n.add("Link", "charger", bus0="a", bus1="b", carrier="battery charger", p_nom_extendable=True, build_year=2030)
    n.config = {"electricity": {}}
    sn_module.mark_staged_transmission(n)
    n.links["p_nom_opt"] = [30.0, 30.0, 5.0]
    sn_module.carry_transmission_forward(n)
    sn_module.freeze_prior_periods(n, 2030)
    links = n.links
    assert links.loc[["dc_fwd", "dc_rev"], "p_nom_extendable"].all()
    assert links.loc[["dc_fwd", "dc_rev"], "p_nom_min"].to_numpy() == pytest.approx(30.0)
    assert not links.at["charger", "p_nom_extendable"]
    assert links.at["charger", "p_nom"] == pytest.approx(5.0)


def test_barrier_leftovers_are_not_carried_to_the_next_horizon():
    """Capacities a horizon left below CARRY_TOLERANCE are neither frozen nor floors."""
    n = triangle(100, 100)
    n.lines["s_nom_extendable"] = True
    n.lines["s_nom_min"] = n.lines.s_nom
    attach_sssc(n, SSSC)
    add_dc_pair(n)
    n.add("Carrier", "solar")
    n.add("Generator", ["tiny", "built"], bus="c", carrier="solar", p_nom_extendable=True, build_year=2030)
    n.config = {"electricity": {}}
    sn_module.mark_staged_transmission(n)
    n.generators.loc[["tiny", "built"], "p_nom_opt"] = [3e-6, 25.0]
    n.lines["s_nom_opt"] = n.lines.s_nom_min.add([4e-3, 0.0, 30.0])
    n.lines["sssc_nom_opt"] = [2e-6, 0.0, 12.0]
    n.links["p_nom_opt"] = n.links.p_nom_min + 5e-3
    s_nom_min = n.lines.s_nom_min.copy()
    sn_module.carry_transmission_forward(n)
    sn_module.freeze_prior_periods(n, 2030)
    assert n.generators.at["tiny", "p_nom"] == 0.0
    assert n.generators.at["built", "p_nom"] == pytest.approx(25.0)
    assert n.lines.s_nom_min.tolist() == pytest.approx([s_nom_min.iloc[0], s_nom_min.iloc[1], s_nom_min.iloc[2] + 30.0])
    assert n.lines.sssc_nom_min.tolist() == pytest.approx([0.0, 0.0, 12.0])
    assert n.links.p_nom_min.tolist() == pytest.approx([10.0, 10.0])


def test_myopic_period_columns_of_line_upgrades():
    n = triangle(100, 100)
    n.lines["reconductored_opt"] = [1.0, 2.0, 3.0]
    n.lines["sssc_nom_opt"] = 4.0
    sn_module.store_myopic_period_columns(n, 2030)
    assert n.lines.reconductored_2030_opt.tolist() == [1.0, 2.0, 3.0]
    assert (n.lines.sssc_nom_2030_opt == 4.0).all()
    assert "dlr_capacity_2030_opt" not in n.lines
    pd.testing.assert_series_equal(n.lines.reconductored_opt, n.lines.reconductored_2030_opt, check_names=False)


def test_tracked_iterations_keep_every_horizon():
    """track_iterations: each horizon's iteration columns get its own name, none is overwritten or duplicated."""
    n = triangle(180, 400)
    n.lines["s_nom_extendable"] = True
    n.lines["s_nom_min"] = n.lines.s_nom
    add_dc_pair(n)
    n.carriers.loc["gas", "co2_emissions"] = 0.5
    n.add(
        "GlobalConstraint", "co2", type="primary_energy", carrier_attribute="co2_emissions", sense="<=", constant=1e12
    )
    config = {"electricity": {}, "model_topology": {}, "solving": {"options": {}}, "lines": {"N1_derate": 1.0}}
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": False, "track_iterations": True, "max_iterations": 2, "min_iterations": 1},
    }
    n.generators["land_region"] = ""
    mock = MagicMock()
    mock.params.foresight = "myopic"
    with patch.object(sn_module, "snakemake", mock, create=True):
        sn_module.solve_network(n, config=config, solving=solving, opts=[])

    for static in (n.lines, n.links, n.global_constraints):
        assert static.columns.is_unique
    for horizon in PERIODS:
        assert f"s_nom_opt_iter0_h{horizon}" in n.lines
        assert f"s_nom_opt_iter1_h{horizon}" in n.lines
        assert f"p_nom_opt_iter1_h{horizon}" in n.links
        assert f"mu_iter1_h{horizon}" in n.global_constraints
    assert "s_nom_opt_1" not in n.lines and "mu_1" not in n.global_constraints
    # the 2030 iterations are 2030's, not overwritten by 2040's larger build
    assert n.lines.s_nom_opt_iter1_h2030.sum() < n.lines.s_nom_opt_iter1_h2040.sum()


def test_carried_sssc_floor_fits_the_line_floor():
    """A line grown less than CARRY_TOLERANCE keeps its floor; its SSSC floor is capped to fit it."""
    n = triangle(100, 100)
    n.lines["s_nom_extendable"] = True
    n.lines["s_nom_min"] = [1083.23, 200.0, 200.0]
    attach_sssc(n, SSSC)
    n.lines["sssc_nom_max_pu"] = 0.3
    n.config = {"electricity": {}}
    # line ac as in the 3072s run: grew 0.0016 MW, SSSC built at its share of the grown line
    n.lines["s_nom_opt"] = n.lines.s_nom_min.add([0.00155, 0.0, 50.0])
    n.lines["sssc_nom_opt"] = 0.3 * n.lines.s_nom_opt - [0.00035, 0.0, 0.0]
    sn_module.carry_transmission_forward(n)
    lines = n.lines
    assert lines.at["ac", "s_nom_min"] == pytest.approx(1083.23, abs=1e-12)
    assert (lines.sssc_nom_min <= 0.3 * lines.s_nom_min + 1e-12).all()
    assert lines.at["ac", "sssc_nom_min"] == pytest.approx(0.3 * 1083.23, abs=1e-9)
    # a real build is carried in full
    assert lines.at["bc", "s_nom_min"] == pytest.approx(250.0)
    assert lines.at["bc", "sssc_nom_min"] == pytest.approx(75.0)
