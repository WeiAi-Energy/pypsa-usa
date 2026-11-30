"""Myopic foresight with the iterative transmission expansion, reconductoring, DLR, SSSCs and HVDC."""

from unittest.mock import MagicMock, patch

import pypsa
import pytest
import solve_network as sn_module
from opts.line_upgrades import CARRY_TOLERANCE, attach_line_upgrades
from summary import system_costs
from test_line_upgrades import N1, upgrade_data
from test_system_costs import network

pytestmark = pytest.mark.skipif(
    "s_nom_uprate_max" not in pypsa.Network().lines.columns,
    reason="needs pypsa-bill (staged capacities, uprate, SSSC, warm start)",
)

PERIODS = (2030, 2040)
TOL = CARRY_TOLERANCE  # MW, what one horizon carries to the next may fall short by this


def solve_myopic_iterative(n, warm_start=True, method="fp"):
    config = {
        "electricity": {},
        "model_topology": {},
        "solving": {"options": {}},
        "lines": {"N1_derate": N1},
        "costs": {},
    }
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        # slp without the proximal term solves LPs, which HiGHS can
        "options": {
            "skip_iterations": False,
            "iteration_method": method,
            "max_iterations": 4,
            "proximal_weight": 0.0,
        },
    }
    mock = MagicMock()
    mock.params.foresight = "myopic"
    run_optimize = sn_module.run_optimize

    def cold(*args, warm_start=False, **kwargs):
        return run_optimize(*args, warm_start=False, **kwargs)

    with (
        patch.object(sn_module, "snakemake", mock, create=True),
        patch.object(sn_module, "run_optimize", run_optimize if warm_start else cold),
    ):
        return sn_module.solve_network(n, config=config, solving=solving, opts=[])


def upgraded(n):
    classes, per_line, hourly = upgrade_data(n, reconductor_cost=20.0, dlr_cost=5.0, dlr_new_cost=1.0, uprate=20.0)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    return n


@pytest.fixture(scope="module")
def solved():
    return solve_myopic_iterative(upgraded(network()))


def test_every_horizon_iterates_and_is_recorded(solved):
    records = solved.meta[sn_module.MYOPIC_META_KEY]
    assert list(records) == [str(p) for p in PERIODS]
    for record in records.values():
        assert record["status"] == "ok"
        assert len(record["iterations"]) >= 2
        assert record["total"] == pytest.approx(record["objective"] + record["cost_table_adjustment"])
    log = solved.iteration_log
    assert list(log.index.get_level_values("period").unique()) == list(PERIODS)
    assert solved.objective == pytest.approx(sum(r["total"] for r in records.values()), rel=1e-12)


def test_what_a_horizon_builds_the_next_keeps(solved):
    lines, links = solved.lines, solved.links
    for attr in ("s_nom", "s_nom_uprate", "reconductored", "dlr_capacity", "sssc_nom"):
        early, late = lines[f"{attr}_2030_opt"].fillna(0.0), lines[f"{attr}_2040_opt"].fillna(0.0)
        assert (late >= early - TOL).all(), attr
    assert (links.p_nom_2040_opt >= links.p_nom_2030_opt - TOL).all()
    # the 2040 load needs more than the 2030 grid: the line grows
    assert lines.at["ac", "s_nom_2040_opt"] > lines.at["ac", "s_nom_2030_opt"] + 1.0
    # the floors the loop raised are restored
    assert lines.at["ac", "s_nom_min"] == pytest.approx(100.0)
    assert (lines.sssc_nom_min == 0.0).all()


def test_costs_in_the_objective_sum_to_it(solved):
    """As for a perfect-foresight solve: the horizons' objectives, adjusted, sum to the cost table."""
    costs = system_costs(solved)
    total = costs.loc[costs.in_objective.astype(bool), "discounted_cost"].sum()
    assert total == pytest.approx(solved.objective, rel=1e-6)
    # per horizon as well
    by_period = costs[costs.in_objective.astype(bool)].groupby("period").discounted_cost.sum()
    for period, record in solved.meta[sn_module.MYOPIC_META_KEY].items():
        assert by_period[int(period)] == pytest.approx(record["total"], rel=1e-6)


def test_slp_in_every_horizon():
    """The sequential LP runs in each horizon (one investment period of several, unstaged lines)."""
    n = solve_myopic_iterative(upgraded(network()), method="slp")
    for record in n.meta[sn_module.MYOPIC_META_KEY].values():
        assert record["status"] == "ok"
        assert all(it["linearised"] for it in record["iterations"][1:])
    costs = system_costs(n)
    total = costs.loc[costs.in_objective.astype(bool), "discounted_cost"].sum()
    assert total == pytest.approx(n.objective, rel=1e-6)


def test_next_horizon_starts_from_the_last_one():
    """With the same load in both periods, the warm-started 2040 iteration starts where 2030 ended."""

    def first_step(warm_start):
        n = upgraded(network())
        p_set = n.loads_t.p_set
        p_set.loc[2040] = p_set.loc[2030].to_numpy()
        solve_myopic_iterative(n, warm_start=warm_start)
        return n.iteration_log.loc[2040, "msq"].iloc[0]

    cold, warm = first_step(False), first_step(True)
    assert cold > 1e-2
    assert warm < 0.1 * cold
