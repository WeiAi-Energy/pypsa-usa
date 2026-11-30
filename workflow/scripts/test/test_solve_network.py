"""
End-to-end tests for solve_network().

These tests call solve_network() directly, exercising the full extra_functionality
dispatch path that runs on Oak. They depend on the 8-bus, 3-period fixture network.

test_network.nc is gitignored — build it with:
    uv run workflow/scripts/test/fixtures/build_test_network.py
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import solve_network as sn_module

FIXTURE_NETWORK = os.path.join(os.path.dirname(__file__), "fixtures", "test_network.nc")


@pytest.fixture
def e2e_network():
    """Load the realistic 8-bus, 3-period fixture network."""
    if not os.path.exists(FIXTURE_NETWORK):
        pytest.skip(
            f"Fixture network not found: {FIXTURE_NETWORK}. "
            "Run workflow/scripts/test/fixtures/build_test_network.py to generate it.",
        )
    return pypsa.Network(FIXTURE_NETWORK)


def _solving():
    """Minimal solving config — skip iterative line expansion for speed."""
    return {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": True},
    }


def _config(foresight="perfect", erm=None):
    cfg = {"foresight": foresight, "electricity": {}}
    if erm:
        cfg["electricity"]["erm"] = erm
    return cfg


def _mock_snakemake(foresight, output=None):
    mock = MagicMock()
    mock.params.foresight = foresight
    if output is not None:
        mock.output = [str(output)]
    return mock


@pytest.mark.skip(
    reason="pre-existing failure on v1-epic: fixture model solves to infeasible_or_unbounded on the old (pypsa 0.32) and new (pypsa 1.2) stacks alike; stale prepare_brownfield mock also removed in the v1 migration",
)
def test_e2e_solve_network_myopic(e2e_network, tmp_path):
    """ERM constraint added in every period of the myopic loop via solve_network()."""
    n = e2e_network.copy()
    output_nc = tmp_path / "result.nc"

    with (
        patch.object(sn_module, "snakemake", _mock_snakemake("myopic", output=output_nc), create=True),
    ):
        result = sn_module.solve_network(
            n,
            _config("myopic", erm={"all": 0.15}),
            _solving(),
            opts=["ERM"],
        )

    # solve_network saves a per-period .nc for each investment period
    for period in e2e_network.investment_periods:
        assert (tmp_path / f"result_period_{period}.nc").exists(), f"Missing period file for {period}"

    assert "GlobalConstraint-all_ERM" in result.model.constraints


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("gurobipy") is None,
    reason="the IIS needs Gurobi",
)
def test_infeasible_solve_logs_an_iis(tmp_path, monkeypatch, caplog):
    """An infeasible model gets its IIS logged and written before the error is raised."""
    import linopy

    if "gurobi" not in linopy.available_solvers:
        pytest.skip("gurobi not available")
    monkeypatch.chdir(tmp_path)
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "b")
    n.add("Generator", "g", bus="b", p_nom=50.0, marginal_cost=1.0)
    n.add("Load", "d", bus="b", p_set=100.0)
    with caplog.at_level("ERROR"), pytest.raises(RuntimeError, match="infeasible"):
        sn_module.run_optimize(n, False, True, {}, solver_name="gurobi", solver_options={"OutputFlag": 0})
    text = caplog.text
    assert "IIS:" in text
    assert "Generator-p" in text  # the generator's dispatch bound is part of the conflict
    assert list(tmp_path.glob("*.ilp"))


def test_cycle_basis_time_budget_is_configured():
    cycle_basis = pytest.importorskip("pypsa.cycle_basis")
    n = pypsa.Network()
    sn_module.configure_cycle_basis(n, {})
    assert cycle_basis.network_config(n).time_budget == pytest.approx(sn_module.CYCLE_BASIS_TIME_BUDGET)
    sn_module.configure_cycle_basis(n, {"cycle_basis_time_budget": 20})
    assert cycle_basis.network_config(n).time_budget == pytest.approx(20.0)
