"""Tests of opts.small_limits: dispatch limits below CARRY_TOLERANCE are set to zero in the model."""

import sys
from pathlib import Path

import pandas as pd
import pypsa
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from constants import CARRY_TOLERANCE
from opts.small_limits import drop_small_dispatch_limits


@pytest.fixture
def network():
    n = pypsa.Network(snapshots=range(3))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=10.0)
    n.add("Generator", "gas", bus="bus", p_nom=20.0, marginal_cost=50.0)
    p_max_pu = pd.Series([0.05, 0.5, 0.0], index=n.snapshots)
    n.add("Generator", "small wind", bus="bus", p_nom=0.1, p_max_pu=p_max_pu)
    n.add("Generator", "wind", bus="bus", p_nom=10.0, p_max_pu=p_max_pu)
    n.add("Generator", "must-run", bus="bus", p_nom=0.005, p_min_pu=1.0)
    return n


def test_small_limits_are_zeroed_in_the_model_only(network):
    n = network
    n.optimize.create_model()
    assert drop_small_dispatch_limits(n) == 1
    rhs = n.model.constraints["Generator-fix-p-upper"].rhs.to_pandas()
    assert rhs["small wind"].tolist() == pytest.approx([0.0, 0.05, 0.0])
    assert rhs["wind"].tolist() == pytest.approx([0.5, 5.0, 0.0])
    assert rhs["gas"].tolist() == pytest.approx([20.0] * 3)
    # zero would contradict the must-run output
    assert rhs["must-run"].tolist() == pytest.approx([0.005] * 3)
    assert n.generators_t.p_max_pu["small wind"].iloc[0] == 0.05
    assert 0.1 * 0.05 < CARRY_TOLERANCE


def test_solves_with_small_limits_dropped(network):
    n = network
    status, _ = n.optimize(
        solver_name="highs",
        extra_functionality=lambda network, sns: drop_small_dispatch_limits(network),
    )
    assert status == "ok"
    assert n.generators_t.p["small wind"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert n.generators_t.p["small wind"].iloc[1] == pytest.approx(0.05)


def test_without_fixed_generators():
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=1.0)
    n.add("Generator", "new", bus="bus", p_nom_extendable=True, capital_cost=1.0)
    n.optimize.create_model()
    assert drop_small_dispatch_limits(n) == 0
