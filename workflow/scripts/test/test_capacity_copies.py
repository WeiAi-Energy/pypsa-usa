"""Per representative period copies of the capacity variables (solving.options.capacity_copies)."""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from opts.capacity_copies import NAME, add_capacity_copies
from opts.representative_periods import add_representative_period_constraints, block_ids
from select_representative_periods import META_KEY, apply_representative_periods
from test_representative_periods import CONFIG, _network


def _solve(copies):
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}

    def extra_functionality(n, sns):
        add_representative_period_constraints(n, sns)
        if copies:
            add_capacity_copies(n, sns)

    status, _ = n.optimize(
        solver_name="highs",
        multi_investment_periods=True,
        extra_functionality=extra_functionality,
    )
    assert status == "ok"
    return n


def test_copies_leave_the_optimum_unchanged():
    plain, copied = _solve(False), _solve(True)
    assert copied.objective == pytest.approx(plain.objective, rel=1e-6)
    np.testing.assert_allclose(copied.generators.p_nom_opt, plain.generators.p_nom_opt, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(copied.storage_units.p_nom_opt, plain.storage_units.p_nom_opt, rtol=1e-5, atol=1e-3)


def test_each_period_uses_its_own_copy():
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}
    n.optimize.create_model(multi_investment_periods=True)
    m = n.model
    sns = m.variables["Generator-p"].indexes["snapshot"]
    add_representative_period_constraints(n, sns)
    add_capacity_copies(n, sns)

    blocks = block_ids(n, sns)
    copies = m.variables[NAME].labels.to_numpy()
    original = m.variables["Generator-p_nom"].labels.sel(name="gas").item()
    upper = m.constraints["Generator-ext-p-upper"].vars.sel(name="gas")
    used = upper.transpose("snapshot", ...).to_numpy()
    # the dispatch limits no longer use the original capacity column ...
    assert not (used == original).any()
    # ... but one copy per period, the same for every snapshot of the period
    copy_of = np.where(np.isin(used, copies), used, -1).max(axis=1)
    assert (copy_of >= 0).all()
    for block in np.unique(blocks):
        assert len(np.unique(copy_of[blocks == block])) == 1
    assert len(np.unique(copy_of)) == len(np.unique(blocks))
    # every copy equals its original
    equality = m.constraints[f"{NAME}-equality"]
    assert (equality.coeffs.to_numpy() == [1.0, -1.0]).all()
    for copy in np.unique(copy_of):
        row = equality.vars.to_numpy()[np.flatnonzero(equality.vars.to_numpy()[:, 0] == copy)[0]]
        assert row[1] == original


def test_storage_capacity_is_not_copied():
    """Copies of StorageUnit-p_nom stalled the barrier (module docstring): the limits keep the original."""
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}
    n.optimize.create_model(multi_investment_periods=True)
    m = n.model
    sns = m.variables["Generator-p"].indexes["snapshot"]
    add_representative_period_constraints(n, sns)
    add_capacity_copies(n, sns)

    ext = n.storage_units.index[n.storage_units.p_nom_extendable]
    assert not ext.empty
    original = m.variables["StorageUnit-p_nom"].labels.sel(name=ext).to_numpy()
    copies = m.variables[NAME].labels.to_numpy()
    for attr in ("state_of_charge", "p_dispatch", "p_store"):
        used = m.constraints[f"StorageUnit-ext-{attr}-upper"].vars.sel(name=ext).to_numpy()
        assert np.isin(original, used).all()
        assert not np.isin(used, copies).any()
    # the copies of the other capacities stay
    equality = m.constraints[f"{NAME}-equality"].vars.to_numpy()
    assert not np.isin(equality[:, 1], original).any()
    assert np.isin(m.variables["Generator-p_nom"].labels.to_numpy(), equality[:, 1]).any()
