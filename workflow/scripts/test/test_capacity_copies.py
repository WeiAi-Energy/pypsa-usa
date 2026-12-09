"""Per representative period copies of the capacity variables (solving.options.capacity_copies)."""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from opts.capacity_copies import BOUNDED, NAME, add_capacity_copies
from opts.representative_periods import add_representative_period_constraints, block_ids
from select_representative_periods import META_KEY, apply_representative_periods
from test_representative_periods import CONFIG, _network


def _solve(copies, storage=True, bounded=False):
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}

    def extra_functionality(n, sns):
        add_representative_period_constraints(n, sns)
        if copies:
            add_capacity_copies(n, sns, storage=storage, bounded=bounded)

    status, _ = n.optimize(
        solver_name="highs",
        multi_investment_periods=True,
        extra_functionality=extra_functionality,
    )
    assert status == "ok"
    return n


@pytest.mark.parametrize(("storage", "bounded"), [(True, False), (False, False), (True, True)])
def test_copies_leave_the_optimum_unchanged(storage, bounded):
    plain, copied = _solve(False), _solve(True, storage=storage, bounded=bounded)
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


def test_bounded_copies_take_the_bounds_of_their_original():
    """bounded=True: each copy has the lower and upper bound of the capacity it copies."""
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}
    n.optimize.create_model(multi_investment_periods=True)
    m = n.model
    sns = m.variables["Generator-p"].indexes["snapshot"]
    add_representative_period_constraints(n, sns)
    add_capacity_copies(n, sns, bounded=True)

    copies = m.variables[NAME]
    pairs = m.constraints[f"{NAME}-equality"].vars.to_numpy()
    lower, upper = copies.lower.to_numpy(), copies.upper.to_numpy()
    g = n.generators
    for name in g.index[g.p_nom_extendable]:
        original = m.variables["Generator-p_nom"].labels.sel(name=name).item()
        rows = np.flatnonzero(pairs[:, 1] == original)
        assert rows.size
        at = np.searchsorted(copies.labels.to_numpy(), pairs[rows, 0])
        np.testing.assert_allclose(lower[at], g.at[name, "p_nom_min"])
        expected_upper = g.at[name, "p_nom_max"]
        np.testing.assert_allclose(upper[at], expected_upper if np.isfinite(expected_upper) else np.inf)


def test_bounded_leaves_line_copies_free():
    """bounded=True bounds only the copies of BOUNDED; line capacity copies stay free."""
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}
    n.add("Bus", "z2", carrier="AC", country="US", reeds_zone="p2", reeds_state="CA", interconnect="western")
    n.add("Load", "load2", bus="z2", p_set=50.0)
    n.add(
        "Line",
        "z1-z2",
        bus0="z1",
        bus1="z2",
        x=0.1,
        r=0.01,
        s_nom_extendable=True,
        s_nom_max=500,
        capital_cost=10,
        build_year=2030,
        lifetime=40,
    )
    n.optimize.create_model(multi_investment_periods=True)
    m = n.model
    sns = m.variables["Generator-p"].indexes["snapshot"]
    add_representative_period_constraints(n, sns)
    add_capacity_copies(n, sns, bounded=True)

    assert "Line-s_nom" not in BOUNDED
    copies = m.variables[NAME]
    pairs = m.constraints[f"{NAME}-equality"].vars.to_numpy()
    at = np.searchsorted(copies.labels.to_numpy(), pairs[:, 0])
    lower, upper = copies.lower.to_numpy()[at], copies.upper.to_numpy()[at]
    line = m.variables["Line-s_nom"].labels.to_numpy().ravel()
    of_line = np.isin(pairs[:, 1], line)
    assert of_line.any()
    assert np.isneginf(lower[of_line]).all() and np.isposinf(upper[of_line]).all()
    gen = m.variables["Generator-p_nom"].labels.to_numpy().ravel()
    of_gen = np.isin(pairs[:, 1], gen)
    assert of_gen.any() and np.isfinite(lower[of_gen]).all()


def _storage_limits(storage=None):
    n = _network()
    n.meta = {META_KEY: apply_representative_periods(n, CONFIG)}
    n.optimize.create_model(multi_investment_periods=True)
    m = n.model
    sns = m.variables["Generator-p"].indexes["snapshot"]
    add_representative_period_constraints(n, sns)
    if storage is None:
        add_capacity_copies(n, sns)
    else:
        add_capacity_copies(n, sns, storage=storage)

    ext = n.storage_units.index[n.storage_units.p_nom_extendable]
    assert not ext.empty
    original = m.variables["StorageUnit-p_nom"].labels.sel(name=ext).to_numpy()
    copies = m.variables[NAME].labels.to_numpy()
    used = {
        attr: m.constraints[f"StorageUnit-ext-{attr}-upper"].vars.sel(name=ext).to_numpy()
        for attr in ("state_of_charge", "p_dispatch", "p_store")
    }
    return m, original, copies, used


@pytest.mark.parametrize("storage", [None, True])
def test_storage_capacity_is_copied_by_default(storage):
    """By default (capacity_copies_storage: true) the storage limits use per-period copies."""
    m, original, copies, used = _storage_limits(storage=storage)
    for limits in used.values():
        assert not np.isin(original, limits).any()
        assert np.isin(limits, copies).any()
    equality = m.constraints[f"{NAME}-equality"].vars.to_numpy()
    assert np.isin(original, equality[:, 1]).all()


def test_storage_capacity_is_not_copied_without_storage():
    """storage=False (capacity_copies_storage: false): the storage limits keep the original column."""
    m, original, copies, used = _storage_limits(storage=False)
    for limits in used.values():
        assert np.isin(original, limits).all()
        assert not np.isin(limits, copies).any()
    # the copies of the other capacities stay
    equality = m.constraints[f"{NAME}-equality"].vars.to_numpy()
    assert not np.isin(equality[:, 1], original).any()
    assert np.isin(m.variables["Generator-p_nom"].labels.to_numpy(), equality[:, 1]).any()
