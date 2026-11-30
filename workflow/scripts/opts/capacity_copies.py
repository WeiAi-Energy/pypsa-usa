"""
One copy of each capacity variable per representative period (`solving.options.capacity_copies`).

A capacity variable (any variable without a snapshot dimension, e.g. ``Generator-p_nom``,
``Line-s_nom_2030`` or a reconductoring share) enters the dispatch constraints of every snapshot.
Its column then couples all those rows, and in the normal equations ``A D A'`` of the barrier
method it forms a dense block over all snapshots. Here each snapshot-indexed constraint uses a
copy of the variable for the representative period of its snapshot, and the copies equal the
original variable:

    x_k = x        for every representative period k that uses x

The model is unchanged; the columns are shorter, at the cost of one equality per copy. Gurobi's
presolve would substitute the copies back, so ``solve_network`` turns its aggregation off
(``Aggregate=0``): on the 3071-bus test the barrier factor then shrank from 9.6e8 to 2.2e8
nonzeros (``AA'`` from 1.6e8 to 3.8e7). Constraints
without a snapshot dimension (policy targets, ll limits) and the objective keep the original
variable. Apply it last in ``extra_functionality``, after every constraint has been added.

Storage capacities are not copied (:data:`UNCOPIED`). With copies of ``StorageUnit-p_nom``
the barrier lost primal feasibility in the 2040 horizon of the myopic 3072-bus test (primal
residual back up to ~0.5 after ~100 iterations, sub-optimal termination with a gap of
3e-3; the state-of-charge limits and the copy equalities of new batteries carried the
largest violations); without them it converged in as many iterations. Their columns are
short anyway (a few rows per snapshot of one unit), so leaving them out barely grows the
factor (1.17e8 to 1.24e8 nonzeros there). ``ShadowStorage-p_nom`` (ERM, the sum of its
group's ``StorageUnit-p_nom``) and ``Store-e_nom`` have the same structure and are left out
with them.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from linopy import LinearExpression
from opts.representative_periods import block_ids

logger = logging.getLogger(__name__)

NAME = "CapacityCopy"
SNAPSHOT = "snapshot"
# storage capacities keep their single column (see the module docstring)
UNCOPIED = ("StorageUnit-p_nom", "ShadowStorage-p_nom", "Store-e_nom", "objective_constant")


def add_capacity_copies(n, snapshots) -> None:
    """Give every representative period its own copy of the capacity variables (see module docstring)."""
    blocks = block_ids(n, snapshots)
    if blocks is None or len(np.unique(blocks)) < 2:
        logger.info("Capacity copies need at least two representative periods; skipped.")
        return
    m = n.model
    model_sns = pd.Index(n.optimize._window.subset(snapshots).model_index)
    n_labels = int(m._xCounter)

    capacity = np.zeros(n_labels, dtype=bool)
    for name, var in m.variables.items():
        if SNAPSHOT in var.dims or name in UNCOPIED:
            continue
        labels = var.labels.values.ravel()
        capacity[labels[labels >= 0]] = True

    # pass 1: the (period, variable) pairs of each snapshot-indexed constraint
    found = {}
    for name, con in m.constraints.items():
        if SNAPSHOT not in con.vars.dims:
            continue
        labels = con.vars.transpose(SNAPSHOT, ...).values
        valid = labels >= 0
        hit = np.zeros_like(valid)
        hit[valid] = capacity[labels[valid]]
        if not hit.any():
            continue
        pos = model_sns.get_indexer(con.indexes[SNAPSHOT])
        if (pos < 0).any():
            raise ValueError(f"Constraint {name} has snapshots outside the model.")
        block = np.broadcast_to(blocks[pos].reshape((-1,) + (1,) * (labels.ndim - 1)), labels.shape)
        found[name] = (hit, block[hit] * n_labels + labels[hit])
    if not found:
        return

    keys = np.unique(np.concatenate([k for _, k in found.values()]))
    label = keys % n_labels
    # a variable that only one period uses needs no copy
    periods_per_label = np.bincount(label, minlength=n_labels)
    copy = periods_per_label[label] > 1
    keys, label = keys[copy], label[copy]
    if not len(keys):
        return

    copies = m.add_variables(coords=[pd.RangeIndex(len(keys), name="copy")], name=NAME)
    copy_labels = copies.labels.values
    m.add_constraints(
        LinearExpression(
            xr.Dataset(
                {
                    "vars": (("copy", "_term"), np.stack([copy_labels, label], axis=1)),
                    "coeffs": (("copy", "_term"), np.tile([1.0, -1.0], (len(keys), 1))),
                },
                coords={"copy": copies.indexes["copy"]},
            ),
            m,
        ),
        "=",
        0.0,
        name=f"{NAME}-equality",
    )

    # pass 2: point each constraint at the copies of its periods
    for name, (hit, key) in found.items():
        con = m.constraints[name]
        dims = con.vars.dims
        labels = con.vars.transpose(SNAPSHOT, ...).values.copy()
        at = np.searchsorted(keys, key)
        at_valid = at < len(keys)
        is_copy = np.zeros(len(key), dtype=bool)
        is_copy[at_valid] = keys[at[at_valid]] == key[at_valid]
        replaced = labels[hit]
        replaced[is_copy] = copy_labels[at[is_copy]]
        labels[hit] = replaced
        new = xr.DataArray(labels, coords=con.vars.transpose(SNAPSHOT, ...).coords).transpose(*dims)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            con.update(variables=new)

    logger.info(
        f"Capacity copies: {len(keys):,} copies of {len(np.unique(label)):,} capacity variables "
        f"over {len(np.unique(blocks))} representative periods in {len(found)} constraints."
    )
