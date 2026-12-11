"""
Dispatch limits too small to matter, which would set the smallest right-hand sides.

A myopic horizon carries every capacity of at least ``CARRY_TOLERANCE`` (MW) to the next.
The limit ``p <= p_max_pu * p_nom`` of a wind or solar plant of that size falls below it in
the snapshots of low availability (down to ``clip_p_max_pu * CARRY_TOLERANCE``, 1e-4 MW).
:func:`drop_small_dispatch_limits` sets such limits to zero in the model; the network keeps
its availability.
"""

import logging

import pypsa
from constants import CARRY_TOLERANCE

logger = logging.getLogger(__name__)


def drop_small_dispatch_limits(n: pypsa.Network) -> int:
    """Set the upper dispatch limits of fixed generators below CARRY_TOLERANCE to zero; returns how many."""
    constraints = n.model.constraints
    if "Generator-fix-p-upper" not in constraints:
        return 0
    upper = constraints["Generator-fix-p-upper"]
    # a must-run output keeps its limit, which zero would contradict
    lower = constraints["Generator-fix-p-lower"].rhs
    small = (upper.labels >= 0) & (upper.rhs > 0) & (upper.rhs < CARRY_TOLERANCE) & (lower <= 0)
    count = int(small.sum())
    if count:
        upper.update(rhs=upper.rhs.where(~small, 0.0))
        logger.info(f"Dispatch limits below {CARRY_TOLERANCE:g} MW set to zero: {count} generator-snapshots.")
    return count
