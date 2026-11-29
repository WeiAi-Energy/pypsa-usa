"""
Ramp limits that PyPSA would enforce without meaning to.

PyPSA builds a ramp-limit row for every generator or link whose ``ramp_limit_up`` /
``ramp_limit_down`` is not NaN, in every snapshot. :func:`drop_ineffective_ramp_limits`
sets two kinds of limit to NaN (no limit):

- a generator limit of ``0``: WECC ADS reports no ramp rate for wind, solar and hydro,
  which arrives as 0 MW/min. PyPSA reads 0 as "output may not change", which freezes
  those plants (solar at zero, since its output is zero in some snapshot of every day);
- a limit that cannot bind. Between two snapshots the output of a non-committable asset
  moves within ``[min(p_min_pu, 0), max(p_max_pu)] * p_nom`` (0 for the output before the
  first snapshot, ``p_init`` of a unit that was not up before), so a limit of at least
  ``max(p_max_pu) - min(p_min_pu, 0)`` (extremes over all snapshots) is implied by the
  dispatch bounds. Committable assets keep their limits: there the limit also enters
  the shut-down term ``limit * status_{t-1}``.

Time-varying limits (``<component>_t.ramp_limit_*``) are treated alike, value by value.
"""

import logging

import pandas as pd
import pypsa

logger = logging.getLogger(__name__)

RAMP_ATTRS = ("ramp_limit_up", "ramp_limit_down")
ZERO_IS_MISSING = ("Generator",)


def _output_span(n: pypsa.Network, c: str) -> pd.Series:
    """Largest change of output between two snapshots per asset, per unit of its capacity."""
    p_min = n.get_switchable_as_dense(c, "p_min_pu").min().clip(upper=0.0)
    p_max = n.get_switchable_as_dense(c, "p_max_pu").max()
    return p_max - p_min


def drop_ineffective_ramp_limits(n: pypsa.Network) -> None:
    """Set the ramp limits of 0 (generators) and those that cannot bind to NaN (see module docstring)."""
    for c in ("Generator", "Link"):
        static = n.components[c].static
        cols = [col for col in RAMP_ATTRS if col in static]
        if static.empty or not cols:
            continue
        committable = static.get("committable", pd.Series(False, index=static.index)).fillna(False).astype(bool)
        # a given output before the first snapshot (p_init, MW) may lie outside the span
        p_init = pd.to_numeric(static.get("p_init", pd.Series(0.0, index=static.index)), errors="coerce")
        keep = committable | p_init.fillna(0.0).ne(0)
        span = _output_span(n, c).where(~keep)  # NaN: no limit is "at least" it
        dynamic = n.components[c].dynamic
        for col in cols:
            limit = pd.to_numeric(static[col], errors="coerce")
            zero = limit.eq(0) if c in ZERO_IS_MISSING else pd.Series(False, index=limit.index)
            loose = limit.ge(span.reindex(limit.index)) & ~zero
            static[col] = limit.mask(zero | loose)
            varying = dynamic.get(col)
            n_varying = 0
            if varying is not None and not varying.empty:
                values = varying.apply(pd.to_numeric, errors="coerce")
                drop = values.ge(span.reindex(values.columns), axis=1)
                if c in ZERO_IS_MISSING:
                    drop |= values.eq(0)
                n_varying = int(drop.to_numpy().sum())
                dynamic[col] = values.mask(drop)
            if zero.any():
                logger.info(
                    f"{c} {col}: a limit of 0 (no data) on {int(zero.sum())} assets is now none: "
                    f"{static.loc[zero[zero].index, 'carrier'].value_counts().to_dict()}",
                )
            if loose.any() or n_varying:
                logger.info(
                    f"{c} {col}: dropped {int(loose.sum())} static and {n_varying} time-varying limits "
                    "that the dispatch bounds already imply.",
                )
