"""
Reconductoring and dynamic line rating (DLR) investment on AC lines.

The base lines a model line aggregates are grouped by voltage class (``build_line_upgrades``).
Each physical line of class ``v`` of line ``b`` is in one of four states: original
conductor, original conductor with DLR, reconductored, reconductored with DLR. The model
keeps the shares of the states per class and investment period ``p``,

- ``rho`` reconductored (``0 <= rho <= phi``),
- ``d_o`` original conductor with DLR, ``rho + d_o <= 1``,
- ``d_r`` reconductored with DLR, ``d_r <= rho``,

where ``phi`` (``reconductorable``) is the share of the class in base lines no longer than
``lines.reconductoring.max_length``: longer lines are limited by voltage or stability, so
reconductoring does not raise their capacity, and they are only ever in the first two
states. With the class taken as homogeneous otherwise, this is the convex hull of every
assignment of states to its lines. The model variables are the shares times ``S0`` (MW of
the class at its existing rating), so that their coefficients are of order one.
Reconductoring the whole reconductorable share adds ``W = (alpha_v - 1) phi S0`` MW per
class without changing the impedance: pypsa-bill's uprate of the line is
``R_p = sum_v W rho_p / phi`` (``s_nom_uprate``), the rest of the added capacity is new build
``N_p = S_p - s0 - R_p``, and ``e_p <= N_p`` of it gets DLR. With the relative DLR gap
``Delta`` of each class (the same on new conductors) the flow limit of line ``b`` becomes

    |s_t| <= s_max_pu_t * S_p + sum_v (N1 * slr_vt - s_max_pu_t) * W_v * rho_vp / phi_v
             + N1 * ( sum_v Delta_vt * y_vp + Delta_bt * e_p )
    y_vp = S0_v * d_o_vp + (S0_v + W_v / phi_v) * d_r_vp

where ``s_max_pu`` (``N1 * slr`` of the line, the s_nom-weighted mean of its classes) rates
all of ``S_p`` at the line's static rating; the second term rates the reconductored
capacity of each class at that class's own static rating ``slr_v`` instead. With
several periods the shares only change as single lines can: ``rho``, ``d_r``, ``d_o + d_r``
and ``rho + d_o`` (the share still untouched, inverted) do not decrease, nor does ``e``.

Costs, per period and as PyPSA weights investment: ``reconductor_cost * rho / phi`` and
``dlr_cost * (d_o + d_r)`` per class, ``dlr_new_cost * e`` per line, less the
``capital_cost * R`` PyPSA charges for the uprate as part of ``s_nom``. Neither the
uprate nor DLR counts against ``lv``/``lc`` limits (pypsa-bill) or ``s_nom_max``, which
caps ``s0 + N``. New build is a parallel circuit at ``v_new``: its impedance factor, and
with ``lines.voltage_factor`` its ``capital_cost`` (``new_build_cost_factor``), are those
of that voltage rather than of the line's voltage mix.

In the final solve of the iterative expansion the lines are fixed: the uprate per period
is held at the last iterate (``s_nom_uprate_opt``), the classes it is spread over and the
DLR stay free. :func:`correct_iterated_objective` then charges the uprate at its
reconductoring cost instead of ``capital_cost``.
"""

import logging
from itertools import pairwise

import linopy
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from constants import CARRY_TOLERANCE
from opts.transmission import installed_capacity, no_expansion_periods
from pypsa.optimization.staged import period_capacity_column, period_capacity_variable

logger = logging.getLogger(__name__)

PREFIX = "LineUpgrade"  # not "Line-...": PyPSA maps Line-<attr> variables onto n.lines
BASE_COLUMN = "s_nom_upgrade_base"
# s_nom_max as configured: the cap on s0 + N, with the uprate allowed on top
NEW_BUILD_MAX_COLUMN = "s_nom_new_build_max"
# capital_cost before attach_line_upgrades priced new build at v_new: the cost of the line's voltage mix
MIX_COST_COLUMN = "capital_cost_voltage_mix"
COST_LIMIT_TYPES = ["transmission_expansion_cost_limit", "transmission_expansion_cost_limit_per_period"]
UPRATE = "s_nom_uprate"
# investment periods of the upgrade variables ("period" is a level of the snapshots)
DIM = "upgrade_period"
# relative rating gains (DLR over the static rating, a reconductored class over the
# line's s_max_pu) below this are set to zero: under 1 % of the rating, and in the flow
# limits they would give coefficients down to N1_derate * GAP_TOLERANCE
GAP_TOLERANCE = 1e-2
NEW_BUILD_TOLERANCE = CARRY_TOLERANCE


class LineUpgrades:
    """Upgrade data of the lines of a network, per (line, slot) with one slot per voltage class."""

    def __init__(
        self,
        classes: pd.DataFrame,
        per_line: pd.DataFrame,
        gap: pd.DataFrame,
        reconductor: bool,
        dlr: bool,
        slr: pd.DataFrame | None = None,
    ):
        classes = classes.reset_index()
        classes["line"] = classes["line"].astype(str)
        classes["slot"] = classes.groupby("line").cumcount()
        self.reconductor = reconductor
        self.dlr = dlr
        self.names = pd.Index(classes["line"].unique(), name="name")
        self.slots = pd.RangeIndex(int(classes["slot"].max()) + 1 if len(classes) else 0, name="slot")
        grid = pd.MultiIndex.from_product([self.names, self.slots])
        frame = classes.set_index(["line", "slot"]).reindex(grid)
        self.valid = self._grid(frame["omega"].notna())
        self.s0 = self._grid(frame["s_nom_class"].fillna(0.0))
        self.uprate = self._grid(frame["uprate"].fillna(0.0))
        self.reconductor_cost = self._grid(frame["reconductor_cost"].fillna(0.0))
        self.dlr_cost = self._grid(frame["dlr_cost"].fillna(0.0))
        self.omega = self._grid(frame["omega"].fillna(0.0))
        # MW per unit share of a class, the unit of the share variables
        self.scale = self.s0.where(self.s0 > 0, 1.0)
        # share of the class that can be reconductored (its lines up to max_length), and its MW
        phi = frame["reconductorable"] if "reconductorable" in frame else pd.Series(1.0, index=grid)
        self.reconductorable = self._grid(phi.fillna(0.0).clip(0.0, 1.0))
        self.rscale = (self.scale * self.reconductorable).where(self.reconductorable > 0, self.scale)
        self.per_line = per_line.copy()
        self.per_line.index = self.per_line.index.astype(str)
        # hourly data per snapshot and (line, slot)
        self._keys = classes["line"] + "|" + classes["v_nom"].map(lambda v: f"{v:g}")
        self._columns = pd.MultiIndex.from_arrays([classes["line"], classes["slot"]])
        self._grid_index = grid
        self.gap = self._hourly(gap)
        # relative static rating of each class, None without it
        self.slr = self._hourly(slr) if slr is not None else None
        # gap of new build: the line's s_nom-weighted mean over its classes. Class gaps of
        # opposite sign can cancel in it down to ~1e-6, so it takes the tolerance as well
        line_gap = (self.gap * self.omega).sum("slot")
        self.line_gap = line_gap.where(abs(line_gap) >= GAP_TOLERANCE, 0.0)

    def _hourly(self, frame: pd.DataFrame) -> xr.DataArray:
        frame = frame[self._keys.to_numpy()].set_axis(self._columns, axis=1)
        frame = frame.reindex(columns=self._grid_index, fill_value=0.0)
        values = frame.to_numpy(dtype=float).reshape(len(frame), len(self.names), len(self.slots))
        return xr.DataArray(
            values,
            coords={"snapshot": frame.index, "name": self.names, "slot": self.slots},
            dims=("snapshot", "name", "slot"),
        )

    def _grid(self, series: pd.Series) -> xr.DataArray:
        values = series.to_numpy().reshape(len(self.names), len(self.slots))
        return xr.DataArray(values, coords={"name": self.names, "slot": self.slots}, dims=("name", "slot"))


def hourly_to_snapshots(hourly: pd.DataFrame, n: pypsa.Network) -> pd.DataFrame:
    """
    Mean of each column of ``hourly`` over the hours each snapshot of ``n`` stands for.

    ``hourly`` runs over the weather year (365-day calendar); a snapshot covers
    ``snapshot_weightings.stores`` hours from its timestep, relabelled to the weather year
    (``nH`` averaging, segments and representative periods alike).
    """
    weather_year = hourly.index[0].year
    timesteps = n.snapshots.get_level_values("timestep") if isinstance(n.snapshots, pd.MultiIndex) else n.snapshots
    start = pd.DatetimeIndex([t.replace(year=weather_year) for t in pd.DatetimeIndex(timesteps)])
    first = hourly.index.get_indexer(start)
    if (first < 0).any():
        raise ValueError(
            f"Line upgrade ratings do not cover snapshot {start[first < 0][0]} of weather year {weather_year}."
        )
    hours = np.maximum(np.rint(n.snapshot_weightings.stores.to_numpy()).astype(int), 1)
    last = np.minimum(first + hours, len(hourly))
    cumulative = np.vstack([np.zeros((1, hourly.shape[1])), np.cumsum(hourly.to_numpy(dtype=float), axis=0)])
    mean = (cumulative[last] - cumulative[first]) / (last - first)[:, None]
    # the difference of running sums leaves round-off (~1e-10) where the mean is zero
    mean = np.round(mean, 6)
    return pd.DataFrame(mean, index=n.snapshots, columns=hourly.columns)


def attach_line_upgrades(
    n: pypsa.Network,
    classes: pd.DataFrame,
    per_line: pd.DataFrame,
    hourly: pd.DataFrame,
    reconductor: bool,
    dlr: bool,
) -> None:
    """
    Attach the upgrade data to ``n`` and set the pypsa-bill uprate and impedance factor of its lines.

    New build is a circuit of ``v_new`` in its impedance (``kappa``) and, with
    ``lines.voltage_factor``, its cost, whether or not reconductoring or DLR is on: the
    switches change the upgrades only, not what new lines are.
    """
    lines = n.lines
    n.lines[BASE_COLUMN] = lines.s_nom.astype(float)
    per_line = per_line.copy()
    per_line.index = per_line.index.astype(str)
    n.lines["impedance_factor"] = per_line["kappa"].reindex(lines.index.astype(str)).fillna(1.0).to_numpy()
    if "new_build_cost_factor" in per_line and MIX_COST_COLUMN not in lines:
        factor = per_line["new_build_cost_factor"].reindex(lines.index.astype(str)).fillna(1.0)
        _reprice_new_build(n, pd.Series(factor.to_numpy(), index=lines.index))
    classes = classes[classes.index.get_level_values("line").astype(str).isin(lines.index.astype(str))]
    if classes.empty or not (reconductor or dlr):
        return
    gap = hourly_to_snapshots(hourly.filter(like="gap|"), n)
    gap.columns = gap.columns.str.removeprefix("gap|")
    gap = gap.where(gap.abs() >= GAP_TOLERANCE, 0.0)
    slr = None
    if reconductor and hourly.columns.str.startswith("slr|").any():
        slr = hourly_to_snapshots(hourly.filter(like="slr|"), n)
        slr.columns = slr.columns.str.removeprefix("slr|")
    data = LineUpgrades(classes, per_line, gap, reconductor, dlr, slr=slr)

    if reconductor:
        uprate = data.uprate.sum("slot").to_pandas().reindex(lines.index).fillna(0.0)
        n.lines["s_nom_uprate_max"] = uprate.where(lines.s_nom_extendable, 0.0)
        # s_nom_max caps the existing capacity plus new build, s0 + N = S - R
        # (add_line_upgrade_constraints); the uprate may come on top of it
        if NEW_BUILD_MAX_COLUMN not in lines:
            n.lines[NEW_BUILD_MAX_COLUMN] = lines.s_nom_max.astype(float)
            n.lines["s_nom_max"] = lines.s_nom_max + n.lines.s_nom_uprate_max
    n.line_upgrades = data
    logger.info(
        f"Line upgrades on {len(data.names)} lines ({int(data.valid.sum())} voltage classes): reconductoring "
        f"{'on' if reconductor else 'off'} ({float(data.uprate.where(data.valid).sum()):,.0f} MW), DLR "
        f"{'on' if dlr else 'off'}.",
    )


def _reprice_new_build(n: pypsa.Network, factor: pd.Series) -> None:
    """
    Multiply the lines' ``capital_cost`` by ``factor``, keeping the cost limits' meaning.

    ``prepare_network`` sets an ``lc`` limit to a multiple of today's network at
    ``capital_cost`` (lines' ``s_nom`` and AC/DC links' ``p_nom``); its constant is rescaled to
    today's network at the new costs, so that e.g. ``c1.0`` still allows no expansion.
    """
    lines = n.lines
    links = n.links[n.links.carrier.isin(["AC", "DC"])] if not n.links.empty else n.links
    link_ref = float(links.p_nom @ links.capital_cost) if not links.empty else 0.0
    old = lines.capital_cost.astype(float)
    new = old * factor
    n.lines[MIX_COST_COLUMN] = old
    n.lines["capital_cost"] = new
    before, after = float(lines.s_nom @ old) + link_ref, float(lines.s_nom @ new) + link_ref
    glcs = n.global_constraints
    cost_limits = glcs.index[glcs.type.isin(COST_LIMIT_TYPES) & np.isfinite(glcs.constant.astype(float))]
    if before > 0 and len(cost_limits):
        n.global_constraints.loc[cost_limits, "constant"] *= after / before
    logger.info(
        f"New build priced at its new-build voltage: capital_cost x{factor.min():.2f}..{factor.max():.2f} "
        f"(today's lines {after / before if before > 0 else 1.0:.3f}x as costly; {len(cost_limits)} cost limits rescaled).",
    )


def _periods(n: pypsa.Network, snapshots: pd.Index) -> list:
    if isinstance(snapshots, pd.MultiIndex):
        return list(pd.Index(snapshots.get_level_values(0)).unique())
    return [None]


def _period_weights(n: pypsa.Network, periods: list, names: pd.Index) -> dict:
    """Weight of each period's investment cost per line: objective weighting times activity."""
    c = n.components["Line"]
    weights = {}
    for p in periods:
        if p is None or n.investment_periods.empty:
            weights[p] = pd.Series(1.0, index=names)
            continue
        active = c.get_active_assets(investment_period=p).reindex(names, fill_value=False).astype(float)
        weights[p] = active * float(n.investment_period_weightings.objective[p])
    return weights


def _da(series: pd.Series) -> xr.DataArray:
    return xr.DataArray(series.to_numpy(), coords={"name": series.index.rename("name")}, dims="name")


def _capacity(n: pypsa.Network, names: pd.Index, period, periods: list, attr: str):
    """Per line: the model variable of ``attr`` (s_nom / s_nom_uprate) in ``period``, or its fixed value.

    Returns ``(variable_parts, constants)``: a list of ``(variable, names)`` and a Series of
    the values of the lines without a variable (the final solve of the iterative expansion).
    """
    m = n.model
    lines = n.lines
    left = pd.Index(names)
    parts = []
    last = periods[-1] if periods else None
    staged = period_capacity_variable("Line", attr, period) if period is not None and period != last else None
    if staged is not None and staged in m.variables:
        in_period = left.intersection(m[staged].indexes["name"])
        if not in_period.empty:
            parts.append((m[staged], in_period))
            left = left.difference(in_period)
    nominal = f"Line-{attr}"
    if nominal in m.variables:
        with_var = left.intersection(m[nominal].indexes["name"])
        if not with_var.empty:
            parts.append((m[nominal], with_var))
            left = left.difference(with_var)
    if attr == "s_nom":
        column = period_capacity_column("s_nom", period) if staged is not None else None
        values = lines["s_nom"].reindex(left).astype(float)
        if column is not None and column in lines:
            values = lines[column].reindex(left).astype(float).fillna(values)
    else:
        column = period_capacity_column(UPRATE, period) if staged is not None else f"{UPRATE}_opt"
        values = pd.Series(0.0, index=left)
        if column in lines:
            values = lines[column].reindex(left).astype(float).fillna(0.0)
        elif f"{UPRATE}_opt" in lines:
            values = lines[f"{UPRATE}_opt"].reindex(left).astype(float).fillna(0.0)
    return parts, values


def add_line_upgrade_constraints(n: pypsa.Network, snapshots: pd.Index) -> None:
    """Variables, constraints, flow-limit terms and costs of reconductoring and DLR."""
    data = getattr(n, "line_upgrades", None)
    if data is None:
        return
    m = n.model
    lines = n.lines
    periods = _periods(n, snapshots)
    period_index = pd.Index([0 if p is None else p for p in periods], name=DIM)
    names = data.names.intersection(lines.index[lines.active.astype(bool)] if "active" in lines else lines.index)
    if names.empty:
        return
    valid = data.valid.sel(name=names)
    upratable = pd.Series(False, index=names)
    if data.reconductor and f"Line-{UPRATE}" in m.variables:
        upratable[names.intersection(m[f"Line-{UPRATE}"].indexes["name"])] = True
    # in the final solve the lines are fixed and their uprate is held
    held = pd.Series(False, index=names)
    if data.reconductor and f"{UPRATE}_opt" in lines:
        fixed = ~lines["s_nom_extendable"].reindex(names).astype(bool)
        held = fixed & (lines[f"{UPRATE}_opt"].reindex(names).fillna(0.0) > 1e-9)
    reconductorable = upratable | held

    grid = valid.expand_dims({DIM: period_index})
    has_uprate = data.uprate.sel(name=names) > 0
    rho_mask = grid & has_uprate & xr.DataArray(reconductorable.to_numpy(), coords={"name": names}, dims="name")
    # shares in MW of the class: rho * S0 etc.; at most the reconductorable share is reconductored
    scale = data.scale.sel(name=names)
    rscale = data.rscale.sel(name=names)
    upper = scale.broadcast_like(grid)
    rho = m.add_variables(
        lower=0,
        upper=rscale.broadcast_like(grid),
        coords=grid.coords,
        name=f"{PREFIX}-rho",
        mask=rho_mask,
    )
    variables = {"rho": rho}
    if data.dlr:
        variables["d_o"] = m.add_variables(lower=0, upper=upper, coords=grid.coords, name=f"{PREFIX}-d_o", mask=grid)
        variables["d_r"] = m.add_variables(
            lower=0, upper=upper, coords=grid.coords, name=f"{PREFIX}-d_r", mask=rho_mask
        )
        variables["y"] = m.add_variables(lower=0, coords=grid.coords, name=f"{PREFIX}-y", mask=grid)
        s0, w = data.s0.sel(name=names), data.uprate.sel(name=names)
        m.add_constraints(
            variables["y"] - s0 / scale * variables["d_o"] - (s0 / scale + w / rscale) * variables["d_r"],
            "=",
            0,
            name=f"{PREFIX}-y-definition",
        )
        m.add_constraints(rho + variables["d_o"], "<=", upper, name=f"{PREFIX}-states")
        m.add_constraints(variables["d_r"] - rho, "<=", 0, name=f"{PREFIX}-dlr_on_reconductored")
    ext = names.intersection(lines.index[lines.s_nom_extendable.astype(bool)])
    new_build = names.intersection(ext.union(lines.index[lines[BASE_COLUMN] < lines.s_nom - 1e-6]))
    # DLR on new build only where a period can have new build: elsewhere e_p <= N_p = 0 holds
    # it at zero through two rows, which presolve cannot see with aggregation off
    e_exists = None
    if data.dlr and not new_build.empty:
        e_exists = _new_build_room(n, new_build, periods, period_index) > NEW_BUILD_TOLERANCE
        new_build = new_build[e_exists.any(DIM).to_numpy()]
        e_exists = e_exists.sel(name=new_build)
    if data.dlr and not new_build.empty:
        line_coords = xr.Coordinates({DIM: period_index, "name": new_build})
        variables["e"] = m.add_variables(lower=0, coords=line_coords, name=f"{PREFIX}-e", mask=e_exists)

    base = lines[BASE_COLUMN].astype(float)
    w = data.uprate.sel(name=names)
    for p, label in zip(periods, period_index):
        # uprate R_p = sum_v W rho_p
        uprate_parts, uprate_held = _capacity(n, names[reconductorable.to_numpy()], p, periods, UPRATE)
        r_expr = (w / rscale * rho.sel({DIM: label})).sum("slot")
        for i, (var, sub) in enumerate(uprate_parts):
            m.add_constraints(r_expr.sel(name=sub) - var.sel(name=sub), "=", 0, name=f"{PREFIX}-uprate-{label}-{i}")
        if not uprate_held.empty:
            m.add_constraints(
                r_expr.sel(name=uprate_held.index), "=", _da(uprate_held), name=f"{PREFIX}-uprate-held-{label}"
            )
        # e_p <= N_p = S_p - s0 - R_p, where e_p exists
        if "e" in variables:
            e = variables["e"].sel({DIM: label})
            exists = e_exists.sel({DIM: label})
            cap_parts, cap_fixed = _capacity(n, new_build, p, periods, "s_nom")
            for i, (var, sub) in enumerate(cap_parts):
                lhs = e.sel(name=sub) - var.sel(name=sub)
                rec = sub.intersection(names[reconductorable.to_numpy()])
                if not rec.empty:
                    lhs = lhs + r_expr.sel(name=rec).reindex(
                        name=sub, fill_value={"vars": -1, "coeffs": 0.0, "const": 0.0}
                    )
                m.add_constraints(
                    lhs,
                    "<=",
                    _da(-base[sub]),
                    name=f"{PREFIX}-e-new_build-{label}-{i}",
                    mask=exists.sel(name=sub),
                )
            if not cap_fixed.empty:
                sub = cap_fixed.index
                rhs = cap_fixed - base[sub]
                lhs = e.sel(name=sub)
                rec = sub.intersection(names[reconductorable.to_numpy()])
                if not rec.empty:
                    lhs = lhs + r_expr.sel(name=rec).reindex(
                        name=sub, fill_value={"vars": -1, "coeffs": 0.0, "const": 0.0}
                    )
                m.add_constraints(
                    lhs,
                    "<=",
                    _da(rhs.clip(lower=0.0)),
                    name=f"{PREFIX}-e-new_build-fixed-{label}",
                    mask=exists.sel(name=sub),
                )

    _add_new_build_max(n)
    _add_previous_new_build(n)
    _add_monotonicity(n, variables, period_index, e_exists)
    _add_flow_terms(n, data, variables, names, periods, period_index, snapshots)
    _add_costs(n, data, variables, names, periods, period_index, reconductorable)


def _new_build_room(n: pypsa.Network, names: pd.Index, periods: list, period_index: pd.Index) -> xr.DataArray:
    """
    The most new build ``N_p = S_p - s0 - R_p`` each line of ``names`` can have per period, inf without a limit.

    A fixed line (the final solve of the iterative expansion) has its capacity less the
    uprate it holds; an extendable line in a period without new circuits the installed
    capacity above ``s0`` (``S_p - R_p <= installed``, opts.transmission). Both are zero
    in the first horizon of a myopic optimisation, whose lines build no new circuits.
    """
    lines = n.lines
    c = n.components["Line"]
    base = lines[BASE_COLUMN].reindex(names).astype(float)
    without = no_expansion_periods(n)
    last = periods[-1]
    room = pd.DataFrame(np.inf, index=period_index, columns=names)
    for p, label in zip(periods, period_index):
        cap_parts, cap_fixed = _capacity(n, names, p, periods, "s_nom")
        if not cap_fixed.empty:
            _, held = _capacity(n, cap_fixed.index, p, periods, UPRATE)
            held = held.reindex(cap_fixed.index).fillna(0.0)
            room.loc[label, cap_fixed.index] = (cap_fixed - base[cap_fixed.index] - held).to_numpy()
        if p is not None and int(p) in without:
            extendable = pd.Index([name for _, sub in cap_parts for name in sub])
            if not extendable.empty:
                installed = installed_capacity(c, extendable, "s_nom", p, last).astype(float)
                room.loc[label, extendable] = (installed - base[extendable]).to_numpy()
    return xr.DataArray(room.to_numpy(), coords={DIM: period_index, "name": names}, dims=(DIM, "name"))


def _add_new_build_max(n: pypsa.Network) -> None:
    """``S - R <= s_nom_max`` as configured: the corridor cap binds new build, not the uprate.

    Bounds the last (or only) period; pypsa-bill keeps the new build ``S_p - R_p`` from
    decreasing over the periods, so the earlier ones stay within it as well.
    """
    m = n.model
    lines = n.lines
    uprate = f"Line-{UPRATE}"
    if NEW_BUILD_MAX_COLUMN not in lines or uprate not in m.variables:
        return
    names = pd.Index(m[uprate].indexes["name"])
    cap = lines[NEW_BUILD_MAX_COLUMN].reindex(names).astype(float)
    names = names[np.isfinite(cap.to_numpy())]
    if names.empty:
        return
    m.add_constraints(
        m["Line-s_nom"].sel(name=names) - m[uprate].sel(name=names),
        "<=",
        _da(cap[names]),
        name=f"{PREFIX}-new_build-max",
    )


def _add_previous_new_build(n: pypsa.Network) -> None:
    """``S - R >= s0 + N_prev``: a myopic horizon keeps the new build of the last one.

    The capacity ``S`` keeps its floor (``s_nom_min``) and the shares theirs
    (:func:`_add_monotonicity`), but without this a later horizon could raise the uprate
    ``R`` under an unchanged ``S``, turning new circuits already built (and paid for) into
    reconductoring, which ``R`` is credited for at ``capital_cost``. In one solve over
    several periods pypsa-bill keeps ``S - R`` from decreasing; this bounds the last
    (or only) period.
    """
    m = n.model
    state = getattr(n, "line_upgrade_state", None) or {}
    previous = state.get("new_build")
    uprate = f"Line-{UPRATE}"
    if previous is None or uprate not in m.variables:
        return
    names = pd.Index(m[uprate].indexes["name"])
    previous = previous.reindex(names).fillna(0.0)
    names = names[(previous > NEW_BUILD_TOLERANCE).to_numpy()]
    if names.empty:
        return
    floor = n.lines[BASE_COLUMN].reindex(names).astype(float) + previous[names] - NEW_BUILD_TOLERANCE
    m.add_constraints(
        m["Line-s_nom"].sel(name=names) - m[uprate].sel(name=names),
        ">=",
        _da(floor),
        name=f"{PREFIX}-new_build-previous_horizon",
    )


def _add_monotonicity(
    n: pypsa.Network, variables: dict, period_index: pd.Index, e_exists: xr.DataArray | None = None
) -> None:
    """Shares change only as single lines can; myopic horizons start from the last one's.

    ``e_exists`` marks where DLR on new build has a variable (see ``_new_build_room``); its
    rows are left out where neither period has one.
    """
    m = n.model
    rho = variables["rho"]
    combos = {"rho": rho}
    if "d_o" in variables:
        combos.update(
            {"d_r": variables["d_r"], "dlr": variables["d_o"] + variables["d_r"], "touched": rho + variables["d_o"]}
        )
    if "e" in variables:
        combos["e"] = variables["e"]
    for key, expr in combos.items():
        for earlier, later in pairwise(period_index):
            mask = None
            if key == "e" and e_exists is not None:
                mask = e_exists.sel({DIM: earlier}) | e_exists.sel({DIM: later})
            m.add_constraints(
                expr.sel({DIM: earlier}) - expr.sel({DIM: later}),
                "<=",
                0,
                name=f"{PREFIX}-{key}-monotonic-{later}",
                mask=mask,
            )
    state = getattr(n, "line_upgrade_state", None)
    if not state:
        return
    first = period_index[0]
    for key, expr in combos.items():
        previous = state.get(key)
        if previous is None:
            continue
        current = expr.sel({DIM: first})
        coords = {d: current.indexes[d] for d in current.dims if d != "_term"}
        bound = previous.reindex(**{d: coords[d] for d in previous.dims if d in coords}, fill_value=0.0)
        # carried shares keep CARRY_TOLERANCE of room (see CARRY_TOLERANCE), and a floor
        # left below CARRY_TOLERANCE is dropped: a share just above it would otherwise put
        # right-hand sides down to ~1e-6 into the model for a floor of no consequence
        floor = bound - CARRY_TOLERANCE
        if key == "e":
            floor = _cap_at_fixed_new_build(n, floor)
        carried = floor >= CARRY_TOLERANCE
        if key == "e" and e_exists is not None:
            # a floor carried onto e where it has no variable would read 0 >= floor
            exists = e_exists.sel({DIM: first})
            missing = carried & ~exists.reindex_like(carried, fill_value=False)
            if bool(missing.any()):
                logger.warning(
                    f"DLR on new build carried on {int(missing.sum())} lines without new-build room; floor dropped."
                )
            carried = carried & exists.reindex_like(carried, fill_value=False)
        if not bool(carried.any()):
            continue
        m.add_constraints(
            current,
            ">=",
            floor,
            name=f"{PREFIX}-{key}-previous_horizon",
            mask=carried,
        )


def _cap_at_fixed_new_build(n: pypsa.Network, floor: xr.DataArray) -> xr.DataArray:
    """
    The carried floor of DLR on new build ``e``, at most the new build of a fixed line.

    The final solve of the iterative expansion fixes ``S`` snapped down to ``s_nom_min``
    (by less than capacity_tolerance) and holds the uprate ``R`` at the last iterate, so its
    new build ``S - s0 - R`` can end up below the floor ``e`` had in the iterations, where
    ``e <= S - s0 - R`` held with ``S - R`` at its own floor (``_add_previous_new_build``).
    Extendable lines (the iterations) keep their floors.
    """
    lines = n.lines
    names = pd.Index(floor.indexes["name"])
    fixed = names[~lines["s_nom_extendable"].reindex(names).fillna(True).astype(bool).to_numpy()]
    if fixed.empty:
        return floor
    held = pd.Series(0.0, index=fixed)
    if f"{UPRATE}_opt" in lines:
        held = lines[f"{UPRATE}_opt"].reindex(fixed).astype(float).fillna(0.0)
    room = (lines["s_nom"].reindex(fixed) - lines[BASE_COLUMN].reindex(fixed) - held).clip(lower=0.0)
    floor = floor.copy()
    floor.loc[{"name": fixed}] = np.minimum(floor.sel(name=fixed), _da(room))
    return floor


def _gain(n, data, variables, names, periods, period_index, snapshots):
    """
    The rating terms of the upgrades over (snapshot, name), or None without any.

    ``N1 * (sum_v Delta y + Delta_b e)`` of DLR, and ``sum_v (N1 slr_v - s_max_pu) W rho``,
    which rates the reconductored capacity of each class at its own static rating rather
    than at the line's ``s_max_pu`` the flow limit applies to all of ``s_nom``.
    """
    shift_rho = data.slr is not None and "rho" in variables
    if "y" not in variables and not shift_rho:
        return None
    derate = float(n.config["lines"]["N1_derate"])
    if shift_rho:
        s_max_pu = n.components["Line"].da.s_max_pu.sel(name=names)
        w = data.uprate.sel(name=names) / data.rscale.sel(name=names)
    exprs = []
    for p, label in zip(periods, period_index):
        sns = snapshots if p is None else snapshots[snapshots.get_level_values(0) == p]
        parts = []
        if "y" in variables:
            gap = data.gap.sel(name=names, snapshot=sns)
            parts.append((derate * gap * variables["y"].sel({DIM: label})).sum("slot"))
        if shift_rho:
            shift = derate * data.slr.sel(name=names, snapshot=sns) - s_max_pu.sel(snapshot=sns)
            shift = shift.where(data.valid.sel(name=names) & (abs(shift) >= GAP_TOLERANCE), 0.0)
            parts.append((shift * w * variables["rho"].sel({DIM: label})).sum("slot"))
        expr = parts[0] if len(parts) == 1 else parts[0] + parts[1]
        if "e" in variables:
            e_names = pd.Index(variables["e"].indexes["name"])
            e_term = derate * data.line_gap.sel(name=e_names, snapshot=sns) * variables["e"].sel({DIM: label})
            expr = linopy.merge([expr, e_term.reindex(name=names, fill_value=_EMPTY)])
        exprs.append(expr)
    return exprs[0] if len(exprs) == 1 else linopy.merge(exprs, dim="snapshot")


_EMPTY = {"vars": -1, "coeffs": 0.0, "const": 0.0}


def _add_flow_terms(n, data, variables, names, periods, period_index, snapshots) -> None:
    """Add the rating terms of the upgrades to every flow-limit constraint of the lines."""
    gain = _gain(n, data, variables, names, periods, period_index, snapshots)
    if gain is None:
        return
    m = n.model
    targets = [
        name
        for name in list(m.constraints)
        if name in ("Line-fix-s-upper", "Line-fix-s-lower", "Line-ext-s-upper", "Line-ext-s-lower")
        or name.startswith(("Line-period-s-upper-", "Line-period-s-lower-"))
    ]
    for name in targets:
        con = m.constraints[name]
        con_names = pd.Index(con.indexes["name"])
        sub = con_names.intersection(names)
        if sub.empty:
            continue
        con_sns = con.indexes["snapshot"]
        term = gain.sel(name=sub, snapshot=con_sns).reindex(name=con_names, fill_value=_EMPTY)
        lhs, rhs = con.lhs, con.rhs
        mask = con.labels != -1
        # upper: flow - limit <= ..., widened by the gain; lower: flow + limit >= ...
        upper = "upper" in name
        lhs = lhs - term if upper else lhs + term
        m.remove_constraints(name)
        m.add_constraints(lhs, "<=" if upper else ">=", rhs, name=name, mask=mask)
    logger.info(f"Added the upgrade rating terms of {len(names)} lines to {len(targets)} flow-limit constraints.")


def _add_costs(n, data, variables, names, periods, period_index, reconductorable) -> None:
    m = n.model
    weights = _period_weights(n, periods, names)
    c = n.components["Line"]
    capital = pd.Series(c.periodized_cost.sel(name=names).to_numpy(), index=names)
    scale = data.scale.sel(name=names)
    rscale = data.rscale.sel(name=names)
    terms = []
    for p, label in zip(periods, period_index):
        weight = xr.DataArray(weights[p].to_numpy(), coords={"name": names}, dims="name")
        reconductor_cost = data.reconductor_cost.sel(name=names) / rscale
        terms.append((weight * reconductor_cost * variables["rho"].sel({DIM: label})).sum())
        if "d_o" in variables:
            dlr_cost = data.dlr_cost.sel(name=names) / scale
            terms.append((weight * dlr_cost * (variables["d_o"] + variables["d_r"]).sel({DIM: label})).sum())
        if "e" in variables:
            e_names = pd.Index(variables["e"].indexes["name"])
            cost = data.per_line["dlr_new_cost"].reindex(e_names).fillna(0.0) * weights[p].reindex(e_names)
            terms.append((_da(cost) * variables["e"].sel({DIM: label})).sum())
        # PyPSA charges the uprate at capital_cost as part of s_nom; it costs its reconductoring
        parts, _ = _capacity(n, names[reconductorable.to_numpy()], p, periods, UPRATE)
        for var, sub in parts:
            terms.append((_da(-capital[sub] * weights[p][sub]) * var.sel(name=sub)).sum())
    m.add_objective(m.objective.expression + linopy.merge(terms), overwrite=True)


def reconductoring_cost_per_mw(n: pypsa.Network) -> pd.Series:
    """
    Reconductoring cost of a MW of uprate per line.

    The cost of reconductoring the reconductorable share of every class of the line over
    the uprate that adds (``sum_v reconductor_cost_v / sum_v W_v``), in the objective's
    units of the periodized capital cost, which it replaces for the uprate. Lines that
    cannot be uprated are left out; empty without reconductoring. pypsa-bill's proximal
    term weights the step of a line's rating with it (``rating_cost``): the rating of a
    line rises by its uprate at this cost, not at the capital cost of new circuits.
    """
    data = getattr(n, "line_upgrades", None)
    if data is None or not data.reconductor:
        return pd.Series(dtype=float)
    usable = (data.uprate > 0) & (data.reconductorable > 0)
    uprate = data.uprate.where(usable, 0.0).sum("slot").to_pandas()
    cost = data.reconductor_cost.where(usable, 0.0).sum("slot").to_pandas()
    per_mw = (cost / uprate).where(uprate > 0).dropna()
    return per_mw[per_mw.index.isin(n.lines.index)]


def correct_iterated_objective(n: pypsa.Network, snapshots=None) -> float:
    """
    Charge the held uprate at its reconductoring cost in the objective of the iterative expansion.

    pypsa-bill's final solve fixes the lines and adds their investment above ``s_nom_min``
    at ``capital_cost`` to the objective, uprate included; the reconductoring cost of the
    classes is in the final model already. This removes ``capital_cost * R_p`` per period,
    weighted as in the objective. In a later myopic horizon ``s_nom_min`` holds what earlier
    horizons built, their uprate included, so only the uprate added since is removed.
    Returns the correction.
    """
    data = getattr(n, "line_upgrades", None)
    if data is None or not data.reconductor:
        return 0.0
    lines = n.lines
    names = data.names.intersection(lines.index)
    sns = n.snapshots if snapshots is None else snapshots
    periods = _periods(n, sns)
    weights = _period_weights(n, periods, names)
    capital = pd.Series(n.components["Line"].periodized_cost.sel(name=names).to_numpy(), index=names)
    # the uprate in s_nom_min, built by an earlier myopic horizon (none in a single solve)
    state = getattr(n, "line_upgrade_state", None) or {}
    built = state.get("uprate", pd.Series(0.0, index=names)).reindex(names).fillna(0.0)
    correction = 0.0
    for p in periods:
        column = period_capacity_column(UPRATE, p) if p is not None and p != periods[-1] else f"{UPRATE}_opt"
        if column not in lines:
            column = f"{UPRATE}_opt"
        if column not in lines:
            continue
        uprate = (lines[column].reindex(names).astype(float).fillna(0.0) - built).clip(lower=0.0)
        correction -= float((capital * weights[p] * uprate).sum())
    n._objective += correction
    n._objective_constant -= correction
    logger.info(
        f"Charged the reconductored capacity at its reconductoring cost: objective corrected by {correction:,.2f}."
    )
    return correction


def store_line_upgrades(n: pypsa.Network) -> None:
    """Write the solved upgrades per line (and period) to ``n.lines`` and keep the state for the next horizon."""
    data = getattr(n, "line_upgrades", None)
    m = getattr(n, "model", None)
    if data is None or m is None or f"{PREFIX}-rho" not in m.variables:
        return
    solution = {
        key: m[f"{PREFIX}-{key}"].solution
        for key in ("rho", "d_o", "d_r", "y", "e")
        if f"{PREFIX}-{key}" in m.variables
    }
    lines = n.lines
    labels = list(solution["rho"].indexes[DIM])
    for i, label in enumerate(labels):
        suffix = "" if i == len(labels) - 1 else f"_{label}"
        rho = solution["rho"].sel({DIM: label}).fillna(0.0)
        names = pd.Index(rho.indexes["name"])
        scale, rscale = data.scale.sel(name=names), data.rscale.sel(name=names)
        reconductored = (data.uprate.sel(name=names) / rscale * rho).sum("slot").to_pandas()
        lines.loc[names, f"reconductored{suffix}_opt"] = reconductored
        # annualized investment of the period, as in the objective before its period weighting
        cost = (data.reconductor_cost.sel(name=names) / rscale * rho).sum("slot").to_pandas()
        lines.loc[names, f"reconductor_cost{suffix}_opt"] = cost
        if "y" in solution:
            dlr_mw = solution["y"].sel({DIM: label}).fillna(0.0).sum("slot").to_pandas()
            # d_r is NaN where a class cannot be reconductored
            shares = (solution["d_o"].fillna(0.0) + solution["d_r"].fillna(0.0)).sel({DIM: label})
            dlr_cost = (data.dlr_cost.sel(name=names) / scale * shares.sel(name=names)).sum("slot").to_pandas()
            if "e" in solution:
                e = solution["e"].sel({DIM: label}).fillna(0.0).to_pandas()
                dlr_mw = dlr_mw.add(e, fill_value=0.0)
                new_cost = data.per_line["dlr_new_cost"].reindex(e.index).fillna(0.0) * e
                dlr_cost = dlr_cost.add(new_cost, fill_value=0.0)
            lines.loc[dlr_mw.index, f"dlr_capacity{suffix}_opt"] = dlr_mw
            lines.loc[dlr_cost.index, f"dlr_cost{suffix}_opt"] = dlr_cost
    last = labels[-1]
    state = {"rho": solution["rho"].sel({DIM: last}).fillna(0.0)}
    if "d_o" in solution:
        d_o, d_r = solution["d_o"].sel({DIM: last}).fillna(0.0), solution["d_r"].sel({DIM: last}).fillna(0.0)
        state.update({"d_r": d_r, "dlr": d_o + d_r, "touched": state["rho"] + d_o})
    if "e" in solution:
        state["e"] = solution["e"].sel({DIM: last}).fillna(0.0)
    # per line, the uprate R and the new build N = S - s0 - R built so far (pandas, not shares)
    names = data.names.intersection(lines.index)
    uprate = (
        lines[f"{UPRATE}_opt"].reindex(names).astype(float).fillna(0.0)
        if f"{UPRATE}_opt" in lines
        else pd.Series(0.0, index=names)
    )
    if "s_nom_opt" in lines and BASE_COLUMN in lines:
        state["uprate"] = uprate
        new_build = lines["s_nom_opt"].reindex(names).astype(float) - lines[BASE_COLUMN].reindex(names) - uprate
        state["new_build"] = new_build.fillna(0.0).clip(lower=0.0)
    n.line_upgrade_state = state
