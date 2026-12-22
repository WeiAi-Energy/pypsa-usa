"""
Reconductoring and DLR data of every model line, per voltage class of its base lines.

A model line aggregates the base (HIFLD) lines whose ends land on its two buses; they are
grouped by voltage class ``v``. For each class (line, v) this writes

- ``omega``: the class's share of the line's base capacity, so ``s_nom_class = omega * s_nom``
  of the model line;
- ``reconductorable``: the share of ``s_nom_class`` in base lines no longer than
  ``lines.reconductoring.max_length`` (km); longer lines are limited by voltage or
  stability rather than heat, and reconductoring does not raise their capacity;
- ``uprate``: the capacity reconductoring the whole class adds, ``(alpha_v - 1)`` times its
  reconductorable capacity (``lines.reconductoring.capacity_multiplier``);
- ``reconductor_cost``: the annual cost of reconductoring the whole class, line by line
  ``cost_ratio_v`` (``lines.reconductoring.cost_ratio``) times the cost of building that base
  line new at its own voltage, route and (model) capacity, over its reconductorable lines;
- ``dlr_cost``: the annual cost of DLR on every circuit of the class, ``lines.dlr`` capex per
  mile times the class's circuit miles, annualised as SSSCs are;

and per model line the new-build voltage ``v_new`` (500 kV, or with ``lines.voltage_factor``
the highest class of the line), the impedance factor ``kappa`` (susceptance per MW of a new
circuit of the ``lines.types`` type at ``v_new`` relative to the line's) and ``dlr_new_cost``,
the annual DLR cost per MW of new-build capacity (one new circuit of ``v_new``). With
``lines.voltage_factor`` and ``lines.regional_costs`` also ``new_build_cost_factor``, which
turns the line's ``capital_cost`` (the capacity-weighted cost of its base lines, each at
its own voltage) into the cost of new circuits at ``v_new`` along the same routes.

The hourly table holds per class the relative static rating ``slr`` and the DLR gap
``gap = min(dlr, 1.3) - slr``, both the class's s_nom-weighted mean of its base lines (the
1.3 cap applied per base line), on the weather year's 365-day calendar. Without DLR
investment (``lines.dlr.enable: false``) the dynamic ratings are not read and the gap is zero.
"""

# no `from __future__ import annotations`: snakemake inserts its preamble before
# the script's first line, where a __future__ import is a SyntaxError
import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pypsa
import scipy.sparse as sp
from _helpers import calculate_annuity, configure_logging, load_costs
from build_dynamic_line_rating import (
    DLR_CAP,
    base_lines_in_file_order,
    compose_busmaps,
    hour_labels,
    normalize_ids,
    pair_keys,
    stream_weighted,
)

logger = logging.getLogger(__name__)

KM_PER_MILE = 1.609344
REFERENCE_KV = 500.0


def annual_factor(lifetime: float, wacc_real: float, fom_fraction: float = 0.0) -> float:
    """Annual cost per unit of upfront cost: capital recovery plus fixed O&M."""
    return float(calculate_annuity(lifetime, wacc_real)) + float(fom_fraction)


def voltage_classes(v_nom: pd.Series, classes) -> pd.Series:
    """Voltage class of each base line, one of the configured ``classes`` (kV)."""
    keys = np.array(sorted(float(v) for v in classes))
    v = pd.to_numeric(v_nom, errors="coerce").astype(float)
    unknown = sorted(set(v.dropna().round(1)) - set(keys))
    if unknown:
        raise ValueError(
            f"Base lines at {unknown} kV have no lines.reconductoring entry (configured: {keys.tolist()}); "
            "give every voltage class of the base network a capacity_multiplier and cost_ratio.",
        )
    return v


def class_members(
    base: pd.DataFrame,
    bus_to_model: pd.Series,
    lines: pd.DataFrame,
    classes,
) -> pd.DataFrame:
    """
    One row per (base line, model line) the base line is aggregated into.

    Columns: ``base`` (base line name), ``line`` (model line), ``v`` (class, kV),
    ``share`` (base line's share of the model line's base capacity) and ``weight``
    (its share of its class's base capacity).
    """
    c0 = bus_to_model.reindex(normalize_ids(base.bus0)).to_numpy()
    c1 = bus_to_model.reindex(normalize_ids(base.bus1)).to_numpy()
    crossing = ~(pd.isna(c0) | pd.isna(c1)) & (c0 != c1)
    rows = pd.DataFrame(
        {
            "base": base.index[crossing],
            "key": pair_keys(c0[crossing], c1[crossing]),
            "s": base.s_nom.to_numpy(float)[crossing],
            "v": voltage_classes(base.v_nom, classes).to_numpy()[crossing],
        },
    )
    model = pd.DataFrame({"line": lines.index, "key": pair_keys(lines.bus0, lines.bus1)})
    members = rows.merge(model, on="key").drop(columns="key")

    def normalized(group_keys):
        total = members.groupby(group_keys)["s"].transform("sum")
        count = members.groupby(group_keys)["s"].transform("count")
        return np.where(total > 0, members.s / total.where(total > 0, 1.0), 1.0 / count)

    members["share"] = normalized("line")
    members["weight"] = normalized(["line", "v"])
    logger.info(
        f"{crossing.sum()} of {len(base)} base lines cross model buses; {members.line.nunique()} of "
        f"{len(lines)} model lines aggregate base lines, in {members.groupby(['line', 'v']).ngroups} classes.",
    )
    return members


def base_line_cost_per_mw(
    base_network: pypsa.Network,
    costs: pd.DataFrame,
    length_factor: float,
    cost_model=None,
) -> pd.Series:
    """Annual cost per MW of building each base line new, at its own voltage and route.

    With ``cost_model`` (``lines.regional_costs``) the ReEDS county-pair cost of the line's
    voltage per great-circle km; otherwise, or where the table has no value, the national
    HVAC overhead cost per routed km. ``lines.voltage_factor: false`` prices new circuits at
    500 kV, not these existing lines: reconductoring one costs the same either way.
    """
    from regional_cost import BRANCH_CAPEX_COL, assign_branch_capex, transmission_annual_factor

    lines = base_network.lines
    factor = transmission_annual_factor(costs, "HVAC overhead")
    national = factor * costs.at["HVAC overhead", "capex_per_mw_km"] * lines["length"]
    if cost_model is None:
        return national
    assign_branch_capex(base_network, replace(cost_model, voltage_factor=True))
    km = lines["length"] / max(length_factor, 1e-9)
    regional = factor * base_network.lines[BRANCH_CAPEX_COL] * km
    return regional.fillna(national)


def impedance_factors(
    lines: pd.DataFrame,
    v_bus: pd.Series,
    v_new: pd.Series,
    line_types: dict,
) -> tuple[pd.Series, pd.Series]:
    """``(kappa, s_new)``: susceptance per MW of a new circuit relative to the line's, and its rating.

    A new circuit is of the ``lines.types`` type of the nearest configured voltage to
    ``v_new``: per-unit reactance ``x' * length / v_new**2`` (1 MVA base) and rating
    ``sqrt(3) * v_new * i_nom``. The line's own is ``x / v_bus**2`` at ``s_nom``.
    """
    catalogue = pypsa.Network().line_types
    keys = np.array(sorted(float(v) for v in line_types))
    kappa = pd.Series(1.0, index=lines.index)
    s_new = pd.Series(np.nan, index=lines.index)
    for voltage in v_new.unique():
        kv = keys[np.abs(keys - voltage).argmin()]
        if not np.isclose(kv, voltage):
            logger.info(f"New lines at {voltage:g} kV take the line type of {kv:g} kV.")
        name = next(t for v, t in line_types.items() if np.isclose(float(v), kv))
        x_per_km, i_nom = catalogue.at[name, "x_per_length"], catalogue.at[name, "i_nom"]
        idx = v_new.index[v_new == voltage]
        rating = np.sqrt(3) * voltage * i_nom
        x_new = x_per_km * lines.loc[idx, "length"] / voltage**2
        x_line = lines.loc[idx, "x"] / v_bus.loc[idx] ** 2
        own = x_line * lines.loc[idx, "s_nom"]
        valid = (own > 0) & (x_new > 0)
        kappa.loc[idx] = (own / (x_new * rating)).where(valid, 1.0)
        s_new.loc[idx] = rating
    return kappa, s_new


def new_build_cost_factors(
    members: pd.DataFrame,
    unit_cost: pd.Series,
    v_new: pd.Series,
    exponent: float,
) -> pd.Series:
    """
    Factor on each model line's ``capital_cost`` that prices its new build at ``v_new``.

    With ``lines.voltage_factor`` the unit cost of a base line ``i`` is ``u_i r(v_i)``, its
    route cost ``u_i`` times ``r(v) = (v / 500)^exponent``, and clustering gives the model line
    the capacity-weighted mean ``sum_i w_i u_i r(v_i)`` (``unit_cost`` holds ``u_i r(v_i)``).
    New circuits are built at ``v_new`` along the same routes, ``sum_i w_i u_i r(v_new)``; the
    factor is the ratio of the two. 1 where no base line of the model line has a unit cost.
    """
    from regional_cost import voltage_ratio

    unit = unit_cost.reindex(members.base).to_numpy(dtype=float)
    priced = np.isfinite(unit) & (unit > 0)
    m = members.loc[priced, ["line", "v", "share"]].assign(unit=unit[priced])
    own = m.share * m.unit
    route = own / voltage_ratio(m.v.to_numpy(), exponent)
    at_own = own.groupby(m.line).sum()
    at_route = route.groupby(m.line).sum()
    lines = at_own.index
    factor = at_route / at_own * voltage_ratio(v_new.reindex(lines).to_numpy(), exponent)
    return factor.reindex(v_new.index).fillna(1.0)


def class_weights(members: pd.DataFrame, base_order: pd.Index, classes: pd.MultiIndex):
    """Sparse (classes x base lines) matrix of the class weights, in the order of ``base_order``."""
    col = pd.Series(np.arange(len(base_order)), index=base_order).reindex(members.base).to_numpy()
    row = classes.get_indexer(pd.MultiIndex.from_frame(members[["line", "v"]]))
    return sp.csr_matrix((members.weight.to_numpy(), (row, col)), shape=(len(classes), len(base_order)))


def build_line_upgrades(
    base_network: pypsa.Network,
    busmap_files: list[str],
    network: pypsa.Network,
    slr_file: str,
    dlr_file: str | None,
    costs: pd.DataFrame,
    reconductoring: dict,
    dlr: dict,
    line_types: dict,
    voltage_factor: bool = False,
    length_factor: float = 1.0,
    cost_model=None,
    year: int | None = None,
):
    """``(classes, lines, hourly)`` tables, see the module docstring."""
    multiplier = {float(k): float(v) for k, v in reconductoring["capacity_multiplier"].items()}
    ratio = {float(k): float(v) for k, v in reconductoring["cost_ratio"].items()}
    if set(multiplier) != set(ratio):
        raise ValueError("lines.reconductoring capacity_multiplier and cost_ratio must list the same voltages.")

    base = base_network.lines.copy()
    base.index = base.index.astype(str)
    base["v_nom"] = (base["v_nom"] if "v_nom" in base else base.bus0.map(base_network.buses.v_nom)).astype(float)
    bus_to_model = compose_busmaps(pd.unique(pd.concat([base.bus0, base.bus1])), busmap_files)
    lines = network.lines
    members = class_members(base, bus_to_model, lines, multiplier)

    # class data
    cost_per_mw = base_line_cost_per_mw(base_network, costs, length_factor, cost_model)
    cost_per_mw.index = cost_per_mw.index.astype(str)
    s_line = lines.s_nom.reindex(members.line).to_numpy()
    members["capacity"] = members.share * s_line  # the base line's capacity in the model
    members["rebuild"] = cost_per_mw.reindex(members.base).to_numpy() * members.capacity
    km = base.length.reindex(members.base).to_numpy()
    members["miles"] = km / KM_PER_MILE
    # lines longer than max_length are limited by voltage or stability, not by heat:
    # reconductoring does not raise their capacity
    max_length = reconductoring.get("max_length")
    short = ~(km > float(max_length)) if max_length is not None else np.ones(len(members), dtype=bool)
    members["reconductorable"] = members.capacity.where(short, 0.0)
    members["rebuild"] = members.rebuild.where(short, 0.0)
    a_dlr = annual_factor(dlr["lifetime"], dlr["wacc_real"], dlr.get("fom_fraction", 0.0))
    grouped = members.groupby(["line", "v"])
    table = pd.DataFrame(
        {
            "omega": grouped.share.sum(),
            "s_nom_class": grouped.capacity.sum(),
            "short": grouped.reconductorable.sum(),
            "rebuild": grouped.rebuild.sum(),
            "miles": grouped.miles.sum(),
        },
    )
    v = table.index.get_level_values("v")
    table["reconductorable"] = (table.short / table.s_nom_class.where(table.s_nom_class > 0)).fillna(0.0)
    table["uprate"] = (np.array([multiplier[x] for x in v]) - 1.0) * table.short
    table["reconductor_cost"] = np.array([ratio[x] for x in v]) * table.rebuild
    table["dlr_cost"] = a_dlr * float(dlr["capex"]) * table.miles
    table = table.drop(columns=["rebuild", "short"]).rename_axis(["line", "v_nom"])
    if max_length is not None:
        logger.info(
            f"{int((~short).sum())} of {len(members)} base lines are longer than {float(max_length):g} km "
            "and cannot be reconductored.",
        )

    # line data
    highest = table.reset_index().groupby("line").v_nom.max().reindex(lines.index)
    v_new = (highest.fillna(REFERENCE_KV) if voltage_factor else pd.Series(REFERENCE_KV, index=lines.index)).astype(
        float
    )
    v_bus = lines.bus0.map(network.buses.v_nom).astype(float)
    kappa, s_new = impedance_factors(lines, v_bus, v_new, line_types)
    per_line = pd.DataFrame(
        {
            "v_new": v_new,
            "kappa": kappa,
            "dlr_new_cost": a_dlr * float(dlr["capex"]) * (lines.length / KM_PER_MILE) / s_new,
        },
    ).rename_axis("line")
    # capital_cost prices the line's voltage mix; its new circuits, of v_new, cost r(v_new)
    if voltage_factor and cost_model is not None:
        from regional_cost import BRANCH_CAPEX_COL

        unit_cost = base_network.lines[BRANCH_CAPEX_COL].astype(float)
        unit_cost.index = unit_cost.index.astype(str)
        per_line["new_build_cost_factor"] = new_build_cost_factors(
            members,
            unit_cost,
            v_new,
            cost_model.voltage_exponent,
        )

    # hourly ratings per class
    classes = table.index
    tables = {}
    # without DLR investment (dlr_file None) the gap is zero and the dynamic ratings unread
    for name, path, cap in [("slr", slr_file, None), ("dlr", dlr_file, DLR_CAP)]:
        if path is None:
            continue
        order = base_lines_in_file_order(base_network, path).index
        values, stamps = stream_weighted(path, class_weights(members, order, classes), cap)
        labels = hour_labels(stamps, path, year)
        tables[name] = pd.DataFrame(values, index=pd.Index(labels, name="timestep"))
    columns = [f"{line}|{v:g}" for line, v in classes]
    slr = tables["slr"].set_axis(columns, axis=1)
    dlr_table = tables.get("dlr", tables["slr"])
    gap = (dlr_table - tables["slr"].to_numpy()).set_axis(columns, axis=1)
    hourly = pd.concat({"slr": slr, "gap": gap}, axis=1).round(4)
    hourly.columns = [f"{kind}|{col}" for kind, col in hourly.columns]
    logger.info(
        f"{len(table)} classes on {table.reset_index().line.nunique()} lines: {table.uprate.sum():,.0f} MW by "
        f"reconductoring, mean DLR gap {gap.to_numpy().mean():.3f}.",
    )
    return table, per_line, hourly


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_line_upgrades",
            interconnect="usa",
            simpl="county",
            clusters="all",
            rating_year="2012",
        )
    configure_logging(snakemake)
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    params = snakemake.params

    cost_model = None
    if params.regional_costs:
        from regional_cost import TransmissionCostModel

        cost_model = TransmissionCostModel.from_files(
            snakemake.input.transmission_distance_cost,
            snakemake.input.transmission_basecost,
            dollar_year=params.dollar_year,
            voltage_factor=params.voltage_factor,
        )
    table, per_line, hourly = build_line_upgrades(
        base_network=pypsa.Network(snakemake.input.base_network),
        busmap_files=[snakemake.input.busmap_b, snakemake.input.busmap_s, snakemake.input.busmap_c],
        network=pypsa.Network(snakemake.input.network),
        slr_file=snakemake.input.slr,
        dlr_file=snakemake.input.get("dlr") or None,
        costs=load_costs(snakemake.input.costs, params.costs),
        reconductoring=params.reconductoring,
        dlr=params.dlr,
        line_types=params.line_types,
        voltage_factor=params.voltage_factor,
        length_factor=params.length_factor,
        cost_model=cost_model,
        year=int(snakemake.wildcards.rating_year),
    )
    table.to_csv(snakemake.output.classes)
    per_line.to_csv(snakemake.output.lines)
    hourly.to_parquet(snakemake.output.hourly)
