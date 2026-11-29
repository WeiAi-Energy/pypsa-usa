"""
Per-carrier-group limits on the growth of installed capacity (``costs: max_growth``).

Each key of ``costs: max_growth: carriers`` is a group of every carrier whose name contains the key
(``battery`` takes ``battery`` and every ``Xhr_battery_storage``). Period ``p`` spans ``Δ_p``
years since the period before, the first period since ``fleet_year``, the year of the
existing-fleet data. The cumulative capacity of a group,

    C(p) = S0 + NB(1) + ... + NB(p),

with ``S0`` the existing fleet and ``NB(q)`` the new builds of period ``q``, may grow by at most
``rate`` per year, plus an optional ``base`` in MW per year:

    C(p) <= rate**Δ_p * C(p-1) + base * Δ_p
    i.e.  NB(p) <= (rate**Δ_p - 1) * C(p-1) + base * Δ_p

Capacity is counted gross: retirements do not lower ``C``. Without ``rate`` every period is
capped at ``base * Δ_p``.

``NB(p)`` sums the vintages of the group with ``build_year == p`` over generators, storage units,
links and stores: the extendable assets not named ``"<name> existing"``, counted by what they add
(``p_nom_opt - p_nom``). Every other asset of the group with ``build_year <= fleet_year`` belongs
to ``S0`` with its ``p_nom``; one built later (planned units in the fleet data) is a fixed new
build of the first period at or after its ``build_year``. A fleet unit without a build year
(``build_year`` 0) counts as standing in ``fleet_year``.
Under myopic foresight the vintages of the periods before are fixed already and enter ``C(p-1)``
with their solved capacity; ``S0`` then counts the existing fleet as it stands after the
economic retirements of those periods.
"""

import logging

import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from linopy import LinearExpression
from opts._helpers import get_model_horizon

logger = logging.getLogger(__name__)

NAME = "GrowthLimit"
COMPONENTS = {"Generator": "p_nom", "StorageUnit": "p_nom", "Link": "p_nom", "Store": "e_nom"}


def read_growth_limits(max_growth: dict | None) -> tuple[pd.DataFrame, int | None]:
    """The ``base`` (MW/yr, 0 when unset) and ``rate`` (NaN when unset) of each group, and the fleet year."""
    max_growth = max_growth or {}
    rows = {}
    for group, params in (max_growth.get("carriers") or {}).items():
        params = params or {}
        base, rate = params.get("base"), params.get("rate")
        if base is None and rate is None:
            raise ValueError(f"costs.max_growth.carriers.{group} needs a rate, a base or both.")
        if rate is not None and rate <= 0:
            raise ValueError(f"costs.max_growth.carriers.{group}.rate must be a positive multiplier, got {rate}.")
        rows[group] = {"base": float(base or 0.0), "rate": np.nan if rate is None else float(rate)}
    limits = pd.DataFrame.from_dict(rows, orient="index", columns=["base", "rate"])
    return limits, max_growth.get("fleet_year")


def group_carriers(groups: pd.Index, carriers: pd.Index) -> pd.Series:
    """Group of each carrier whose name contains a group key; a carrier in two groups raises."""
    members = {group: carriers[carriers.str.contains(group, regex=False)] for group in groups}
    mapping = pd.Series({carrier: group for group, names in members.items() for carrier in names}, dtype=object)
    counts = pd.Series([c for names in members.values() for c in names]).value_counts()
    if (counts > 1).any():
        raise ValueError(f"Carriers in more than one costs.max_growth group: {', '.join(counts[counts > 1].index)}.")
    return mapping


def period_years(periods: list[int], fleet_year: int) -> pd.Series:
    """Years each investment period spans, ``Δ_p``; the first one starts at ``fleet_year``."""
    years = np.diff([fleet_year, *periods])
    if (years <= 0).any():
        raise ValueError(f"costs.max_growth.fleet_year ({fleet_year}) must lie before the first period {periods[0]}.")
    return pd.Series(years, index=periods, dtype=float)


def capacity_terms(
    n: pypsa.Network,
    groups: pd.Series,
    periods: list[int],
    model_periods: list[int],
    fleet_year: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """New builds and existing fleet of each group.

    Returns the new builds (one row per asset: ``group``, ``period``, ``label`` of the capacity
    variable or -1 for a fixed asset, and ``p_nom``) and ``S0`` per group. A fleet unit built
    after ``fleet_year`` (planned in the fleet data) is a fixed new build of the period it falls in.
    """
    m = n.model
    builds, stock, uncovered = [], [], []
    for component, attr in COMPONENTS.items():
        static = n.components[component].static
        if static.empty or "carrier" not in static:
            continue
        assets = static[static.carrier.isin(groups.index)]
        if assets.empty:
            continue
        group = assets.carrier.map(groups)
        vintage = ~assets.index.str.contains("existing", case=False, na=False) & assets.build_year.isin(periods)
        extendable = assets[f"{attr}_extendable"].astype(bool)

        labels = pd.Series(-1, index=assets.index)
        var_name = f"{component}-{attr}"
        if var_name in m.variables:
            var = m[var_name]
            dim = var.dims[0]
            names = assets.index[vintage & extendable & assets.build_year.isin(model_periods)]
            names = names.intersection(var.indexes[dim])
            labels.loc[names] = var.labels.sel({dim: names}).values
        modelled = labels >= 0
        # myopic: the vintages of the periods before the model are fixed with their solved capacity
        prior = vintage & ~extendable & (assets.build_year < min(model_periods))
        # vintages of later periods (myopic) are not built yet
        later = vintage & extendable & ~modelled
        fleet = ~(modelled | prior | later)

        uncovered += list(assets.index[extendable & fleet & ~assets.index.str.contains("existing", case=False)])
        part = pd.DataFrame(
            {"group": group, "period": assets.build_year, "label": labels, "p_nom": assets[attr].astype(float)},
        )
        # fleet units planned after fleet_year: fixed builds of the first period at or after their build_year
        planned = fleet & (assets.build_year > fleet_year) & (assets.build_year <= periods[-1])
        position = np.searchsorted(periods, assets.build_year[planned].to_numpy(), side="left")
        part.loc[planned, "period"] = np.asarray(periods)[position]
        builds.append(part[modelled | prior | planned])
        stock.append(part[fleet & (assets.build_year <= fleet_year)].groupby("group").p_nom.sum())
        # a vintage that holds capacity before the solve adds only what it builds on top
        stock.append(part[modelled].groupby("group").p_nom.sum())

    if uncovered:
        logger.warning(
            f"{len(uncovered)} extendable assets of growth-limited carriers have no investment-period "
            f"build_year and are not limited (e.g. {', '.join(uncovered[:5])}).",
        )
    builds = pd.concat(builds) if builds else pd.DataFrame(columns=["group", "period", "label", "p_nom"])
    builds["period"] = builds.period.astype(int)
    s0 = pd.concat(stock).groupby(level=0).sum() if stock else pd.Series(dtype=float)
    return builds, s0


def add_growth_limits(n: pypsa.Network, config: dict) -> None:
    """Limit the capacity growth of each carrier group per investment period (see module docstring)."""
    limits, fleet_year = read_growth_limits(config.get("costs", {}).get("max_growth"))
    if limits.empty:
        return
    if fleet_year is None:
        raise ValueError("costs.max_growth.fleet_year is required with growth limits.")

    m = n.model
    periods = sorted(int(p) for p in n.investment_periods)
    model_periods = [int(p) for p in get_model_horizon(m) if p in periods]
    if not periods or not model_periods:
        return
    years = period_years(periods, int(fleet_year))

    carriers = pd.Index(
        pd.concat([n.components[c].static.get("carrier", pd.Series(dtype=object)) for c in COMPONENTS]).unique(),
    ).dropna()
    groups = group_carriers(limits.index, carriers.astype(str))
    empty = limits.index.difference(groups.unique())
    if not empty.empty:
        logger.warning(f"Growth-limit groups that match no carrier: {', '.join(empty)}.")
    builds, s0 = capacity_terms(n, groups, periods, model_periods, int(fleet_year))

    # k = rate**Δ_p - 1 per group (rows) and model period; NaN without rate
    k = pd.DataFrame(
        np.power.outer(limits.rate.to_numpy(), years.loc[model_periods].to_numpy()) - 1,
        index=limits.index,
        columns=model_periods,
    )
    # row (group, p): NB(p) - k Σ_{q<p} NB(q) <= k S0 + base Δ_p, with the constants of NB moved right
    parts = [builds[builds.period == p].assign(row=p, coeff=1.0) for p in model_periods]
    for p in model_periods:
        earlier = builds[builds.period < p].assign(row=p)
        earlier["coeff"] = -earlier.group.map(k[p]).to_numpy()
        parts.append(earlier.dropna(subset="coeff"))
    terms = pd.concat(parts)
    # an extendable vintage adds p_nom_opt - p_nom; a fixed one its p_nom
    terms["constant"] = np.where(terms.label >= 0, -terms.p_nom, terms.p_nom) * terms.coeff

    rows = pd.MultiIndex.from_product([limits.index, model_periods], names=["group", "period"])
    k_rows = k.rename_axis(index="group", columns="period").stack().reindex(rows).fillna(0.0)
    constants = terms.groupby(["group", "row"]).constant.sum().rename_axis(rows.names)
    rhs = (
        k_rows * s0.reindex(rows.get_level_values(0), fill_value=0.0).to_numpy()
        + limits.base.reindex(rows.get_level_values(0)).to_numpy() * years.reindex(rows.get_level_values(1)).to_numpy()
        - constants.reindex(rows, fill_value=0.0)
    )

    variables = terms[terms.label >= 0].set_index(["group", "row"])
    variables.index.names = rows.names
    counts = variables.groupby(level=[0, 1]).size().reindex(rows, fill_value=0)
    active = counts > 0
    if not active.any():
        return
    if (rhs[active] < 0).any():
        logger.warning(
            "Growth limits below the fixed builds of the periods before (infeasible): "
            + ", ".join(f"{g} {p}" for g, p in rhs[active & (rhs < 0)].index),
        )

    width = int(counts.max())
    labels = np.full((len(rows), width), -1, dtype=np.int64)
    coeffs = np.zeros((len(rows), width))
    position = rows.get_indexer(variables.index)
    slot = variables.groupby(level=[0, 1]).cumcount().to_numpy()
    labels[position, slot] = variables.label.to_numpy()
    coeffs[position, slot] = variables.coeff.to_numpy()

    shape = (len(limits.index), len(model_periods))
    coords = {"group": limits.index, "period": model_periods}
    lhs = LinearExpression(
        xr.Dataset(
            {
                "vars": (("group", "period", "_term"), labels.reshape(*shape, width)),
                "coeffs": (("group", "period", "_term"), coeffs.reshape(*shape, width)),
            },
            coords=coords,
        ),
        m,
    )
    m.add_constraints(
        lhs,
        "<=",
        xr.DataArray(rhs.to_numpy().reshape(shape), coords=coords),
        name=f"{NAME}-capacity",
        mask=xr.DataArray(active.to_numpy().reshape(shape), coords=coords),
    )
    for group in limits.index:
        members = ", ".join(sorted(groups.index[groups == group]))
        rate, base = limits.at[group, "rate"], limits.at[group, "base"]
        logger.info(
            f"Growth limit {group} [{members}]: existing {s0.get(group, 0.0) / 1e3:.1f} GW in {fleet_year}"
            + ("" if np.isnan(rate) else f", x{rate:g}/yr")
            + (f", +{base:g} MW/yr" if base else ""),
        )
