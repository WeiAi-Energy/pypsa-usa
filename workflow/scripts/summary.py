"""
Calculates summary files.

Adapted from PyPSA-Eur summary statistics reporting script
 - https://github.com/PyPSA/pypsa-eur/blob/master/scripts/make_summary.py
"""

import logging

import pandas as pd
import pypsa
from pypsa.statistics import StatisticsAccessor

logger = logging.getLogger(__name__)


def _iter_components(n: pypsa.Network, names) -> list:
    """Non-empty components of ``n`` among ``names`` (replaces deprecated iterate_components)."""
    return [n.components[name] for name in names if not n.components[name].static.empty]


###
# TRANSMISSION PER INVESTMENT PERIOD (pypsa-bill staged capacities)
###


def period_capacity(static: pd.DataFrame, attr: str, period=None) -> pd.Series:
    """
    Capacity ``attr`` (s_nom, p_nom, sssc_nom, ...) of each asset in investment period ``period``.

    pypsa-bill writes the capacity a staged branch has in an earlier period of a
    perfect-foresight solve to ``<attr>_<period>_opt``; ``<attr>_opt`` is the last period's.
    """
    opt = static[f"{attr}_opt"] if f"{attr}_opt" in static else static[attr]
    column = f"{attr}_{period}_opt"
    if period is not None and column in static:
        return static[column].fillna(opt)
    return opt


def _staged_columns(n: pypsa.Network, period) -> dict:
    """Capacities whose value in ``period`` differs from ``<attr>_opt``: {component: [attr, ...]}."""
    found = {}
    for name, attrs in (("Line", ("s_nom", "sssc_nom")), ("Link", ("p_nom",))):
        static = n.components[name].static
        present = [a for a in attrs if f"{a}_{period}_opt" in static and f"{a}_opt" in static]
        if present and not static.empty:
            found[name] = present
    return found


def line_capex_correction(n: pypsa.Network, period=None, last: bool = True) -> pd.Series:
    """
    Per line, what turns PyPSA's line capex into the investment of the bill's design.

    PyPSA charges the whole ``s_nom_opt`` at ``capital_cost``. Reconductored capacity (the
    uprate ``R``) costs its reconductoring instead, and DLR its own investment: per voltage
    class ``reconductor_cost * rho`` and ``dlr_cost * (d_o + d_r)``, plus DLR on new build,
    written by solve_network (``store_line_upgrades``). Annualized, USD/a.
    """
    lines = n.lines
    suffix = "" if last or period is None else f"_{period}"

    def col(name):
        return lines[name].fillna(0.0) if name in lines else pd.Series(0.0, index=lines.index)

    return (
        -lines.capital_cost * col(f"s_nom_uprate{suffix}_opt")
        + col(f"reconductor_cost{suffix}_opt")
        + col(f"dlr_cost{suffix}_opt")
    )


def _add_line_correction(stats: pd.DataFrame, key, correction: pd.Series, n: pypsa.Network) -> None:
    """Add ``correction`` (per line) to ``stats[key]`` on the Line rows, by name or carrier."""
    lines = n.lines
    rows = stats.index[stats.index.get_level_values(0) == "Line"]
    if rows.empty or key not in stats.columns or not correction.abs().sum():
        return
    names = list(stats.index.names)
    if "name" in names:
        per_row = correction.reindex(rows.get_level_values("name")).fillna(0.0).to_numpy()
    elif "carrier" in names:
        # statistics label carriers by their nice name unless nice_names=False
        nice = n.carriers.nice_name.where(n.carriers.nice_name.astype(bool), n.carriers.index.to_series())
        by_carrier = correction.groupby(lines.carrier).sum()
        by_carrier = pd.concat([by_carrier, by_carrier.rename(nice).groupby(level=0).sum()])
        by_carrier = by_carrier[~by_carrier.index.duplicated()]
        per_row = by_carrier.reindex(rows.get_level_values("carrier")).fillna(0.0).to_numpy()
    elif len(rows) == 1:
        per_row = [correction.sum()]
    else:
        logger.warning("Line capex correction skipped: statistics grouped by %s.", names)
        return
    stats.loc[rows, key] = stats.loc[rows, key].fillna(0.0) + per_row


def statistics_with_staged_capacities(n: pypsa.Network, **kwargs) -> pd.DataFrame:
    """
    ``n.statistics(**kwargs)`` with transmission as built in each investment period.

    - Staged branches (pypsa-bill) have one capacity per period, but PyPSA's statistics take
      ``s_nom_opt``/``p_nom_opt``/``sssc_nom_opt`` (the last period's) in every period: each
      earlier period's columns of the branch rows are recomputed on a copy at that period's.
    - Line capex is corrected to the reconductoring and DLR investment of each period
      (:func:`line_capex_correction`).
    """
    stats = n.statistics(**kwargs)
    periods = list(n.investment_periods)
    multi = len(periods) >= 2 and isinstance(stats.columns, pd.MultiIndex)
    for period in periods[:-1] if multi else []:
        staged = _staged_columns(n, period)
        if not staged:
            continue
        m = n.copy()
        for name, attrs in staged.items():
            static = m.components[name].static
            for attr in attrs:
                static[f"{attr}_opt"] = period_capacity(static, attr, period)
        at_period = m.statistics(**kwargs)
        rows = stats.index[stats.index.get_level_values(0).isin(list(staged))]
        for metric in stats.columns.get_level_values(0).unique():
            key = (metric, period)
            if key in stats.columns and key in at_period.columns:
                stats.loc[rows, key] = at_period[key].reindex(rows)
    if "Capital Expenditure" in stats.columns.get_level_values(0):
        if multi:
            for i, period in enumerate(periods):
                correction = line_capex_correction(n, period, last=i == len(periods) - 1)
                _add_line_correction(stats, ("Capital Expenditure", period), correction, n)
        else:
            _add_line_correction(stats, "Capital Expenditure", line_capex_correction(n), n)
    return stats


###
# ENERGY SUPLPY
###


def get_primary_energy_use(n: pypsa.Network) -> pd.DataFrame:
    """Gets timeseries primary energy use by bus and carrier."""
    link_energy_use = (
        StatisticsAccessor(n)
        .withdrawal(
            components=["Link", "Store", "StorageUnit"],
            groupby_time=False,
            groupby=["bus", "carrier"],
        )
        .droplevel("component")
    )

    gen_dispatch = (
        StatisticsAccessor(n)
        .supply(
            groupby_time=False,
            components=["Generator"],
            groupby=["name", "bus", "carrier"],
        )
        .droplevel("component")
    )
    gen_eff = n.get_switchable_as_dense("Generator", "efficiency")

    gen_energy_use = gen_dispatch.T.mul(1 / gen_eff, axis=0, level="name").T.droplevel(
        "name",
    )

    return (
        pd.concat([gen_energy_use, link_energy_use])
        # .reset_index() commenting this out seems to fix issue in multi-horizon indexing
        .groupby(["bus", "carrier"])
        .sum()
    )


def get_energy_timeseries(n: pypsa.Network) -> pd.DataFrame:
    """Gets timeseries energy production."""

    def _get_energy_one_port(n: pypsa.Network, c: str) -> pd.DataFrame:
        return (
            c.dynamic.p.multiply(  # .multiply(n.snapshot_weightings.generators, axis=0)
                c.static.sign,
            )
            .T.groupby(c.static.carrier)
            .sum()
            .T
        )

    def _get_energy_multi_port(n: pypsa.Network, c: str) -> pd.DataFrame:
        c_energies = (
            pd.DataFrame(
                index=n.snapshots,
                columns=c.static.carrier.unique(),
            )
            .astype(float)
            .fillna(0)
        )
        for port in [col[3:] for col in c.static.columns if col[:3] == "bus"]:
            if port == "0":  # only track flow in one direction
                continue
            totals = c.dynamic["p" + port]  # .multiply(n.snapshot_weightings.generators,axis=0,)
            if totals.empty:
                continue
            # remove values where bus is missing (bug in nomopyomo)
            no_bus = c.static.index[c.static["bus" + port] == ""]
            totals.loc[no_bus] = float(
                n.components[c.name].defaults.loc["p" + port, "default"],
            )
            c_energies -= totals.T.groupby(c.static.carrier).sum().T
        return c_energies

    energy = []
    for c in _iter_components(n, n.one_port_components | n.branch_components):
        if c.name in ("Generator", "StorageUnit", "Store"):
            e = _get_energy_one_port(n, c)
        elif c.name in ("Link"):
            e = _get_energy_multi_port(n, c)
        else:
            continue
        energy.append(e)

    return pd.concat(energy, axis=1)


###
# ENERGY DEMAND
###


def get_demand_timeseries(n: pypsa.Network) -> pd.DataFrame:
    """Gets timeseries energy demand."""
    return pd.DataFrame(n.loads_t.p.sum(axis=1)).rename(columns={0: "Demand"})


###
# COSTS
###


def get_generator_marginal_costs(
    n: pypsa.Network,
    resample_period: str = "D",
) -> pd.DataFrame:
    """
    Gets generator marginal costs of Units with static MC and units with time
    varying MC.
    """
    df_mc = (
        n.get_switchable_as_dense("Generator", "marginal_cost")
        .loc[n.investment_periods[0]]
        .resample(resample_period)
        .mean()
    )
    df_long = pd.melt(
        df_mc.reset_index(),
        id_vars=["timestep"],
        var_name="Generator",
        value_name="Value",
    )
    df_long["Carrier"] = df_long["Generator"].map(n.generators.carrier)
    return df_long


def get_fuel_costs(n: pypsa.Network) -> pd.DataFrame:
    """
    Gets fuel costs per generator, bus, and carrier.

    Units are $/MWh
    """
    # approximates for 2030
    fixed_voms = {
        "coal": 8.18,
        "oil": 6.42,
        "CCGT": 1.84,
        "OCGT": 6.44,
        "nuclear": 2.47,
    }

    # will return generator level of (fuel_costs / efficiency)
    marginal_costs = n.get_switchable_as_dense("Generator", "marginal_cost").loc[n.investment_periods[0]].T
    marginal_costs = marginal_costs[marginal_costs.index.map(n.generators.carrier).isin(list(fixed_voms))]
    voms = pd.Series(
        index=marginal_costs.index,
        data=marginal_costs.index.map(n.generators.carrier).map(fixed_voms).astype(float).fillna(0),
    ).astype(float)
    marginal_costs = marginal_costs.subtract(voms, axis=0)

    # remove the efficiency cost
    eff = n.get_switchable_as_dense("Generator", "efficiency").loc[n.investment_periods[0]].T
    eff = eff[eff.index.map(n.generators.carrier).isin(list(fixed_voms))]
    fuel_costs = marginal_costs.mul(eff, axis=0)

    # add indices for bus and carrier
    # the index is "name" in PyPSA 1.x ("Generator" before)
    fuel_costs = fuel_costs.rename_axis("Generator").reset_index()
    fuel_costs["bus"] = fuel_costs.Generator.map(n.generators.bus)
    fuel_costs["carrier"] = fuel_costs.Generator.map(n.generators.carrier)
    fuel_costs = fuel_costs.groupby(["carrier", "bus", "Generator"]).sum().T

    fuel_costs.index = pd.to_datetime(fuel_costs.index)
    return fuel_costs.T


###
# EMISSIONS
###


def get_node_carrier_emissions_timeseries(n: pypsa.Network) -> pd.DataFrame:
    """Gets timeseries emissions by bus and carrier."""
    energy = get_primary_energy_use(n)
    co2 = n.carriers[["nice_name", "co2_emissions"]].reset_index().set_index("nice_name")[["co2_emissions"]].squeeze()
    return energy.T.mul(n.snapshot_weightings.objective, axis=0).T.mul(co2, level="carrier", axis=0)


def get_node_emissions_timeseries(n: pypsa.Network) -> pd.DataFrame:
    """Gets timeseries emissions per node."""
    return (
        get_node_carrier_emissions_timeseries(n)
        .droplevel("carrier")
        # .reset_index() fix for multi-horizon
        .groupby("bus")
        .sum()
        .T
    )


def get_tech_emissions_timeseries(n: pypsa.Network) -> pd.DataFrame:
    """Gets timeseries emissions per technology."""
    return (
        get_node_carrier_emissions_timeseries(n)
        .droplevel("bus")
        # .reset_index()
        .groupby("carrier")
        .sum()
        .T
    )
