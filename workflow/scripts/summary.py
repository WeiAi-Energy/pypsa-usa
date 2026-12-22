"""
Calculates summary files.

Adapted from PyPSA-Eur summary statistics reporting script
 - https://github.com/PyPSA/pypsa-eur/blob/master/scripts/make_summary.py
"""

import logging

import pandas as pd
import pypsa
from opts.bidirectional_link import bidirectional_pairs
from pypsa.statistics import StatisticsAccessor

logger = logging.getLogger(__name__)


def _iter_components(n: pypsa.Network, names) -> list:
    """Non-empty components of ``n`` among ``names`` (replaces deprecated iterate_components)."""
    return [n.components[name] for name in names if not n.components[name].static.empty]


###
# CAPACITIES PER INVESTMENT PERIOD (pypsa-bill staged branches, myopic horizons)
###

# capacities whose optimum can differ from one investment period to the next
NOMINAL_ATTRS = {
    "Generator": ("p_nom",),
    "StorageUnit": ("p_nom",),
    "Store": ("e_nom",),
    "Line": ("s_nom", "sssc_nom"),
    "Link": ("p_nom",),
}
# the statistics computed from ``<attr>_opt``; the others only read dispatch, prices and ``<attr>``
CAPACITY_STATISTICS = ("optimal_capacity", "capacity_factor", "curtailment", "capex")


def period_capacity(static: pd.DataFrame, attr: str, period=None) -> pd.Series:
    """
    Capacity ``attr`` (s_nom, p_nom, sssc_nom, ...) of each asset in investment period ``period``.

    pypsa-bill writes the capacity a staged branch has in an earlier period of a
    perfect-foresight solve to ``<attr>_<period>_opt``, and a myopic solve that of every
    asset in every horizon (``store_myopic_period_columns``); ``<attr>_opt`` is the last period's.
    """
    opt = static[f"{attr}_opt"] if f"{attr}_opt" in static else static[attr]
    column = f"{attr}_{period}_opt"
    if period is not None and column in static:
        return static[column].fillna(opt)
    return opt


def _set_period_capacities(m: pypsa.Network, n: pypsa.Network, period) -> None:
    """Set ``<attr>_opt`` of ``m``, a copy of ``n``, to the capacity in ``period``: zero where not active."""
    for name, attrs in NOMINAL_ATTRS.items():
        c = n.components[name]
        if c.static.empty:
            continue
        active = _active_in(c, period)
        for attr in attrs:
            if f"{attr}_opt" in c.static:
                capacity = period_capacity(c.static, attr, period).where(active, 0.0)
                m.components[name].static[f"{attr}_opt"] = capacity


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


def _add_line_correction(stats: pd.DataFrame, key, correction: pd.Series, n: pypsa.Network, levels: list) -> None:
    """
    Add ``correction`` (per line) to ``stats[key]`` on the Line rows, by name or carrier.

    ``levels`` names the index levels of ``stats``, which ``n.statistics()`` leaves unnamed.
    """
    lines = n.lines
    rows = stats.index[stats.index.get_level_values(0) == "Line"]
    if rows.empty or key not in stats.columns or not correction.abs().sum():
        return
    if "name" in levels:
        per_row = correction.reindex(rows.get_level_values(levels.index("name"))).fillna(0.0).to_numpy()
    elif levels == ["component", "carrier"]:
        # statistics label carriers by their nice name unless nice_names=False
        nice = n.carriers.nice_name.where(n.carriers.nice_name.astype(bool), n.carriers.index.to_series())
        by_carrier = correction.groupby(lines.carrier).sum()
        by_carrier = pd.concat([by_carrier, by_carrier.rename(nice).groupby(level=0).sum()])
        by_carrier = by_carrier[~by_carrier.index.duplicated()]
        per_row = by_carrier.reindex(rows.get_level_values(1)).fillna(0.0).to_numpy()
    elif len(rows) == 1:
        per_row = [correction.sum()]
    else:
        logger.warning("Line capex correction skipped: statistics grouped by %s.", levels)
        return
    stats.loc[rows, key] = stats.loc[rows, key].fillna(0.0) + per_row


def statistics_with_staged_capacities(n: pypsa.Network, **kwargs) -> pd.DataFrame:
    """
    ``n.statistics(**kwargs)`` with the capacities of each investment period.

    - PyPSA's statistics take ``<attr>_opt`` (the last period's) in every period, although
      staged branches (pypsa-bill) and, under myopic foresight, all assets have one capacity
      per period: plants retire economically, transmission grows. Its curtailment also counts
      the assets a period does not have yet, or no longer. ``CAPACITY_STATISTICS`` are
      therefore recomputed for each period on a copy that has the capacities of that period.
    - Line capex is corrected to the reconductoring and DLR investment of each period
      (:func:`line_capex_correction`), with the objective weight of the period, by which
      PyPSA multiplies capex and opex.
    """
    stats = n.statistics(**kwargs)
    periods = list(n.investment_periods)
    multi = isinstance(n.snapshots, pd.MultiIndex) and isinstance(stats.columns, pd.MultiIndex)
    if multi:
        m = n.copy()
        for period in periods:
            _set_period_capacities(m, n, period)
            for statistic in CAPACITY_STATISTICS:
                at_period = getattr(m.statistics, statistic)(**kwargs)
                key = (at_period.attrs["name"], period)
                if key in stats.columns and period in at_period:
                    # n.statistics() fills the components a statistic does not cover with 0
                    stats[key] = at_period[period].reindex(stats.index, fill_value=0.0)
    if "Capital Expenditure" in stats.columns.get_level_values(0):
        # a single statistic names the index levels, the table of all of them does not
        levels = list(n.statistics.capex(**{**kwargs, "components": ["Line"]}).index.names)
        if multi:
            weights = n.investment_period_weightings["objective"]
            for i, period in enumerate(periods):
                correction = line_capex_correction(n, period, last=i == len(periods) - 1) * weights[period]
                _add_line_correction(stats, ("Capital Expenditure", period), correction, n, levels)
        else:
            _add_line_correction(stats, "Capital Expenditure", line_capex_correction(n), n, levels)
    return stats


def transmission_investment(n: pypsa.Network) -> pd.DataFrame:
    """
    Transmission built by each investment period: new build, reconductoring, DLR and SSSC.

    Capacities in MW (MVA for SSSC); costs annualized in USD/a, before the investment
    period weighting of the objective. ``base`` is the line capacity before expansion.
    An HVDC corridor is a ``_fwd``/``_rev`` pair of links that expand together: its MW are
    counted once, while each link carries its half of the corridor's cost.
    New build is the added capacity that is not reconductoring. Reconductoring and DLR
    costs need ``reconductor_cost*_opt``/``dlr_cost*_opt`` from solve_network
    (``store_line_upgrades``); without them they are NaN.
    """
    periods = list(n.investment_periods) or [None]
    lines = n.lines
    base = lines["s_nom_upgrade_base"] if "s_nom_upgrade_base" in lines else lines["s_nom_min"]
    dc = n.links[(n.links.carrier == "DC") & n.links.p_nom_extendable]
    dc_reverse = list(bidirectional_pairs(dc.index).values())
    rows = {}
    for i, period in enumerate(periods):
        last = i == len(periods) - 1
        suffix = "" if last or period is None else f"_{period}"
        active = (
            n.components["Line"].get_active_assets(investment_period=period)
            if period is not None
            else pd.Series(True, index=lines.index)
        ).reindex(lines.index, fill_value=False)
        lines_p = lines[active]
        capacity = period_capacity(lines_p, "s_nom", period)
        added = (capacity - base[active]).clip(lower=0.0)
        uprate = lines_p.get(f"s_nom_uprate{suffix}_opt", pd.Series(0.0, index=lines_p.index)).fillna(0.0)
        new = (added - uprate).clip(lower=0.0)

        def column(name, default=float("nan"), frame=lines_p):
            return frame[name].fillna(0.0) if name in frame else pd.Series(default, index=frame.index)

        sssc = (
            period_capacity(lines_p, "sssc_nom", period)
            if "sssc_nom_opt" in lines_p
            else pd.Series(0.0, index=lines_p.index)
        ).fillna(0.0)
        dc_new = (period_capacity(dc, "p_nom", period) - dc.p_nom_min).clip(lower=0.0) if not dc.empty else pd.Series()
        rows[period] = {
            "AC lines: base [MW]": base[active].sum(),
            "AC lines: added [MW]": added.sum(),
            "AC new build [MW]": new.sum(),
            "AC new build [MW*km]": (new * lines_p.length).sum(),
            "AC new build capex [USD/a]": (new * lines_p.capital_cost).sum(),
            "Reconductoring [MW]": uprate.sum(),
            "Reconductoring [lines]": int((uprate > 1.0).sum()),
            "Reconductoring capex [USD/a]": column(f"reconductor_cost{suffix}_opt").sum(min_count=1),
            "DLR [MW of lines]": column(f"dlr_capacity{suffix}_opt", 0.0).sum(),
            "DLR [lines]": int((column(f"dlr_capacity{suffix}_opt", 0.0) > 1.0).sum()),
            "DLR capex [USD/a]": column(f"dlr_cost{suffix}_opt").sum(min_count=1),
            "SSSC [MVA]": sssc.sum(),
            "SSSC [lines]": int((sssc > 1.0).sum()),
            "SSSC capex [USD/a]": (
                (sssc * lines_p.capital_cost_sssc).sum() if "capital_cost_sssc" in lines_p else float("nan")
            ),
            "HVDC new build [MW]": dc_new.drop(dc_reverse).sum(),
            "HVDC new build capex [USD/a]": (dc_new * dc.capital_cost).sum() if not dc.empty else 0.0,
        }
        capex = [k for k in rows[period] if k.endswith("capex [USD/a]")]
        rows[period]["Transmission capex [USD/a]"] = pd.Series([rows[period][k] for k in capex]).sum(min_count=1)
        if period is not None and not n.investment_period_weightings.empty:
            rows[period]["period objective weight"] = float(n.investment_period_weightings.objective[period])
    return pd.DataFrame(rows).rename_axis(columns="period")


###
# SYSTEM COSTS PER INVESTMENT PERIOD, COST TYPE AND SEGMENT
###

COST_INDEX = ["period", "cost_type", "sector", "technology"]
COST_COLUMNS = ["annual_cost", "years", "discount_weight", "undiscounted_cost", "discounted_cost", "in_objective"]
TRANSMISSION_CARRIERS = ("AC", "DC")
# (component, nominal attribute, dispatch series charged at marginal_cost)
COST_COMPONENTS = [
    ("Generator", "p_nom", "p"),
    ("StorageUnit", "p_nom", "p_dispatch"),
    ("Store", "e_nom", "p"),
    ("Link", "p_nom", "p0"),
]
# further dispatch-dependent costs: (component, cost attribute, series)
STORAGE_COSTS = [
    ("StorageUnit", "marginal_cost_storage", "state_of_charge"),
    ("StorageUnit", "spill_cost", "spill"),
    ("Store", "marginal_cost_storage", "e"),
]


def _cost_periods(n: pypsa.Network) -> tuple[list, dict, dict]:
    """Investment periods with their length in years and objective weight (discounting)."""
    if n.investment_periods.empty:
        return [None], {None: 1.0}, {None: 1.0}
    weightings = n.investment_period_weightings
    periods = list(n.investment_periods)
    return periods, weightings["years"].astype(float).to_dict(), weightings["objective"].astype(float).to_dict()


def _active_in(c, period) -> pd.Series:
    if period is None:
        return pd.Series(True, index=c.static.index)
    return c.get_active_assets(investment_period=period).reindex(c.static.index, fill_value=False)


def pre_solve_capacity(static: pd.DataFrame, attr: str) -> pd.Series:
    """Capacity before the optimisation: ``<attr>_initial`` where the myopic loop stashed it."""
    return static[f"{attr}_initial"] if f"{attr}_initial" in static else static[attr]


def _segment(c_name: str, carrier: pd.Series) -> pd.DataFrame:
    """``sector`` and ``technology`` of each asset of component ``c_name``."""
    carrier = carrier.astype(str)
    if c_name == "Line":
        sector = pd.Series("transmission", index=carrier.index)
    elif c_name == "Link":
        sector = pd.Series("conversion", index=carrier.index).mask(carrier.isin(TRANSMISSION_CARRIERS), "transmission")
    elif c_name in ("StorageUnit", "Store"):
        sector = pd.Series("storage", index=carrier.index)
    else:
        sector = carrier.map(lambda x: "load shedding" if x == "load" else "generation")
    technology = carrier.replace({"DC": "HVDC", "AC": "AC link"}) if c_name == "Link" else carrier
    return pd.DataFrame({"sector": sector, "technology": technology})


def _rows(values: pd.Series, segment: pd.DataFrame, period, cost_type: str, in_objective) -> pd.DataFrame:
    """Sum ``values`` (per asset) by segment into cost rows."""
    frame = segment.reindex(values.index).assign(annual_cost=values.astype(float))
    frame["in_objective"] = (
        in_objective.reindex(values.index).fillna(False).astype(bool)
        if isinstance(in_objective, pd.Series)
        else bool(in_objective)
    )
    frame = frame[frame.annual_cost != 0]
    if frame.empty:
        return pd.DataFrame(columns=[*COST_INDEX, "annual_cost", "in_objective"])
    grouped = frame.groupby(["sector", "technology", "in_objective"], as_index=False).annual_cost.sum()
    return grouped.assign(period=period, cost_type=cost_type)


def _line_investment(n: pypsa.Network, period, last: bool) -> list[pd.DataFrame]:
    """
    Annualized investment of AC lines in ``period``: new build, reconductoring, DLR and SSSC.

    New build is the capacity above the line's capacity before expansion that is not
    reconductoring, ``S_p - s0 - R_p``, at ``capital_cost`` (new circuits at the new-build
    voltage). Reconductoring and DLR take the costs ``store_line_upgrades`` wrote per
    period (DLR on original, reconductored and new conductors). SSSCs are charged at
    ``capital_cost_sssc`` on their capacity of the period.
    """
    c = n.components["Line"]
    lines = c.static
    if lines.empty:
        return []
    suffix = "" if last or period is None else f"_{period}"
    active = _active_in(c, period).astype(float)
    base = lines["s_nom_upgrade_base"] if "s_nom_upgrade_base" in lines else lines["s_nom_min"]
    capacity = period_capacity(lines, "s_nom", period)
    uprate = lines.get(f"s_nom_uprate{suffix}_opt", pd.Series(0.0, index=lines.index)).fillna(0.0)
    new_build = (capacity - base - uprate).clip(lower=0.0)

    def column(name):
        return lines[name].fillna(0.0) if name in lines else pd.Series(0.0, index=lines.index)

    parts = {
        "AC new build": new_build * lines.capital_cost,
        "AC reconductoring": column(f"reconductor_cost{suffix}_opt"),
        "AC DLR": column(f"dlr_cost{suffix}_opt"),
    }
    if "sssc_nom_opt" in lines and "capital_cost_sssc" in lines:
        sssc = period_capacity(lines, "sssc_nom", period).fillna(0.0)
        parts["SSSC"] = sssc * lines.capital_cost_sssc.fillna(0.0)
    rows = []
    for technology, values in parts.items():
        total = float((values * active).sum())
        if total != 0:
            rows.append(
                pd.DataFrame(
                    {
                        "period": [period],
                        "cost_type": ["investment"],
                        "sector": ["transmission"],
                        "technology": [technology],
                        "annual_cost": [total],
                        "in_objective": [True],
                    }
                )
            )
    return rows


def _asset_investment(n: pypsa.Network, period) -> list[pd.DataFrame]:
    """
    Annualized fixed costs of generators, storage and links in ``period``.

    - ``investment``: capacity built by the optimisation (above the capacity before it) at
      ``capital_cost``, i.e. annualized capex plus fixed O&M, in every period the asset is
      active; transmission links (AC/DC) as HVDC new build.
    - ``fixed O&M existing``: existing plants split off as ``"<name> existing"``, whose
      ``capital_cost`` is their fixed O&M, on the capacity kept. ``in_objective`` is false
      for those the optimisation cannot retire (a constant).

    Other existing capacity is sunk and not counted: its ``capital_cost`` (annuity and fixed
    O&M of a new plant) is not a cost of the scenario.
    """
    rows = []
    for c_name, attr, _ in COST_COMPONENTS:
        c = n.components[c_name]
        static = c.static
        if static.empty:
            continue
        active = _active_in(c, period).astype(float)
        capacity = period_capacity(static, attr, period)
        built = (capacity - pre_solve_capacity(static, attr)).clip(lower=0.0)
        segment = _segment(c_name, static.carrier)
        cost = static.capital_cost.astype(float)
        rows.append(_rows(built * cost * active, segment, period, "investment", True))
        existing = static.index.str.contains(" existing", regex=False)
        if existing.any():
            kept = capacity[existing] * cost[existing] * active[existing]
            retirable = static.loc[existing, f"{attr}_extendable"].astype(bool)
            rows.append(_rows(kept, segment, period, "fixed O&M existing", retirable))
    return rows


def _dense(n: pypsa.Network, c_name: str, attr: str, columns: pd.Index) -> pd.DataFrame:
    return n.get_switchable_as_dense(c_name, attr).reindex(columns=columns).fillna(0.0)


def _variable_costs(n: pypsa.Network) -> list[pd.DataFrame]:
    """
    Variable costs per period: dispatch at ``marginal_cost`` (fuel, VOM, emission prices
    folded into it), storage at ``marginal_cost_storage``, spill at ``spill_cost`` and
    ``marginal_cost_quadratic``, each snapshot weighted by ``snapshot_weightings.objective``
    as in the objective, so a period's sum is its annual cost.
    """
    weights = n.snapshot_weightings.objective
    multi = isinstance(n.snapshots, pd.MultiIndex)
    terms = []
    for c_name, _, series in COST_COMPONENTS:
        dispatch = n.components[c_name].dynamic.get(series)
        if dispatch is None or dispatch.empty:
            continue
        cost = _dense(n, c_name, "marginal_cost", dispatch.columns) * dispatch
        static = n.components[c_name].static
        if "marginal_cost_quadratic" in static and (static.marginal_cost_quadratic != 0).any():
            cost = cost + _dense(n, c_name, "marginal_cost_quadratic", dispatch.columns) * dispatch**2
        terms.append((c_name, cost))
    for c_name, attr, series in STORAGE_COSTS:
        static = n.components[c_name].static
        values = n.components[c_name].dynamic.get(series)
        if static.empty or attr not in static or values is None or values.empty:
            continue
        terms.append((c_name, _dense(n, c_name, attr, values.columns) * values))
    for c_name in ("Generator", "Link"):
        static = n.components[c_name].static
        if "committable" in static and static.committable.astype(bool).any():
            logger.warning(f"Unit-commitment costs of committable {c_name}s are not in the cost table.")

    rows = []
    for c_name, cost in terms:
        weighted = cost.mul(weights.reindex(cost.index), axis=0)
        by_period = weighted.groupby(level=0).sum() if multi else weighted.sum().to_frame().T
        segment = _segment(c_name, n.components[c_name].static.carrier)
        for i, period in enumerate(by_period.index if multi else [None]):
            rows.append(_rows(by_period.iloc[i], segment, period, "variable", True))
    return rows


def system_costs(n: pypsa.Network) -> pd.DataFrame:
    """
    Costs by investment period, cost type (investment, fixed O&M existing, variable), sector and technology.

    Computed from the solved network, not from PyPSA's statistics. ``annual_cost`` is the
    cost of one year of the period (USD of ``costs.dollar_year`` per year, capex
    annualized); ``undiscounted_cost`` is that over the period's ``years``;
    ``discounted_cost`` weights it by the period's ``discount_weight``, the objective
    weighting of prepare_network (``social_discount_rate``, discounted to the first
    period), so that the ``in_objective`` rows sum to the optimisation's objective (perfect
    foresight). Transmission is split into AC new build, reconductoring, DLR, SSSC and
    HVDC; under myopic foresight each period takes the columns its horizon wrote.
    """
    periods, years, weight = _cost_periods(n)
    rows = []
    for i, period in enumerate(periods):
        rows.extend(_asset_investment(n, period))
        rows.extend(_line_investment(n, period, last=i == len(periods) - 1))
    rows.extend(_variable_costs(n))
    rows = [r for r in rows if not r.empty]
    if not rows:
        return pd.DataFrame(columns=COST_INDEX + COST_COLUMNS)
    table = pd.concat(rows, ignore_index=True)
    table = table.groupby([*COST_INDEX, "in_objective"], as_index=False, dropna=False).annual_cost.sum()
    table["years"] = [years[p] for p in table.period]
    table["discount_weight"] = [weight[p] for p in table.period]
    table["undiscounted_cost"] = table.annual_cost * table.years
    table["discounted_cost"] = table.annual_cost * table.discount_weight
    return table[COST_INDEX + COST_COLUMNS].sort_values(COST_INDEX).reset_index(drop=True)


def log_cost_totals(n: pypsa.Network, costs: pd.DataFrame) -> None:
    """
    Log the discounted costs by cost type and sector, and their sum against the objective.

    The ``in_objective`` rows of a perfect-foresight solve with the iterative transmission
    expansion sum to ``n.objective``; with ``skip_iterations`` it also holds today's
    extendable lines and links at ``capital_cost``, which the table does not count. Under
    myopic foresight ``n.objective`` is the sum over the horizons, each brought to the
    table's accounting (solve_network.objective_to_cost_table), so that the rows sum to it
    either way; the horizons' records are in ``n.meta["myopic_horizons"]``.
    """
    if costs.empty:
        return
    totals = costs.groupby(["cost_type", "sector"]).discounted_cost.sum() / 1e9
    logger.info("Discounted costs [bn USD]:\n" + totals.round(3).to_string())
    total = float(costs.loc[costs.in_objective.astype(bool), "discounted_cost"].sum())
    objective = getattr(n, "objective", None)
    if objective:
        logger.info(
            f"Costs in the objective {total:,.0f} vs n.objective {objective:,.0f} "
            f"({(total - objective) / abs(objective):+.2e} relative).",
        )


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
