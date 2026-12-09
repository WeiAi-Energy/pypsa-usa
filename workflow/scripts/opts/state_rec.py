"""
State renewable and clean energy standards with REC trading between states (opt ``RPS``).

Follows the ReEDS state RPS/CES formulation (ReEDS-Model/ReEDS release 2026.09.21,
``reeds/core/setup/b_inputs.gms`` "RPS data" and ``reeds/core/setup/c_model.gms`` "RPS
CONSTRAINTS"). Its input tables, ``inputs/state_policies/*.csv``, are copied unchanged to
``repo_data/config/policy_constraints/reeds/`` (see the README there).

For every investment period and category ``c`` (``rps`` = ReEDS ``RPS_All``, ``ces`` = ``CES``)
the model gets non-negative REC variables ``R[c, i, st, ast]``, the credits (in GWh,
:data:`REC_UNIT`) that carrier ``i`` generates in state ``st`` and that count toward the
requirement of state ``ast``. A credit
is used at home (``st == ast``), traded unbundled (``rectable = 1``) or bundled with power
(``rectable = 2``):

- generation   sum_ast R[c, i, st, ast] <= m[c, i, st] * annual generation of i in st, with m the
               ReEDS ``RPSTechMult``: ``hydrofrac_policy`` for hydro, the CO2 capture rate for
               fossil CCS in the CES, else 1
- requirement  sum_{i, st} R[c, i, st, ast] >= RecPerc[c, ast] * sales(ast)
- bundled      sum_i R_bundled[c, i, st, ast] <= net annual flow from st to ast over their
               direct interfaces (lines and links)
- unbundled    unbundled imports into st <= unbundled_limit * RecPerc * end-use sales of st
- out of state all imports into st <= oosfrac * RecPerc * end-use sales of st

``RecPerc`` is ``rps_all`` for the RPS and ``max(CES, rps_all)`` for the CES (as in ReEDS, so a
state with an RPS only also needs that share of clean energy). Sales are end-use sales, i.e. the
busbar load times ``1 - distribution_loss``; states with ``recstyle = 1`` (RI, VT) count the
busbar load. A state may sell credits if it has a requirement or a ``rectable`` entry as seller.
A carrier earns credits in a state, and a state may take its credits, unless ``techs_banned_rps``
/ ``techs_banned_ces`` ban it there; RPS credits of a carrier banned by
``techs_banned_imports_rps`` cannot be imported into that state.

Departures from ReEDS:

- ReEDS also subtracts a state's REC exports in its own requirement, on top of the generation
  balance, so an exported credit counts against the seller twice; here exports only use up
  the seller's generation.
- ReEDS counts unbundled imports as all imports minus bundled imports although the two travel
  on disjoint ``rectable`` links; here unbundled imports are counted directly.
- The bundled limit uses the net annual flow; ReEDS bounds by the gross directional flow.
- ReEDS prunes ``RecTech`` of a buying state to the techs it could build there, so a state
  cannot buy e.g. geothermal credits without geothermal sites; here a state may buy the credits
  of any carrier it does not ban.
- No alternative compliance payments (the requirements are hard), no voluntary REC market, no
  Canadian imports and no distributed PV (neither is modelled), no solar/wind carve-outs (the
  ReEDS default ``GSw_StateRPS_Carveouts = 0``).

The REC variables are in GWh rather than MWh: state requirements reach 4e8 MWh, which as
right-hand sides (and as values of the REC variables) sit five orders of magnitude above the
rest of the model, in which the barrier's absolute residuals then stall. In GWh the largest is
4e5, and the REC coefficient in the generation and bundled rows is 1e3, within the range of the
snapshot weights there. Stored results are in MWh and $/MWh.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from opts._helpers import get_model_horizon

logger = logging.getLogger(__name__)

CATEGORIES = ("rps", "ces")

#: MWh per unit of a REC variable (the REC variables are in GWh, see the module docstring)
REC_UNIT = 1e3

#: RPS-eligible carriers: the ReEDS ``re`` techs that the model has (ReEDS counts H2-CT as RE).
RPS_CARRIERS = [
    "onwind",
    "offwind",
    "offwind_floating",
    "solar",
    "hydro",
    "geothermal",
    "biomass",
    "biomass-95CCS",
    "EGS",
    "hydrogen_ct",
]

#: CO2 capture rate of the fossil CCS carriers, their share of a CES credit (ReEDS
#: ``RPSTechMult = capture_rate`` for non-BECCS CCS). BECCS is renewable and earns full credit.
CCS_CAPTURE_RATE = {"CCGT-95CCS": 0.95, "CCGT-97CCS": 0.97, "coal-95CCS": 0.95, "coal-99CCS": 0.99}

#: CES-eligible carriers: ReEDS ``RPS_All`` techs plus nuclear, hydro and CCS.
CES_CARRIERS = [*RPS_CARRIERS, "nuclear", "SMR", *CCS_CAPTURE_RATE]

#: ReEDS tech names (rows of the ``techs_banned_*`` tables) that each model carrier stands for.
#: Model hydro is the existing fleet, ReEDS ``hydED``/``hydEND``; the new-build hydro classes
#: (hydD, hydSD, hydNPD, ...) and pumped hydro have no generator counterpart.
CARRIER_REEDS_TECHS = {
    "onwind": r"wind-ons_\d+",
    "offwind": r"wind-ofs_\d+",
    "offwind_floating": r"wind-ofs_\d+",
    "solar": r"upv_\d+",
    "hydro": r"hydE(N)?D",
    "geothermal": r"geohydro_allkm_\d+",
    "EGS": r"egs_(allkm|nearfield)_\d+",
    "biomass": r"biopower",
    "biomass-95CCS": r"beccs_(mod|max)",
    "hydrogen_ct": r"h2-ct",
    "nuclear": r"nuclear",
    "SMR": r"nuclear-smr",
    "CCGT-95CCS": r"gas-cc(_h_\dx1)?-ccs_mod",
    "CCGT-97CCS": r"gas-cc(_h_\dx1)?-ccs_max",
    "coal-95CCS": r"(.+_)?coal-ccs(_mod|-f\d)",
    "coal-99CCS": r"(.+_)?coal-ccs_max",
}

#: snakemake input names of the ReEDS tables
INPUT_KEYS = {
    "rps": "rps_reeds",
    "ces": "ces_reeds",
    "rectable": "rec_trade",
    "hydrofrac": "rec_hydrofrac",
    "oosfrac": "rec_oosfrac",
    "recstyle": "rec_style",
    "unbundled_rps": "rec_unbundled_rps",
    "unbundled_ces": "rec_unbundled_ces",
    "banned_rps": "rec_banned_rps",
    "banned_ces": "rec_banned_ces",
    "banned_imports_rps": "rec_banned_imports_rps",
}

_REEDS_CATEGORY = {"RPS_All": "rps", "CES": "ces"}


def read_reeds_fraction(filepath) -> pd.DataFrame:
    """Read a ReEDS ``rps_fraction.csv`` or ``ces_fraction.csv`` (long format).

    ``rps_fraction.csv`` has columns ``t,st,rps_all,rps_solar,rps_wind`` and ``ces_fraction.csv``
    ``*t,st,Value``. Returns the overall fraction as ``region, planning_horizon, pct``; the solar
    and wind carve-outs are ignored.
    """
    reeds = pd.read_csv(filepath)
    # ReEDS marks the first index column of a GAMS table with a leading '*'
    reeds.columns = reeds.columns.str.lstrip("*")

    fraction_cols = [col for col in ("rps_all", "Value") if col in reeds.columns]
    if not {"t", "st"} <= set(reeds.columns) or len(fraction_cols) != 1:
        raise ValueError(
            f"{filepath}: expected a long-format ReEDS table with columns 't', 'st' and one of "
            f"'rps_all' or 'Value', found {list(reeds.columns)}",
        )
    reeds = reeds.rename(columns={"st": "region", "t": "planning_horizon", fraction_cols[0]: "pct"})
    reeds["planning_horizon"] = reeds["planning_horizon"].astype(int)
    return reeds[["region", "planning_horizon", "pct"]].reset_index(drop=True)


@dataclass
class RecInputs:
    """The ReEDS state-policy tables; a missing table means no trade, no ban or no limit."""

    rps: pd.Series  # (year, st) -> rps_all
    ces: pd.Series  # (year, st) -> CES fraction
    rectable: pd.DataFrame | None = None  # rows: receiving state, columns: selling state
    hydrofrac: pd.DataFrame | None = None  # st x {rps, ces}
    oosfrac: pd.Series | None = None  # st -> fraction
    recstyle: pd.Series | None = None  # (st, category) -> style
    unbundled: dict = field(default_factory=dict)  # category -> st x year
    banned: dict = field(default_factory=dict)  # rps | ces | imports_rps -> {(carrier, st)}


def _banned_pairs(table: pd.DataFrame | None) -> set:
    """``(carrier, state)`` pairs banned by a ReEDS ``techs_banned_*`` table (index: tech)."""
    if table is None:
        return set()
    pairs = set()
    flags = table.apply(pd.to_numeric, errors="coerce").fillna(0) > 0
    for tech, row in flags.iterrows():
        states = row.index[row]
        for carrier, pattern in CARRIER_REEDS_TECHS.items():
            if re.fullmatch(pattern, str(tech), flags=re.IGNORECASE):
                pairs |= {(carrier, st) for st in states}
    return pairs


def read_rec_inputs(paths: dict) -> RecInputs:
    """Read the tables named by ``paths`` (keys of ``INPUT_KEYS``; missing or None = absent)."""

    def read(key, indexed=True):
        path = paths.get(key)
        if not path:
            return None
        df = pd.read_csv(path, index_col=0 if indexed else None)
        df.columns = df.columns.astype(str).str.lstrip("*")
        if indexed:
            df.index = df.index.astype(str)
        return df

    def fraction(key):
        df = read_reeds_fraction(paths[key])
        return df.set_index(["planning_horizon", "region"])["pct"]

    inputs = RecInputs(rps=fraction("rps"), ces=fraction("ces"))

    rectable = read("rectable")
    if rectable is not None:
        inputs.rectable = rectable.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    hydrofrac = read("hydrofrac")
    if hydrofrac is not None:
        inputs.hydrofrac = hydrofrac.rename(columns=_REEDS_CATEGORY)[list(CATEGORIES)].fillna(0.0)
    oosfrac = read("oosfrac")
    if oosfrac is not None:
        inputs.oosfrac = oosfrac.iloc[:, 0].astype(float)
    recstyle = read("recstyle", indexed=False)
    if recstyle is not None:
        recstyle["RPSCat"] = recstyle["RPSCat"].map(_REEDS_CATEGORY)
        inputs.recstyle = recstyle.dropna(subset=["RPSCat"]).set_index(["st", "RPSCat"])["style"].astype(int)
    for c in CATEGORIES:
        table = read(f"unbundled_{c}")
        if table is not None:
            table.columns = table.columns.astype(int)
            inputs.unbundled[c] = table.apply(pd.to_numeric, errors="coerce")
    for key in ("rps", "ces", "imports_rps"):
        inputs.banned[key] = _banned_pairs(read(f"banned_{key}"))
    return inputs


def requirement_shares(inputs: RecInputs, year: int) -> pd.DataFrame:
    """``RecPerc``: the share of sales each state must cover per category (states x {rps, ces})."""
    rps = inputs.rps.xs(year, level="planning_horizon") if year in inputs.rps.index.levels[0] else pd.Series()
    ces = inputs.ces.xs(year, level="planning_horizon") if year in inputs.ces.index.levels[0] else pd.Series()
    shares = pd.concat({"rps": rps, "ces": ces}, axis=1).fillna(0.0)
    shares["ces"] = shares[["ces", "rps"]].max(axis=1)
    return shares[(shares > 0).any(axis=1)]


def credit_multiplier(inputs: RecInputs, category: str, carrier: str, state: str) -> float:
    """ReEDS ``RPSTechMult``: the credits one MWh of ``carrier`` in ``state`` earns."""
    if carrier == "hydro":
        if inputs.hydrofrac is None:
            return 1.0
        return float(inputs.hydrofrac[category].get(state, 0.0))
    if category == "ces" and carrier in CCS_CAPTURE_RATE:
        return CCS_CAPTURE_RATE[carrier]
    return 1.0


def rec_links(inputs: RecInputs, year: int, supply: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The allowed credit flows of one year, as ReEDS ``RecMap``.

    ``supply`` is a MultiIndex ``(carrier, state)`` of the eligible carriers that have
    generators. Returns the links ``category, carrier, st, ast, kind, mult`` (kind ``home``,
    ``unbundled`` or ``bundled``; ``mult`` the seller's credits per MWh) and the requirement
    shares (``requirement_shares``).
    """
    shares = requirement_shares(inputs, year)
    # sorted: iterating a set of strings follows the per-process hash seed, which would order
    # the REC variables (and so the model's labels) differently in every run
    states = sorted(set(supply.get_level_values(1)) | set(shares.index))
    rectable = inputs.rectable if inputs.rectable is not None else pd.DataFrame(dtype=int)

    def trade(seller, buyer):
        if buyer in rectable.index and seller in rectable.columns:
            return int(rectable.at[buyer, seller])
        return 0

    sellers = set(rectable.columns[(rectable > 0).any(axis=0)]) if not rectable.empty else set()
    rows = []
    for c, eligible in (("rps", RPS_CARRIERS), ("ces", CES_CARRIERS)):
        banned = inputs.banned.get(c, set())
        rec_states = {st for st in states if shares[c].get(st, 0) > 0} | sellers

        def rec_tech(carrier, st, banned=banned, eligible=eligible, rec_states=rec_states):
            return carrier in eligible and st in rec_states and (carrier, st) not in banned

        buyers = [st for st in states if shares[c].get(st, 0) > 0]
        for carrier, st in supply:
            if not rec_tech(carrier, st):
                continue
            mult = credit_multiplier(inputs, c, carrier, st)
            if mult <= 0:
                continue
            for ast in buyers:
                if not rec_tech(carrier, ast):
                    continue
                if ast == st:
                    kind = "home"
                else:
                    kind = {1: "unbundled", 2: "bundled"}.get(trade(st, ast))
                    if kind is None:
                        continue
                    if c == "rps" and (carrier, ast) in inputs.banned.get("imports_rps", set()):
                        continue
                rows.append((c, carrier, st, ast, kind, mult))
    links = pd.DataFrame(rows, columns=["category", "carrier", "st", "ast", "kind", "mult"])
    return links, shares


def unbundled_limit(inputs: RecInputs, category: str, state: str, year: int) -> float | None:
    """Share of the requirement unbundled imports may cover, None without a limit.

    As in ReEDS, a state listed in the table is limited in every year; a blank year is 0.
    """
    table = inputs.unbundled.get(category)
    if table is None or state not in table.index or not (table.loc[state].fillna(0) > 0).any():
        return None
    value = table.loc[state].get(year, np.nan)
    return 0.0 if pd.isna(value) else float(value)


def _time_weights(var: xr.DataArray, weights: pd.Series) -> tuple[str, xr.DataArray]:
    """The time dimension of a period slice of a model variable and its snapshot weights."""
    (tdim,) = [d for d in var.dims if d != "name"]
    values = weights.reindex(var.coords[tdim].to_index()).to_numpy()
    return tdim, xr.DataArray(values, coords={tdim: var.coords[tdim].values}, dims=tdim)


def _annual(n: pypsa.Network, var_name: str, names: pd.Index, period: int):
    """Annual energy (snapshot-weighted sum) of a model variable, per component name."""
    var = n.model[var_name].sel(period=period, name=names)
    tdim, w = _time_weights(var, n.snapshot_weightings.generators.loc[period])
    return (var * w).sum(tdim)


def add_state_rec_constraints(n: pypsa.Network, inputs: RecInputs, distribution_loss: float = 0.0) -> None:
    """Add the state RPS/CES requirements with REC trading (module docstring) to ``n.model``."""
    m = n.model
    state = n.buses.reeds_state
    ac_buses = n.buses.index[n.buses.carrier == "AC"]

    gens = n.generators.assign(state=n.generators.bus.map(state))
    gens = gens[gens.carrier.isin(CES_CARRIERS) & gens.state.notna()]

    loads = n.loads[n.loads.bus.isin(ac_buses)]
    load_state = loads.bus.map(state)
    load_p = n.get_switchable_as_dense("Load", "p_set")[loads.index]

    branches = []
    for comp, var_name in (("lines", "Line-s"), ("links", "Link-p")):
        df = n.components[comp].static
        if df.empty:
            continue
        s0, s1 = df.bus0.map(state), df.bus1.map(state)
        ac = df.bus0.isin(ac_buses) & df.bus1.isin(ac_buses)
        cross = df.index[ac & s0.notna() & s1.notna() & (s0 != s1)]
        branches.append((var_name, pd.DataFrame({"s0": s0[cross], "s1": s1[cross]})))

    # the periods of the model (one per horizon under myopic foresight), not of the network
    for period in get_model_horizon(m):
        period = int(period)
        weights = n.snapshot_weightings.generators.loc[period]
        busbar = load_p.loc[period].mul(weights, axis=0).sum().groupby(load_state).sum()
        end_use = busbar * (1.0 - distribution_loss)

        supply = pd.MultiIndex.from_frame(gens[["carrier", "state"]].drop_duplicates())
        links, shares = rec_links(inputs, period, supply)
        shares = shares[shares.index.isin(busbar.index)]
        links = links[links.ast.isin(shares.index)]

        # bundled credits need a direct interface between seller and buyer
        flows = {}
        for var_name, df in branches:
            for (s0, s1), group in df.groupby(["s0", "s1"]):
                flows.setdefault((s0, s1), []).append((var_name, group.index, 1.0))
                flows.setdefault((s1, s0), []).append((var_name, group.index, -1.0))
        bundled = links.kind == "bundled"
        links = links[~bundled | pd.Series(list(zip(links.st, links.ast)), index=links.index).isin(flows)]

        for c in CATEGORIES:
            lc = links[links.category == c].reset_index(drop=True)
            share = shares[c][shares[c] > 0]
            if share.empty:
                continue
            ids = pd.Index(lc.carrier + "|" + lc.st + "|" + lc.ast + "|" + lc.kind, name="rec")
            recs = m.add_variables(lower=0, coords=[ids], name=f"StateREC-{c}-{period}")

            # generation balance per seller and carrier
            source = (lc.carrier + "|" + lc.st).to_numpy()
            sold = recs.to_linexpr().groupby(xr.DataArray(source, coords={"rec": ids}, dims="rec", name="source")).sum()
            sold_sources = pd.Index(sold.coords["source"].values)
            g = gens[(gens.carrier + "|" + gens.state).isin(sold_sources)]
            gen_key = xr.DataArray(
                (g.carrier + "|" + g.state).to_numpy(), coords={"name": g.index}, dims="name", name="source"
            )
            generation = _annual(n, "Generator-p", g.index, period).groupby(gen_key).sum()
            mult = lc["mult"].groupby(source).first().reindex(sold_sources)
            mult = xr.DataArray(mult.to_numpy(), coords={"source": sold_sources}, dims="source")
            m.add_constraints(
                generation.sel(source=sold_sources) * mult - REC_UNIT * sold >= 0,
                name=f"StateREC-{c}_{period}_generation",
            )

            total = 0.0
            for ast, pct in share.items():
                into = lc.index[lc.ast == ast]
                style = inputs.recstyle.get((ast, c), 0) if inputs.recstyle is not None else 0
                if style not in (0, 1):
                    raise NotImplementedError(f"recstyle {style} ({ast}, {c}) is not supported")
                base = busbar[ast] if style == 1 else end_use[ast]
                required = pct * base
                total += required
                if into.empty:
                    logger.warning(f"{c.upper()} of {ast} in {period} skipped: no carrier can earn its credits.")
                    continue
                m.add_constraints(
                    recs.sel(rec=ids[into]).sum() >= required / REC_UNIT,
                    name=f"GlobalConstraint-{ast}_{period}_{c}_limit",
                )

                imported = lc.index[(lc.ast == ast) & (lc.st != ast)]
                limit = unbundled_limit(inputs, c, ast, period)
                unbundled_in = lc.index[(lc.ast == ast) & (lc.kind == "unbundled")]
                if limit is not None and not unbundled_in.empty:
                    m.add_constraints(
                        recs.sel(rec=ids[unbundled_in]).sum() <= limit * pct * end_use[ast] / REC_UNIT,
                        name=f"StateREC-{ast}_{period}_{c}_unbundled",
                    )
                oos = inputs.oosfrac.get(ast) if inputs.oosfrac is not None else None
                if oos is not None and not imported.empty:
                    m.add_constraints(
                        recs.sel(rec=ids[imported]).sum() <= oos * pct * end_use[ast] / REC_UNIT,
                        name=f"StateREC-{ast}_{period}_{c}_oos",
                    )

            for (st, ast), group in lc[lc.kind == "bundled"].groupby(["st", "ast"]):
                lhs = REC_UNIT * recs.sel(rec=ids[group.index]).sum()
                for var_name, names, sign in flows[(st, ast)]:
                    lhs = lhs - sign * _annual(n, var_name, names, period).sum()
                m.add_constraints(lhs <= 0, name=f"StateREC-{st}_{ast}_{period}_{c}_bundled")

            logger.info(
                f"State {c.upper()} {period}: {len(share)} states require {total / 1e6:.1f} TWh; "
                f"{len(lc)} credit links ({(lc.kind == 'home').sum()} home, "
                f"{(lc.kind == 'unbundled').sum()} unbundled, {(lc.kind == 'bundled').sum()} bundled).",
            )


#: ``n.meta`` key of the solved REC use and REC prices (see :func:`store_state_rec_results`)
STATE_REC_META_KEY = "state_rec"

#: REC use below this many MWh per credit link is not stored
MIN_STORED_MWH = 1.0

TRADE_COLUMNS = ["category", "period", "carrier", "seller", "buyer", "kind", "mwh"]
PRICE_COLUMNS = ["category", "period", "state", "price"]

_REC_VARIABLE = re.compile(r"StateREC-(?P<category>\w+)-(?P<period>\d+)")
_REC_REQUIREMENT = re.compile(r"GlobalConstraint-(?P<state>\w+)_(?P<period>\d+)_(?P<category>rps|ces)_limit")


def _solved_rec_tables(n: pypsa.Network) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The REC use and REC prices of the last solve in ``n.model`` (columns as stored)."""
    m = n.model
    trades = []
    for name in m.variables:
        match = _REC_VARIABLE.fullmatch(name)
        if match is None:
            continue
        mwh = m.variables[name].solution.to_pandas() * REC_UNIT
        mwh = mwh[mwh >= MIN_STORED_MWH]
        parts = mwh.index.str.split("|", expand=True).to_frame(index=False)
        parts.columns = ["carrier", "seller", "buyer", "kind"]
        trades.append(
            parts.assign(category=match["category"], period=int(match["period"]), mwh=mwh.to_numpy()),
        )

    prices = []
    weights = n.investment_period_weightings.objective
    for name in m.constraints:
        match = _REC_REQUIREMENT.fullmatch(name)
        if match is None:
            continue
        period = int(match["period"])
        dual = m.constraints[name].dual
        # per GWh of credits (REC_UNIT) in the model
        dual = float(dual.item()) / REC_UNIT if dual is not None else np.nan
        # like marginal_price: per MWh of the period's annual energy, not discounted
        weight = float(weights.get(period, 1.0)) if n._multi_invest else 1.0
        prices.append((match["category"], period, match["state"], dual / weight))

    trades = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=TRADE_COLUMNS)
    return trades[TRADE_COLUMNS], pd.DataFrame(prices, columns=PRICE_COLUMNS)


def _rescale_requirement_mu(n: pypsa.Network) -> None:
    """Put the requirement duals that pypsa copied to ``n.global_constraints.mu`` in $/MWh.

    With ``assign_all_duals`` pypsa gives every ``GlobalConstraint-<name>`` model constraint a
    ``<name>`` row whose ``mu`` is the raw dual, here per GWh of credits (:data:`REC_UNIT`).
    Set from the model's dual, not divided in place, so that a second call changes nothing;
    only the requirements of the model just solved are touched (myopic keeps earlier rows).
    The value is written as pypsa writes it (the dual's 0-d DataArray), so that it takes
    the same form in the column: an object column holding DataArrays and floats together
    cannot be exported to netCDF.
    """
    glcs = n.global_constraints
    for name in n.model.constraints:
        if _REC_REQUIREMENT.fullmatch(name) is None:
            continue
        row = name.split("-", 1)[1]
        dual = n.model.constraints[name].dual
        if row in glcs.index and dual is not None:
            glcs.loc[row, "mu"] = dual / REC_UNIT


def store_state_rec_results(n: pypsa.Network) -> None:
    """
    Store the REC use and REC prices of the last solve in ``n.meta[STATE_REC_META_KEY]``.

    ``trades`` has one row per credit link used for at least ``MIN_STORED_MWH``: the MWh of
    credits of ``carrier`` generated in ``seller`` and counted toward ``buyer``'s requirement,
    with ``kind`` home, unbundled or bundled. ``prices`` has each state's REC price in $/MWh,
    the dual of its requirement divided by the investment period's objective weight, so it is
    comparable with ``marginal_price``. Rows of the periods just solved replace stored rows of
    the same periods, so a myopic solve keeps every horizon. Without state REC constraints in
    the model nothing is stored.
    """
    _rescale_requirement_mu(n)
    trades, prices = _solved_rec_tables(n)
    if trades.empty and prices.empty:
        return
    solved = set(trades.period) | set(prices.period)
    old_trades, old_prices = state_rec_results(n)
    trades = pd.concat([old_trades[~old_trades.period.isin(solved)], trades], ignore_index=True)
    prices = pd.concat([old_prices[~old_prices.period.isin(solved)], prices], ignore_index=True)
    # JSON-serialisable, as n.meta is exported as a JSON attribute
    n.meta[STATE_REC_META_KEY] = {
        "trades": trades.to_dict(orient="split", index=False),
        "prices": prices.to_dict(orient="split", index=False),
    }
    for period in sorted(solved):
        t = trades[(trades.period == period) & (trades.seller != trades.buyer)]
        logger.info(
            f"State REC {period}: {t.mwh.sum() / 1e6:.2f} TWh traded between states "
            f"({len(t)} links), stored in n.meta['{STATE_REC_META_KEY}'].",
        )


def state_rec_results(n: pypsa.Network) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The REC use and REC prices stored by :func:`store_state_rec_results` (empty if none)."""
    stored = n.meta.get(STATE_REC_META_KEY) or {}
    tables = []
    for key, columns in (("trades", TRADE_COLUMNS), ("prices", PRICE_COLUMNS)):
        table = stored.get(key)
        df = pd.DataFrame(table["data"], columns=table["columns"]) if table else pd.DataFrame(columns=columns)
        tables.append(df.astype({"period": int}))
    return tables[0], tables[1]
