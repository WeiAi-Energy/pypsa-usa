"""
Prepare PyPSA network for solving according to :ref:`opts` and :ref:`ll`, such
as.

- adding an annual **limit** of carbon-dioxide emissions,
- adding an exogenous **price** per tonne emissions of carbon-dioxide (or other kinds),
- setting an **N-1 security margin** factor for transmission line capacities,
- specifying an expansion limit on the **cost** of transmission expansion,
- specifying an expansion limit on the **volume** of transmission expansion,
- letting the optimisation build **SSSCs** (static synchronous series compensators)
  on AC lines (``lines: sssc``, needs pypsa-bill), and
- reducing the **temporal** resolution by averaging over multiple hours
  or segmenting time series into chunks of varying lengths using ``tsam``.
"""

import logging
import re

import numpy as np
import pandas as pd
import pypsa
from _helpers import (
    calculate_annuity,
    configure_logging,
    is_transport_model,
    load_costs,
    log_network_schema,
    set_scenario_config,
    update_config_from_wildcards,
)
from constants import HOURS_PER_YEAR, PLANNED_LINE_COL
from opts.bidirectional_link import bidirectional_pairs
from opts.transmission import NO_EXPANSION_TYPE
from select_representative_periods import (
    META_KEY,
    UPSTREAM_META_KEY,
    apply_representative_periods,
    representative_periods_enabled,
)

idx = pd.IndexSlice

logger = logging.getLogger(__name__)


def get_social_discount(t, r=0.01):
    """
    Calculate for a given time t and social discount rate r [per unit] the
    social discount.
    """
    return 1 / (1 + r) ** t


def get_investment_weighting(time_weighting, r=0.01):
    """
    Define cost weighting.

    Returns cost weightings depending on the the time_weighting
    (pd.Series) and the social discountrate r
    """
    end = time_weighting.cumsum()
    start = time_weighting.cumsum().shift().fillna(0)
    return pd.concat([start, end], axis=1).apply(
        lambda x: sum(get_social_discount(t, r) for t in range(int(x.iloc[0]), int(x.iloc[1]))),
        axis=1,
    )


def add_co2limit(n, co2limit, num_years=1.0):
    n.add(
        "GlobalConstraint",
        "CO2Limit",
        carrier_attribute="co2_emissions",
        sense="<=",
        constant=co2limit * num_years,
    )


def add_gaslimit(n, gaslimit, num_years=1.0):
    sel = n.carriers.index.intersection(["OCGT", "CCGT", "CHP"])
    n.carriers.loc[sel, "gas_usage"] = 1.0

    n.add(
        "GlobalConstraint",
        "GasLimit",
        carrier_attribute="gas_usage",
        sense="<=",
        constant=gaslimit * num_years,
    )


def add_emission_prices(n, emission_prices={"co2": 0.0}, exclude_co2=False):
    if exclude_co2:
        emission_prices.pop("co2")
    ep = (pd.Series(emission_prices).rename(lambda x: x + "_emissions") * n.carriers.filter(like="_emissions")).sum(
        axis=1,
    )
    gen_ep = n.generators.carrier.map(ep) / n.generators.efficiency
    n.generators["marginal_cost"] += gen_ep
    n.generators_t["marginal_cost"] += gen_ep[n.generators_t["marginal_cost"].columns]
    su_ep = n.storage_units.carrier.map(ep) / n.storage_units.efficiency_dispatch
    n.storage_units["marginal_cost"] += su_ep


def set_line_s_max_pu(n, transport_model, n1_derate=0.7):
    """Set the static line ``s_max_pu`` to the N-1 derate (``lines.N1_derate``)."""
    if not transport_model:
        logger.info(f"N-1 security margin of lines set to {n1_derate}")
        n.lines["s_max_pu"] = n1_derate


def mean_over_snapshot_hours(hourly: pd.DataFrame, n) -> pd.DataFrame:
    """
    Mean of each column of ``hourly`` over the hours each snapshot of ``n`` stands for.

    ``hourly`` runs over the weather year; a snapshot covers ``snapshot_weightings.stores``
    hours from its timestep, relabelled to the weather year. On hourly snapshots this is
    the value of the hour; after ``Nh`` averaging (and representative periods) it is what
    averaging the hourly values with :func:`average_every_nhours` gives.
    """
    weather_year = hourly.index[0].year
    timesteps = n.snapshots.get_level_values("timestep")
    start = pd.DatetimeIndex([t.replace(year=weather_year) for t in timesteps])
    first = hourly.index.get_indexer(start)
    if (first < 0).any():
        raise ValueError(
            f"The hourly table does not cover snapshot {start[first < 0][0]} of weather year {weather_year}."
        )
    hours = np.maximum(np.rint(n.snapshot_weightings.stores.to_numpy()).astype(int), 1)
    hours = np.minimum(hours, len(hourly) - first)
    values = hourly.to_numpy(dtype=float)
    mean = np.empty((len(first), values.shape[1]))
    for h in np.unique(hours):
        rows = np.flatnonzero(hours == h)
        mean[rows] = values[first[rows]] if h == 1 else values[first[rows][:, None] + np.arange(h)].mean(axis=1)
    return pd.DataFrame(mean, index=n.snapshots, columns=hourly.columns)


def apply_dynamic_line_rating(n, fn):
    """
    Scale branch ratings by hourly relative line ratings read from ``fn``.

    ``fn`` (.parquet or .csv) holds one column per model Line or AC Link and one row
    per hour of the weather year (365-day calendar), as written by rule
    ``build_dynamic_line_rating`` from the dynamic (``dlr``) or static (``slr``)
    ratings. Each snapshot takes the mean rating of the hours it stands for
    (:func:`mean_over_snapshot_hours`), so the ratings can be applied before or
    after ``Nh`` averaging and representative periods alike.
    The rating multiplies the static rating independently of the N-1 derate: lines
    get ``s_max_pu_t = N1_derate * rating`` (``s_max_pu`` as ``set_line_s_max_pu``
    left it), AC links ``p_max_pu_t = p_max_pu * rating``.
    """
    rating = pd.read_parquet(fn) if str(fn).endswith(".parquet") else pd.read_csv(fn, index_col=0)
    rating.index = pd.DatetimeIndex(rating.index)
    rating.columns = rating.columns.astype(str)

    weather_year = rating.index[0].year
    try:
        rating = mean_over_snapshot_hours(rating, n)
    except ValueError as err:
        raise ValueError(f"{fn} does not cover every snapshot of weather year {weather_year}.") from err

    applied = 0
    for static, dynamic, attr, names in [
        (n.lines, n.lines_t, "s_max_pu", n.lines.index),
        (n.links, n.links_t, "p_max_pu", n.links.index[n.links.carrier == "AC"]),
    ]:
        cols = rating.columns.intersection(names.astype(str))
        if cols.empty:
            continue
        if len(cols) < len(names):
            logger.warning(f"{len(names) - len(cols)} of {len(names)} branches have no dynamic rating in {fn}.")
        scaled = rating[cols].mul(static.loc[cols, attr], axis=1)
        dynamic[attr] = pd.concat([dynamic[attr].drop(columns=cols, errors="ignore"), scaled], axis=1)
        applied += len(cols)
    if not applied:
        raise ValueError(f"No column of {fn} names a Line or AC Link of this network.")
    logger.info(
        f"Line rating from {fn} (weather year {weather_year}) applied to {applied} branches; "
        f"mean relative rating {rating.to_numpy().mean():.3f}."
    )


LL_PERIOD_PATTERN = re.compile(r"(\d{4})([vc])([0-9.]+|opt)")


def parse_ll_by_period(ll: str) -> dict[int, tuple[str, str]] | None:
    """
    Read a per-period ll wildcard such as ``2040v1.1+2050v1.2``.

    Returns ``{period: (ll_type, factor)}``, or None for a single limit such as ``v1.1``.
    """
    if not ll[:1].isdigit():
        return None
    limits = {}
    for part in ll.split("+"):
        match = LL_PERIOD_PATTERN.fullmatch(part)
        if match is None:
            raise ValueError(f"Cannot read per-period transmission limit {part!r} in ll wildcard {ll!r}.")
        limits[int(match[1])] = (match[2], match[3])
    return limits


def halve_paired_link_length(n):
    """
    Give each link of a ``_fwd``/``_rev`` pair of AC/DC links half the corridor's length.

    A pair is one corridor (an HVDC line, or an interface of the transport model) with a
    link per direction; both links carry the corridor's length and expand together (the
    bidirectional link constraint). Their capital cost is already split in half, so the
    cost (``c``) limit counts the corridor once; halving the length does the same for the
    volume (``v``) limit and its reference. Call after the link costs and efficiencies,
    which use the full length, are set, and before the transmission limits.
    """
    if n.links.empty:
        return
    pairs = bidirectional_pairs(n.links.index[n.links.carrier.isin(["AC", "DC"])])
    paired = pd.Index([*pairs, *pairs.values()])
    if paired.empty:
        return
    n.links.loc[paired, "length"] /= 2
    logger.info(f"Halved the length of {len(paired)} links in {len(pairs)} '_fwd'/'_rev' pairs.")


def _transmission_reference(n, ll_type):
    """
    The length- (``v``) or cost- (``c``) weighted capacity of AC lines and AC/DC links in the network.

    With ``model_topology.planned_transmission`` this is the grid of the first investment
    period: it holds the planned lines built by 2030 (``s_nom_planned``) at full capacity,
    and candidate DC links at zero.
    """
    col = "capital_cost" if ll_type == "c" else "length"
    links = n.links[n.links.carrier.isin(["AC", "DC"])] if not n.links.empty else n.links
    planned = n.lines.get(PLANNED_LINE_COL, pd.Series(0.0, index=n.lines.index)).fillna(0.0) @ n.lines[col]
    if planned:
        logger.info(f"The transmission reference includes {planned:.4g} of planned lines (built by 2030).")
    return n.lines.s_nom @ n.lines[col] + links.p_nom @ links[col]


def _transmission_limit(n, ll_type, factor):
    """The ll limit: ``factor`` times the reference volume."""
    return round(float(factor) * _transmission_reference(n, ll_type), 2)


def _make_transmission_extendable(n):
    """Let AC lines and AC/DC links expand from today's capacity; all are non-extendable before this."""
    n.lines["s_nom_min"] = n.lines.s_nom
    n.lines["s_nom_extendable"] = True
    if n.links.empty:
        return
    links = n.links.carrier.isin(["AC", "DC"])
    n.links.loc[links, "p_nom_min"] = n.links.loc[links, "p_nom"]
    n.links.loc[links, "p_nom_extendable"] = True


def _limit_per_period(n):
    """Replace the single lv/lc limit of set_transmission_limit by the same limit in every investment period."""
    glcs = n.global_constraints
    single = glcs.index[glcs.type.isin(["transmission_volume_expansion_limit", "transmission_expansion_cost_limit"])]
    if single.empty:
        return
    if n.investment_periods.empty:
        raise ValueError("A transmission limit with fixed branches needs investment periods.")
    for name in single:
        glc = glcs.loc[name]
        for period in n.investment_periods:
            n.add(
                "GlobalConstraint",
                f"{name}_{period}",
                type=f"{glc.type}_per_period",
                investment_period=period,
                sense=glc.sense,
                constant=glc.constant,
                carrier_attribute=glc.carrier_attribute,
            )
    n.remove("GlobalConstraint", single)


def fix_inter_trans_grp_transmission(n):
    """
    Build no new circuits between two ReEDS transmission groups.

    Run after the ll wildcard made transmission extendable and after set_line_nom_max, which
    would overwrite the cap. AC lines between two groups stay extendable with
    ``s_nom_max = s_nom``: no new circuits, while reconductoring (attach_line_upgrades adds
    the uprate on top of ``s_nom_max``), DLR and SSSCs stay available. AC/DC links between two
    groups have no such upgrades and are fixed at today's capacity. All of them stay in the ll
    reference, so the lv/lc limit is still relative to all of today's transmission. PyPSA's
    single lv/lc limit counts only extendable branches against that constant, so with fixed
    links it becomes a per-period limit (``opts.transmission``), which counts them too.
    """
    if "trans_grp" not in n.buses or n.buses.trans_grp.isna().any():
        missing = n.buses.index[n.buses.trans_grp.isna()] if "trans_grp" in n.buses else n.buses.index
        raise ValueError(
            f"lines.expand_across_trans_grp: false needs a trans_grp on every bus; {len(missing)} buses "
            f"have none (e.g. {list(missing[:5])})."
        )
    grp = n.buses.trans_grp

    def crossing(c):
        return grp.reindex(c.bus0).to_numpy() != grp.reindex(c.bus1).to_numpy()

    lines = n.lines.index[crossing(n.lines) & n.lines.s_nom_extendable.astype(bool)]
    n.lines.loc[lines, "s_nom_max"] = n.lines.loc[lines, "s_nom"]
    links = n.links[n.links.carrier.isin(["AC", "DC"]) & n.links.p_nom_extendable.astype(bool)]
    links = links.index[crossing(links)]
    n.links.loc[links, "p_nom_extendable"] = False
    if len(links):
        _limit_per_period(n)
    logger.info(
        f"No new circuits between transmission groups (lines.expand_across_trans_grp: false): "
        f"{len(lines)} AC lines capped at today's capacity (reconductoring, DLR and SSSCs stay "
        f"available) and {len(links)} AC/DC links fixed."
    )


def apply_transmission_limit(n, ll: str):
    """
    Set the transmission limits of the ll wildcard.

    With several investment periods every ll, per-period or single, gets a limit per
    period, so that lines expand period by period; a single ll applies to all of them.
    """
    limits = parse_ll_by_period(ll)
    if limits is None and len(n.investment_periods) > 1:
        limits = {int(n.investment_periods[0]): (ll[0], ll[1:])}
    if limits is None:
        return set_transmission_limit(n, ll[0], ll[1:])
    return set_transmission_limit_by_period(n, limits)


def set_transmission_limit_by_period(n, limits):
    """
    Set one transmission limit per investment period.

    Used for a per-period ll wildcard, and for a single ll (e.g. ``v1.1``) on a network
    with several investment periods, which then applies to every period. Each limit caps the length- or cost-weighted capacity installed by that period,
    relative to today's. A period without its own entry takes the latest earlier one.
    The limits are stored as GlobalConstraints of type ``transmission_*_limit_per_period``
    (PyPSA ignores these types) and built in solve_network, which gives every line a
    capacity per period so that a limit binds only on what is built by its period.

    Periods before the first entry get no expansion: a GlobalConstraint of type
    NO_EXPANSION_TYPE, which solve_network builds as one bound per branch (no new
    circuits; reconductoring still allowed) rather than a length-weighted sum with the
    whole grid's MW*km (~5e8) on its right-hand side.
    """
    periods = list(n.investment_periods)
    unknown = sorted(set(limits) - set(periods))
    if unknown:
        raise ValueError(f"ll names years {unknown} that are not planning horizons {periods}.")

    first = min(limits)
    before = [period for period in periods if period < first]
    by_period = {}
    limit = limits[first]
    for period in periods:
        if period >= first:
            limit = limits.get(period, limit)
            by_period[period] = limit
    logger.info(f"Setting transmission limits per period: {by_period}; no expansion in {before}")

    if any(factor == "opt" or float(factor) > 1.0 for _, factor in by_period.values()):
        _make_transmission_extendable(n)
    else:
        logger.info("No period allows transmission expansion; lines and links stay fixed.")
        return n

    for period in before:
        n.add(
            "GlobalConstraint",
            f"no_expansion_{period}",
            type=NO_EXPANSION_TYPE,
            investment_period=period,
            sense="<=",
            constant=0.0,
            carrier_attribute="AC, DC",
        )
    # an `opt` period gets an infinite limit, so solve_network still builds its capacity
    for period, (ll_type, factor) in by_period.items():
        con_type = "expansion_cost" if ll_type == "c" else "volume_expansion"
        constant = np.inf if factor == "opt" else _transmission_limit(n, ll_type, factor)
        n.add(
            "GlobalConstraint",
            f"l{ll_type}_limit_{period}",
            type=f"transmission_{con_type}_limit_per_period",
            investment_period=period,
            sense="<=",
            constant=constant,
            carrier_attribute="AC, DC",
        )
    return n


def set_transmission_limit(n, ll_type, factor):
    """
    Set transmission limits according to ll wildcard.

    For transport models we track expandable AC links via their carrier
    initially, then re-name them to AC. We don't set expandability
    earlier in the model to avoid rebuilding the network multiple times
    from earlier stages when testing sensitivities to the transmission
    limits wildcards.
    """
    logger.info(f"Setting transmission limit for {ll_type} to {factor}")

    if factor == "opt" or float(factor) > 1.0:
        # if opt allows expansion set respective lines/links to extendable
        # all links prior to this point have extendable set to false
        _make_transmission_extendable(n)
    if factor != "opt":
        con_type = "expansion_cost" if ll_type == "c" else "volume_expansion"
        rhs = _transmission_limit(n, ll_type, factor)
        n.add(
            "GlobalConstraint",
            f"l{ll_type}_limit",
            type=f"transmission_{con_type}_limit",
            sense="<=",
            constant=rhs,
            carrier_attribute="AC, DC",
        )

    return n


def average_every_nhours(n, offset):
    logger.info(f"Resampling the network to {offset}")
    m = n.copy(snapshots=[])

    def resample_multi_index(df, offset, func):
        sw = []
        for year in df.index.levels[0]:
            sw_ = df.loc[year].resample(offset).apply(func)
            sns = sw_.index
            sns = sns[~((sns.month == 2) & (sns.day == 29))]
            sw_ = sw_.loc[sns]
            sw.append(sw_)
        snapshot_weightings = pd.concat(sw)
        snapshot_weightings.index = pd.MultiIndex.from_arrays(
            [snapshot_weightings.index.year, snapshot_weightings.index],
            names=["period", "timestep"],
        )
        return snapshot_weightings

    snapshot_weightings = resample_multi_index(n.snapshot_weightings, offset, "sum")
    m.set_snapshots(snapshot_weightings.index)
    m.snapshot_weightings = snapshot_weightings
    m.investment_periods = n.investment_periods

    for c in n.components:
        pnl = getattr(m, c.list_name + "_t")
        for k, df in c.dynamic.items():
            if not df.empty:
                pnl[k] = resample_multi_index(df, offset, "mean")

    rescale_uc_attrs_to_resolution(m, offset)
    return m


def _hours_per_snapshot(offset: str) -> int:
    """Number of hours collapsed into one snapshot by an ``Nh`` resample offset."""
    match = re.fullmatch(r"(\d*)h", offset.strip().lower())
    if not match:
        raise ValueError(f"Cannot read an hourly step out of resample offset {offset!r}")
    return int(match.group(1) or 1)


def rescale_uc_attrs_to_resolution(n, offset: str) -> None:
    """
    Convert the unit-commitment attributes from hourly to snapshot units.

    ``build_powerplants`` writes ``min_up_time`` / ``min_down_time`` in HOURS and
    ``ramp_limit_up`` / ``ramp_limit_down`` per-unit per HOUR, because that is how
    WECC ADS reports them. PyPSA instead reads ``min_up_time`` / ``min_down_time``
    in SNAPSHOTS and the ramp limits per SNAPSHOT. At native hourly resolution the
    two coincide, but under an ``Nh`` option (California runs ``REM-3h``) they
    diverge by exactly N: a 6 h minimum up time would be enforced as 18 h, and a
    50 %/h ramp would be enforced as 50 % per 3 h.

    The ramp limits of every generator are rescaled, since PyPSA enforces them with or
    without unit commitment; the minimum up and down times only matter for committable
    generators.
    """
    nhours = _hours_per_snapshot(offset)
    if nhours == 1:
        return
    gens = n.generators

    for col in ("ramp_limit_up", "ramp_limit_down"):
        if col not in gens:
            continue
        per_hour = pd.to_numeric(gens[col], errors="coerce")
        n.generators[col] = (per_hour * nhours).clip(upper=1.0)

    com = gens.index[gens.committable.fillna(False).astype(bool)] if "committable" in gens else gens.index[:0]
    for col in ("min_up_time", "min_down_time"):
        if col not in gens or com.empty:
            continue
        hours = pd.to_numeric(gens.loc[com, col], errors="coerce").fillna(0.0)
        # Round up: a 2 h minimum up time still blocks the whole 3 h snapshot.
        n.generators.loc[com, col] = np.ceil(hours / nhours).astype(int)

    logger.info(
        "Rescaled the ramp limits of all generators and the minimum up/down times of %d committable "
        "generators from hourly to %d-hour snapshots.",
        len(com),
        nhours,
    )


def aggregate_snapshots(n, offset: str | None, rep_cfg: dict | None):
    """
    ``Nh`` averaging (``offset``), then the representative periods of ``rep_cfg``.

    Returns the reduced network (a new object when ``offset`` is set) and the
    representative-period metadata (None without representative periods), for
    ``n.meta[META_KEY]``. ``add_extra_components`` calls it on its output (see
    ``select_representative_periods.upstream_temporal_aggregation``), ``prepare_network``
    on a network that comes without it.
    """
    if offset:
        # pandas 3 only accepts the lowercase 'h' offset alias
        n = average_every_nhours(n, offset.lower())
    representative_meta = None
    if representative_periods_enabled(rep_cfg):
        representative_meta = apply_representative_periods(n, rep_cfg)
    return n, representative_meta


def check_upstream_aggregation(upstream: dict, time_resolution, rep_cfg: dict | None) -> None:
    """Refuse a network ``add_extra_components`` aggregated differently from what this ``prepare_network`` asks."""
    wanted = {
        "offset": time_resolution.lower() if isinstance(time_resolution, str) and time_resolution else None,
        "representative": dict(rep_cfg) if representative_periods_enabled(rep_cfg) else None,
    }
    done = {"offset": upstream.get("offset") or None, "representative": upstream.get("representative") or None}
    if wanted != done:
        raise ValueError(
            f"add_extra_components aggregated the snapshots as {done}, but prepare_network asks for {wanted}. "
            "The config of both must agree (select_representative_periods.upstream_temporal_aggregation); "
            "rebuild the _ec network.",
        )


def drop_small_generators(n, threshold: float) -> pd.Index:
    """
    Remove the generators with a fixed capacity, or an extendable capacity limit, below ``threshold`` MW.

    Fixed generators by ``p_nom`` (including the existing fleet ``add_extra_components``
    splits off a renewable site, which can be a fraction of a MW), extendable ones by a
    finite ``p_nom_max`` (e.g. a retirement candidate of the existing fleet, a site whose
    potential is that small); candidates without a finite limit stay. Each adds columns and
    tiny bounds to every model for a negligible share of the capacity
    (``electricity.min_unit_capacity``, 0 keeps all). Returns the removed generators.
    """
    if not threshold:
        return pd.Index([])
    g = n.generators
    ext = g.p_nom_extendable.astype(bool)
    capacity = g.p_nom.where(~ext, g.p_nom_max)
    small = g.index[capacity < threshold]
    if small.empty:
        return small
    removed = (
        pd.DataFrame({"carrier": g.loc[small, "carrier"], "extendable": ext[small], "MW": capacity[small]})
        .groupby(["carrier", "extendable"])
        .MW.agg(["size", "sum"])
        .round(2)
    )
    logger.info(
        f"Removed {len(small)} generators below {threshold} MW ({capacity[small].sum():.1f} MW; "
        f"fixed fleet {g.p_nom[~ext].sum():.0f} MW):\n{removed}"
    )
    n.remove("Generator", small)
    return small


def is_leap_year(year: int) -> bool:
    """Check if a given year is a leap year."""
    if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
        return True
    else:
        return False


def apply_time_segmentation(n, segments, solver_name="cbc"):
    try:
        import tsam.timeseriesaggregation as tsam
    except ImportError:
        raise ModuleNotFoundError(
            "Optional dependency 'tsam' not found.Install via 'pip install tsam'",
        )

    # get all time-dependent data
    columns = pd.MultiIndex.from_tuples([], names=["component", "key", "asset"])
    raw = pd.DataFrame(index=n.snapshots, columns=columns)
    for c in n.components:
        for attr, pnl in c.dynamic.items():
            # exclude e_min_pu which is used for SOC of EVs in the morning
            if not pnl.empty and attr != "e_min_pu":
                df = pnl.copy()
                df.columns = pd.MultiIndex.from_product([[c.name], [attr], df.columns])
                raw = pd.concat([raw, df], axis=1)
    raw = raw.dropna(axis=1)
    sn_weightings = {}

    for year in raw.index.levels[0]:
        logger.info(f"Find representative snapshots for {year}.")
        raw_t = raw.loc[year]
        # normalise all time-dependent data
        annual_max = raw_t.max().replace(0, 1)
        raw_t = raw_t.div(annual_max, level=0)

        # hack to get around that TSAM will add leap days in
        if is_leap_year(year):
            raw_t.index = raw_t.index.map(lambda x: x.replace(year=year + 1))

        # get representative segments
        agg = tsam.TimeSeriesAggregation(
            raw_t,
            hoursPerPeriod=len(raw_t),
            noTypicalPeriods=1,
            noSegments=int(segments),
            segmentation=True,
            solver=solver_name,
        )
        segmented = agg.createTypicalPeriods()

        weightings = segmented.index.get_level_values("Segment Duration")
        offsets = np.insert(np.cumsum(weightings[:-1]), 0, 0)
        timesteps = [raw_t.index[0] + pd.Timedelta(f"{offset}h") for offset in offsets]

        snapshots = pd.DatetimeIndex(timesteps)

        if is_leap_year(year):
            snapshots = snapshots.map(lambda x: x.replace(year=year))

        sn_weightings[year] = pd.Series(
            weightings,
            index=snapshots,
            name="weightings",
            dtype="float64",
        )

    sn_weightings = pd.concat(sn_weightings)
    n.set_snapshots(sn_weightings.index)
    n.snapshot_weightings = n.snapshot_weightings.mul(sn_weightings, axis=0)

    return n


def set_line_nom_max(
    n,
    s_nom_max_set=np.inf,
    p_nom_max_set=np.inf,
    s_nom_max_ext=np.inf,
    p_nom_max_ext=np.inf,
):
    if np.isfinite(s_nom_max_ext) and s_nom_max_ext > 0:
        logger.info(f"Limiting line extensions to {s_nom_max_ext} MW")
        n.lines["s_nom_max"] = n.lines["s_nom"] + s_nom_max_ext

    if np.isfinite(p_nom_max_ext) and p_nom_max_ext > 0:
        logger.info(f"Limiting link extensions to {p_nom_max_ext} MW")
        hvdc = n.links.index[n.links.carrier == "DC"]
        n.links.loc[hvdc, "p_nom_max"] = n.links.loc[hvdc, "p_nom"] + p_nom_max_ext

    n.lines["s_nom_max"] = n.lines.s_nom_max.clip(upper=s_nom_max_set)
    n.links["p_nom_max"] = n.links.p_nom_max.clip(upper=p_nom_max_set)


def sssc_capital_cost(capex_per_kw, lifetime, wacc_real, fom_fraction=0.0):
    """Annual SSSC cost in currency per MVAr and year: capital recovery of an overnight cost per kVAr plus FOM."""
    return 1e3 * capex_per_kw * (calculate_annuity(lifetime, wacc_real) + fom_fraction)


def attach_sssc(n, sssc, transport_model=False):
    """
    Let the optimisation build static synchronous series compensators (SSSCs) on AC lines.

    Needs pypsa-bill, which models an SSSC as optional Line attributes: its compensation
    ``q_sssc`` (MVAr) shifts the line's angle in the voltage law by ``-q_sssc / s_nom``,
    within ``|q_sssc| <= sssc_nom``. Every AC line with a positive ``s_nom``, except a
    radial one (left after pruning lines that end at a bus of degree 1 in the AC line
    graph until none is left: no loop, so the shift moves no flow), gets an extendable
    SSSC with no existing capacity, the annual cost ``capital_cost_sssc``
    (capital recovery plus the FOM share ``fom_fraction`` of the overnight cost)
    and ``sssc_nom <= max_pu * s_nom``, where ``s_nom`` is the line's capacity (variable
    if the line is extendable). With several investment periods, solve_network applies
    that limit, and the SSSC capacity, per period (:mod:`opts.sssc`).
    """
    if not sssc or not sssc.get("enable", False):
        return n
    if "sssc_nom_extendable" not in n.lines.columns:
        raise RuntimeError(
            "lines: sssc: enable needs pypsa-bill (pypsa 1.3.0+bill), whose lines carry SSSC attributes.",
        )
    if transport_model:
        logger.warning("lines: sssc is ignored by the transport model, which has no voltage law.")
        return n

    ac_buses = n.buses.index[n.buses.carrier == "AC"]
    ac = (n.lines.carrier == "AC") & n.lines.bus0.isin(ac_buses) & n.lines.bus1.isin(ac_buses)
    # radial lines, found by pruning lines that end at a bus of degree 1 until none is
    # left, are in no loop of the voltage law, so an SSSC's angle shift on them cannot
    # change any flow
    radial = pd.Series(False, index=n.lines.index)
    while True:
        kept = ac & ~radial
        degree = pd.concat([n.lines.bus0[kept], n.lines.bus1[kept]]).value_counts()
        leaf = kept & ((n.lines.bus0.map(degree) == 1) | (n.lines.bus1.map(degree) == 1))
        if not leaf.any():
            break
        radial |= leaf
    if radial.any():
        logger.info(f"No SSSC on {radial.sum()} radial AC lines (outside every loop of the AC line graph).")
    eligible = ac & ~radial & (n.lines.s_nom > 0) & np.isfinite(n.lines.s_nom)
    lines = n.lines.index[eligible]
    if lines.empty:
        logger.warning("lines: sssc is enabled but no AC line has a positive s_nom; no SSSC is added.")
        return n

    fom = sssc.get("fom_fraction", 0.0)
    cost = sssc_capital_cost(sssc["capex"], sssc["lifetime"], sssc["wacc_real"], fom)
    n.lines.loc[lines, "sssc_nom_extendable"] = True
    n.lines.loc[lines, "sssc_nom_min"] = n.lines.loc[lines, "sssc_nom"]
    n.lines.loc[lines, "capital_cost_sssc"] = cost
    n.lines.loc[lines, "sssc_nom_max_pu"] = sssc["max_pu"]
    logger.info(
        f"Extendable SSSCs on {len(lines)} of {len(n.lines)} lines at {cost:.1f} per MVAr and year "
        f"(capex {sssc['capex']} per kW, {sssc['lifetime']} years, wacc {sssc['wacc_real']}, FOM {fom:.1%}/yr), "
        f"sssc_nom <= {sssc['max_pu']} * s_nom.",
    )
    return n


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "prepare_network",
            # simpl="",
            clusters="100",
            interconnect="western",
            ll="v1.0",
            opts="500SEG",
        )
    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)
    params = snakemake.params
    transport_model = is_transport_model(params.transmission_network)

    n = pypsa.Network(snakemake.input[0])
    schema_entry = log_network_schema(n, stage="entry")
    num_years = n.snapshot_weightings.loc[n.investment_periods[0]].objective.sum() / HOURS_PER_YEAR
    costs = load_costs(snakemake.input.tech_costs, params.costs)
    set_line_s_max_pu(n, transport_model, params.lines["N1_derate"])

    time_resolution = params.time_resolution
    is_string = isinstance(time_resolution, str)
    upstream = (n.meta or {}).get(UPSTREAM_META_KEY)
    segmented = upstream is None and is_string and time_resolution.lower().endswith("seg")
    if upstream is not None:
        # add_extra_components did the Nh averaging and representative periods
        check_upstream_aggregation(upstream, time_resolution, params.representative_periods)
        representative_meta = n.meta.get(META_KEY)
        logger.info(f"Snapshots already aggregated by add_extra_components: {upstream}.")
    else:
        # segments are uneven: the ratings go on the hourly snapshots that tsam averages
        if segmented and params.line_rating:
            apply_dynamic_line_rating(n, snakemake.input.line_rating)

        # temporal averaging, then representative periods picked on the (possibly
        # nH-averaged) series
        if segmented:
            if representative_periods_enabled(params.representative_periods):
                raise ValueError(
                    "clustering.temporal.representative_periods cannot be combined with nSEG segmentation."
                )
            solver_name = snakemake.config["solving"]["solver"]["name"]
            segments = int(time_resolution.lower().replace("seg", ""))
            n = apply_time_segmentation(n, segments, solver_name)
            representative_meta = None
        else:
            offset = time_resolution if is_string and time_resolution.lower().endswith("h") else None
            n, representative_meta = aggregate_snapshots(n, offset, params.representative_periods)

    # static ratings (slr), multiplied onto N1_derate; DLR enters only as investment
    # (lines.dlr). None where no rating table exists (see line_rating_kind in build_electricity.smk).
    # Each snapshot takes the mean rating of its hours: the same as rating every hour before
    # the averaging above.
    if params.line_rating and not segmented:
        apply_dynamic_line_rating(n, snakemake.input.line_rating)

    # Investment period weightings, after the temporal aggregation above: setting
    # investment_periods on its copy of the network (average_every_nhours) resets them to 1
    # 'fillna(1)' needed if only one period
    inv_per_time_weight = n.investment_periods.to_series().diff().shift(-1).ffill().fillna(1)
    n.investment_period_weightings["years"] = inv_per_time_weight
    social_discountrate = params.costs["social_discount_rate"]
    objective_w = get_investment_weighting(
        n.investment_period_weightings["years"],
        social_discountrate,
    )
    n.investment_period_weightings["objective"] = objective_w

    if params.co2limit_enable:
        add_co2limit(n, params.co2limit, num_years)

    if params.gaslimit_enable:
        add_gaslimit(n, params.gaslimit, num_years)

    emission_prices = params.costs["emission_prices"]
    if emission_prices["enable"]:
        add_emission_prices(
            n,
            dict(co2=params.costs["emission_prices"]["co2"]),
        )

    halve_paired_link_length(n)
    apply_transmission_limit(n, snakemake.wildcards.ll)

    set_line_nom_max(
        n,
        s_nom_max_set=params.lines.get("s_nom_max", np.inf),
        p_nom_max_set=params.links.get("p_nom_max", np.inf),
        s_nom_max_ext=params.lines.get("max_extension", np.inf),
        p_nom_max_ext=params.links.get("max_extension", np.inf),
    )
    # after set_line_nom_max, which would overwrite the cap of the lines between groups
    if not params.lines.get("expand_across_trans_grp", True):
        fix_inter_trans_grp_transmission(n)

    attach_sssc(n, params.lines.get("sssc"), transport_model)

    drop_small_generators(n, params.min_unit_capacity)

    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    if representative_meta:
        n.meta[META_KEY] = representative_meta
    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output[0])
