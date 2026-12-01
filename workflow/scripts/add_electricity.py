# PyPSA USA Authors
"""
Adds existing conventional generators, renewable generators, and storage devices to the network.

This script will add all generator unit availabilities (capacity-factors) to the network, for all investment horizons.
"""

import logging
import os

import constants as const
import dill as pickle
import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from _helpers import (
    calculate_annuity,
    check_weather_calendar,
    configure_logging,
    export_network_for_gis_mapping,
    lay_on_model_calendar,
    load_costs,
    log_network_schema,
    update_p_nom_max,
    weighted_avg,
)
from ambient_derate import (
    ambient_derate_settings,
    apply_ambient_derate,
    clip_p_min_pu_to_p_max_pu,
    load_bus_temperature,
    load_outage_curves,
)
from constants import (
    REGIONAL_MULTIPLIER_COL,
    RENEWABLE_INTERCONNECTION_COL,
    RENEWABLE_INTERCONNECTION_SHARE_COL,
)
from regional_cost import (
    BRANCH_CAPEX_COL,
    build_bus_multipliers,
    carrier_multiplier,
    great_circle_km,
    regional_capital_cost,
    renewable_interconnection_capital_cost,
    renewable_interconnection_enabled,
    transmission_annual_factor,
)
from sklearn.neighbors import BallTree

idx = pd.IndexSlice

logger = logging.getLogger(__name__)

# Maximum distance from the model footprint at which a "must add" seam plant is
# still attached. Only applied to footprint-scoped runs (model_topology.include);
# see filter_plants_by_region / _drop_distant_seam_plants.
SEAM_PLANT_MAX_KM = 100.0

# Index prefix for California's out-of-state CONTRACTED resources, mirroring the
# "C" prefix attach_conventional_generators puts on the physical fleet.
REMOTE_PREFIX = "R "
# Carriers whose availability comes from a per-bus capacity-factor profile
# (attach_wind_and_solar). `hydro` is deliberately absent: its profiles come from
# the breakthrough dataset and remote hydro is handled as a firm unit instead.
VRE_PROFILE_CARRIERS = ("solar", "onwind", "offwind", "offwind_floating")
# Duration (hours) assumed for a remote battery contract whose plant reports no
# energy_storage_capacity_mwh.
DEFAULT_REMOTE_DURATION_H = 4.0


def sanitize_carriers(n, config):
    """
    Sanitize the carrier information in a PyPSA Network object.

    The function ensures that all unique carrier names are present in the network's
    carriers attribute, and adds nice names and colors for each carrier according
    to the provided configuration dictionary.

    Parameters
    ----------
    n : pypsa.Network
        A PyPSA Network object that represents an electrical power system.
    config : dict
        A dictionary containing configuration information, specifically the
        "plotting" key with "nice_names" and "tech_colors" keys for carriers.

    Returns
    -------
    None
        The function modifies the 'n' PyPSA Network object in-place, updating the
        carriers attribute with nice names and colors.

    Warnings
    --------
    Raises a warning if any carrier's "tech_colors" are not defined in the config dictionary.
    """
    for c in n.components:
        if "carrier" in c.static:
            add_missing_carriers(n, c.static.carrier)

    carrier_i = n.carriers.index
    nice_names = (
        pd.Series(config["plotting"]["nice_names"]).reindex(carrier_i).fillna(carrier_i.to_series().str.title())
    )
    n.carriers["nice_name"] = n.carriers.nice_name.where(
        n.carriers.nice_name != "",
        nice_names,
    )
    colors = pd.Series(config["plotting"]["tech_colors"]).reindex(carrier_i)
    if colors.isna().any():
        missing_i = list(colors.index[colors.isna()])
        logger.warning(f"tech_colors for carriers {missing_i} not defined in config.")
    n.carriers["color"] = n.carriers.color.where(n.carriers.color != "", colors)


def add_missing_carriers(n, carriers):
    """Function to add missing carriers to the network without raising errors."""
    # sorted: set iteration order is hash-seed dependent, which makes the
    # Carrier table order (and thus the .nc files) differ between otherwise
    # identical runs
    missing_carriers = sorted(set(carriers) - set(n.carriers.index))
    if len(missing_carriers) > 0:
        n.add("Carrier", missing_carriers)


def clean_locational_multiplier(df: pd.DataFrame):
    """Updates format of locational multiplier data."""
    df = df.fillna(1)
    df = df[["State", "Location Variation"]]
    return df.groupby("State").mean()


def update_capital_costs(
    n: pypsa.Network,
    carrier: str,
    costs: pd.DataFrame,
    multiplier: pd.DataFrame,
):
    """Applies regional multipliers to capital cost data."""
    # map generators to states (multiplier CSVs are indexed by full state name;
    # post-aggregation buses only carry reeds_state 2-letter codes)
    bus_state_mapper = n.buses["reeds_state"].map(const.CODE_2_STATE).to_dict()
    gen = n.generators[n.generators.carrier == carrier].copy()
    gen["state"] = gen.bus.map(bus_state_mapper)
    gen = gen[gen["state"].isin(multiplier.index)]  # drops any regions that do not have cost multipliers

    # log any states that do not have multipliers attached
    missed = gen[~gen["state"].isin(multiplier.index)]
    if not missed.empty:
        logger.warning(f"CAPEX cost multiplier not applied to {missed.state.unique()}")

    # apply multiplier to annualized capital investment cost
    gen["annualized_capex_per_mw"] = gen.apply(
        lambda x: costs.at[carrier, "annualized_capex_per_mw"] * multiplier.at[x["state"], "Location Variation"],
        axis=1,
    )

    # get fixed costs based on overnight capital costs with multiplier applied
    gen["fom"] = costs.at[carrier, "opex_fixed_per_kw"] * 1e3

    # find final annualized capital cost
    gen["capital_cost"] = gen["annualized_capex_per_mw"] + gen["fom"]

    # overwrite network generator dataframe with updated values
    n.generators.loc[gen.index] = gen


def apply_dynamic_pricing(
    n: pypsa.Network,
    carrier: str,
    geography: str,
    df: pd.DataFrame,
    vom: float = 0,
):
    """
    Applies user-supplied dynamic pricing.

    Arguments
    ---------
    n: pypsa.Network,
    carrier: str,
        carrier to apply fuel cost data to (ie. Gas)
    geography: str,
        geography of the fuel cost columns: state (state names), balancing_area
        (EIA balancing authorities), or any bus column (ie. reeds_zone)
    df: pd.DataFrame,
        Fuel costs data
    vom: float = 0
        Flat $/MWh added onto the fuel costs of generators without their own
        'vom_cost'
    """
    gens = n.generators.copy()
    if geography == "state":
        gens[geography] = gens.bus.map(n.buses.reeds_state).map(const.CODE_2_STATE)
    elif geography == "balancing_area":
        # plants carry their EIA balancing authority; buses only the ReEDS one
        gens[geography] = gens.get("ba_eia", pd.Series(np.nan, index=gens.index))
    else:
        assert geography in n.buses.columns
        gens[geography] = gens.bus.map(n.buses[geography])
    gens = gens[(gens.carrier == carrier) & (gens[geography].isin(df.columns))]

    if gens.empty:
        return

    eff = n.get_switchable_as_dense("Generator", "efficiency").T
    eff = eff[eff.index.isin(gens.index)].T
    eff.columns.name = ""

    fuel_cost_per_gen = {gen: df[gens.at[gen, geography]] for gen in gens.index}
    fuel_costs = pd.DataFrame.from_dict(fuel_cost_per_gen)
    fuel_costs.index = pd.to_datetime(fuel_costs.index)
    fuel_costs = broadcast_investment_horizons_index(n, fuel_costs)

    gen_vom = gens.get("vom_cost", pd.Series(np.nan, index=gens.index)).fillna(vom)
    marginal_costs = fuel_costs.div(eff, axis=1)
    marginal_costs = marginal_costs + gen_vom

    # drop any data that has been assigned at a coarser resolution
    n.generators_t["marginal_cost"] = n.generators_t["marginal_cost"][
        [x for x in n.generators_t["marginal_cost"] if x not in marginal_costs]
    ]

    # assign new marginal costs
    n.generators_t["marginal_cost"] = n.generators_t["marginal_cost"].join(
        marginal_costs,
        how="inner",
    )


def _regional_branch_capex(df: pd.DataFrame) -> pd.Series | None:
    """The stored region/voltage-resolved overnight unit cost, if usable."""
    if BRANCH_CAPEX_COL not in df.columns:
        return None
    col = pd.to_numeric(df[BRANCH_CAPEX_COL], errors="coerce")
    return col if col.notna().any() else None


def update_transmission_costs(n, costs, length_factor=1.0, regional: bool = True):
    """Set ``capital_cost`` of AC lines and DC links.

    With ``regional`` and :data:`regional_cost.BRANCH_CAPEX_COL` present (written
    in ``aggregate_to_substations`` from the ReEDS county-pair and voltage-class
    tables and carried through clustering), the cost is

        annual factor x overnight USD/MW per great-circle km x great-circle km

    of the current bus coordinates. ReEDS prices already embed route detour, so
    the routed ``length`` (great-circle x ``lines.length_factor``) is deliberately
    not used. Branches without a stored unit cost, and every branch when the
    feature is off, fall back to the national ``HVAC overhead`` /
    ``HVDC overhead`` costs per km of ``length * length_factor``.

    HVDC links keep their national ``HVDC submarine`` cost on the underwater
    share and the ``HVDC inverter pair`` per-MW cost on top (a pair of LCC converter
    stations). Each link of a ``_fwd``/``_rev`` pair carries half of that corridor cost.

    Every upfront cost is annualized at
    :func:`regional_cost.transmission_annual_factor`, the capital recovery factor plus
    the transmission FOM share.
    """
    hvac = transmission_annual_factor(costs, "HVAC overhead")
    hvac_per_km = hvac * costs.at["HVAC overhead", "capex_per_mw_km"]
    if not n.lines.empty:
        national = n.lines["length"] * length_factor * hvac_per_km
        unit = _regional_branch_capex(n.lines) if regional else None
        if unit is None:
            n.lines["capital_cost"] = national
        else:
            km = great_circle_km(n, n.lines)
            # co-located endpoints: fall back to the routed length
            km = km.where(km > 0, n.lines["length"] / max(length_factor, 1e-9))
            regional_cost = hvac * unit * km
            n.lines["capital_cost"] = regional_cost.fillna(national)
            missing = int(unit.isna().sum())
            if missing:
                logger.warning("%d line(s) have no regional transmission cost; using the national cost.", missing)
            per_km = n.lines["capital_cost"] / n.lines["length"].where(n.lines["length"] > 0)
            logger.info(
                "Regional AC line annualized cost per routed km: min=%.0f median=%.0f max=%.0f USD/MW/km "
                "(national: %.0f).",
                per_km.min(),
                per_km.median(),
                per_km.max(),
                hvac_per_km,
            )

    if n.links.empty:
        return

    dc_b = n.links.carrier == "DC"

    # If there are no dc links, then the 'underwater_fraction' column
    # may be missing. Therefore we have to return here.
    if n.links.loc[dc_b].empty:
        return

    links = n.links.loc[dc_b]
    underwater = links["underwater_fraction"].fillna(0.0) if "underwater_fraction" in links else 0.0
    hvdc = transmission_annual_factor(costs, "HVDC overhead")
    overhead = links["length"] * length_factor * hvdc * costs.at["HVDC overhead", "capex_per_mw_km"]
    unit = _regional_branch_capex(links) if regional else None
    if unit is not None:
        km = great_circle_km(n, links)
        km = km.where(km > 0, links["length"] / max(length_factor, 1e-9))
        overhead = (hvdc * unit * km).fillna(overhead)

    submarine = transmission_annual_factor(costs, "HVDC submarine") * costs.at["HVDC submarine", "capex_per_mw_km"]
    converters = (
        transmission_annual_factor(costs, "HVDC inverter pair") * costs.at["HVDC inverter pair", "capex_per_kw"]
    )
    costs = (1.0 - underwater) * overhead + underwater * links["length"] * length_factor * submarine + converters * 1e3
    # A DC line built as a `_fwd`/`_rev` link pair expands both links together
    # (bidirectional link constraint), so each link carries half of the cost.
    costs = costs.where(~_bidirectional_pair(costs.index), costs / 2)
    n.links.loc[dc_b, "capital_cost"] = costs


def _bidirectional_pair(names: pd.Index) -> pd.Series:
    """Return True for link names whose `_fwd`/`_rev` counterpart is also in `names`."""
    fwd = names[names.str.contains(const.FWD_SUFFIX, regex=False)]
    rev = pd.Index([const.REV_SUFFIX.join(name.rsplit(const.FWD_SUFFIX, 1)) for name in fwd])
    paired = rev.isin(names)
    return pd.Series(names.isin(fwd[paired]) | names.isin(rev[paired]), index=names)


def load_powerplants(
    plants_fn,
    investment_periods: list[int],
    interconnect: str | None = None,
    honor_planned_retirements: bool = True,
) -> pd.DataFrame:
    plants = pd.read_csv(
        plants_fn,
    )
    plants = plants.set_index("generator_name")

    # Convert date columns to datetime
    plants["current_planned_generator_operating_date"] = pd.to_datetime(
        plants["current_planned_generator_operating_date"],
    )

    plants["generator_retirement_date"] = pd.to_datetime(
        plants["generator_retirement_date"],
    )

    # if operational_status is proposed replace build_year with year of current_planned_generator_operating_date
    plants.loc[plants.operational_status == "proposed", "build_year"] = plants.loc[
        plants.operational_status == "proposed",
        "current_planned_generator_operating_date",
    ].dt.year

    # Existing/proposed units have no *actual* retirement date yet. Honor the
    # EIA announced date where one exists (e.g. the CAISO OTC steamers Ormond
    # Beach / Alamitos / Huntington Beach, ~2.9 GW that would otherwise stay
    # in the fleet forever); units without an announcement fall back to the
    # far-future sentinel. Announced retirements only bite at the first
    # investment period: after clustering, build_year/lifetime are aggregated
    # capacity-weighted, so per-period exogenous retirement inside a cluster
    # is not representable.
    far_future = pd.to_datetime("2100-01-01")
    live_mask = plants.operational_status.isin(["existing", "proposed"])
    if honor_planned_retirements:
        planned = pd.to_datetime(plants["planned_generator_retirement_date"])
        plants.loc[live_mask, "generator_retirement_date"] = planned[live_mask].fillna(far_future)
        announced_out = live_mask & planned.notna() & (planned.dt.year <= investment_periods[0])
        if announced_out.any():
            logger.info(
                "Honoring announced retirements: dropping %d units (%.0f MW) with a planned "
                "retirement date on or before %d.",
                announced_out.sum(),
                plants.loc[announced_out, "p_nom"].sum(),
                investment_periods[0],
            )
    else:
        plants.loc[live_mask, "generator_retirement_date"] = far_future

    # Handle NaT values
    plants.loc[plants.generator_retirement_date.isna(), "generator_retirement_date"] = pd.to_datetime("1900-01-01")

    # Filter out plants that are not built by first investment period and retired before the first investment period.
    plants = plants[plants.build_year <= investment_periods[0]]
    plants = plants[plants.generator_retirement_date.dt.year > investment_periods[0]]

    # Filter out non-conus plants
    plants = plants[plants.nerc_region != "non-conus"]
    if (interconnect is not None) & (interconnect != "usa"):
        plants["interconnection"] = plants["nerc_region"].map(const.NERC_REGION_MAPPER)
        plants = plants[plants.interconnection == interconnect]
    return plants


def unit_lifetimes(plants: pd.DataFrame, costs: pd.DataFrame, data_year: int) -> pd.Series:
    """
    Lifetime of each EIA unit: the years from its build year to the year ReEDS retires it.

    As ReEDS_Input_Processing ``nems_database_processing/d1_set_retire_years.py``: a unit
    retires in its announced year (a ``generator_retirement_date`` before the 2100 sentinel of
    :func:`load_powerplants`), otherwise after the lifetime of its carrier (``costs.lifetime``,
    the ReEDS maximum ages; pumped storage 100 years, the ReEDS default 100 without one). A
    unit already past that age in ``data_year``, the year of the fleet data, gets 10-year
    extensions until it retires at least 10 years after ``data_year``. ReEDS counts the age
    from a refurbishment year where NEMS has one; EIA-860 has none.
    """
    lifetime = plants.carrier.map(costs.lifetime)
    lifetime = lifetime.where(plants.carrier != "battery", costs.at["4hr_battery_storage", "lifetime"])
    lifetime = lifetime.where(plants.prime_mover_code != "PS", 100.0).fillna(100.0)

    natural = plants.build_year + lifetime
    overdue = natural <= data_year
    natural = natural.where(~overdue, natural + np.ceil((data_year + 10 - natural) / 10) * 10)
    announced = pd.to_datetime(plants.generator_retirement_date).dt.year
    return announced.where(announced < 2100).fillna(natural) - plants.build_year


def match_nearest_bus(plants_subset, buses_subset):
    """Assign the nearest bus to each plant in the given subsets."""
    if plants_subset.empty or buses_subset.empty:
        return plants_subset

    # Create a BallTree for the given subset of buses
    tree = BallTree(buses_subset[["x", "y"]].values, leaf_size=2)

    # Find nearest bus for each plant in the subset
    distances, indices = tree.query(
        plants_subset[["longitude", "latitude"]].values,
        k=1,
    )

    # Map the nearest bus information back to the plants subset
    plants_subset["bus_assignment"] = buses_subset.index.to_numpy()[indices.flatten()]
    plants_subset["distance_nearest"] = distances.flatten()

    return plants_subset


def _sub_id_strings(values: pd.Series) -> pd.Series:
    """Substation ids as plain integer-strings ("35827", never "35827.0")."""
    return values.astype(str).str.replace(r"\.0$", "", regex=True)


def _match_plants_through_busmap(plants_matched, bus_locations, busmap):
    """Match plants to SUBSTATIONS, then map the substation to its cluster bus.

    This is the geometry master matches on. Master runs ``match_plant_to_bus``
    against the nodal network (one bus per substation, ~4.2k in western), so a
    plant lands on the substation nearest to it — median 1.0 km, and 100 % of
    existing MW stays inside the plant's own ReEDS zone. After the
    simplify-early refactor develop runs the same function against the
    ``{simpl}`` CLUSTER CENTROIDS (20 in western), so the nearest point can be
    a centroid in a neighbouring zone: median 37 km, and 6.1 % of existing MW
    landed in the wrong ReEDS zone (33 western plants / 1,320 MW, e.g. Helms
    PHS 1,053 MW moved p9 -> p10). With ``clusters: 134`` — one bus per zone —
    that misassignment is permanent.

    So: nearest substation first, ``busmap_s{simpl}`` second. ``distance_nearest``
    keeps its meaning, the distance to the matched point, which is now the
    substation rather than the cluster centroid.

    The nearest-neighbour search stays Euclidean over RAW DEGREES (the existing
    :func:`match_nearest_bus` code path), not haversine: equivalence with master
    depends on reproducing master's metric exactly, degree distortion included.
    """
    subs = bus_locations.copy()
    subs["sub_id"] = _sub_id_strings(subs["sub_id"])
    subs = subs.dropna(subset=["x", "y"]).set_index("sub_id")

    sub_to_cluster = busmap.assign(
        sub_id=_sub_id_strings(busmap["sub_id"]),
        cluster_bus=_sub_id_strings(busmap["cluster_bus"]),
    ).set_index("sub_id")["cluster_bus"]
    sub_to_cluster = sub_to_cluster[~sub_to_cluster.index.duplicated()]

    plants_matched = match_nearest_bus(plants_matched, subs)
    if plants_matched.empty or subs.empty:
        return plants_matched

    plants_matched["bus_assignment"] = plants_matched["bus_assignment"].map(sub_to_cluster)

    unmapped = plants_matched["bus_assignment"].isnull()
    if unmapped.any():
        lost = plants_matched.loc[unmapped]
        lost_mw = (
            float(pd.to_numeric(lost["p_nom"], errors="coerce").fillna(0.0).sum()) if "p_nom" in lost.columns else 0.0
        )
        logger.warning(
            f"Dropped {int(unmapped.sum())} of {len(plants_matched)} plants ({lost_mw:,.1f} MW): "
            "their nearest substation has no row in busmap_s{simpl}.",
        )
        plants_matched = plants_matched[~unmapped]

    return plants_matched


def match_plant_to_bus(n, plants, bus_locations=None, busmap=None):
    """
    Matches each plant to it's corresponding bus in the network enfocing a
    match to the correct State.

    ``bus_locations`` (``bus2sub.csv``: one row per raw bus, with ``sub_id``,
    ``x`` and ``y``) and ``busmap`` (``busmap_s{simpl}.csv``: ``sub_id`` ->
    ``cluster_bus``) switch on the substation-first match documented in
    :func:`_match_plants_through_busmap`. When either is ``None`` the legacy
    two-pass match against ``n.buses`` runs unchanged.

    Efficient matching taken from:
    https://stackoverflow.com/questions/58893719/find-nearest-point-in-other-dataframe-with-a-lot-of-data
    """
    plants_matched = plants.copy()
    plants_matched["bus_assignment"] = None
    plants_matched["distance_nearest"] = None

    if "country" in plants_matched.columns and "reeds_zone" in n.buses.columns:
        # The zone-constrained first pass below keys plants["country"] against
        # buses["reeds_zone"]. Since the regions layers started carrying COUNTY
        # codes ("p06029") while buses carry ReEDS ZONE codes ("p10"), the two
        # vocabularies do not intersect and the pass matches nothing — every
        # plant falls through to the unconstrained match. Say so out loud
        # rather than letting a dead code path look like a live constraint.
        if not set(plants_matched["country"].dropna()) & set(n.buses["reeds_zone"].dropna()):
            logger.warning(
                "Zone-constrained plant match is inert: no value of plants['country'] "
                "appears in n.buses['reeds_zone'] (county codes vs ReEDS zone codes). "
                "Every plant is placed by the unconstrained nearest-point match.",
            )

    if bus_locations is not None and busmap is not None:
        return _match_plants_through_busmap(plants_matched, bus_locations, busmap)

    # Get a copy of buses and create a geometry column with GPS coordinates
    buses = n.buses.copy()
    buses["geometry"] = gpd.points_from_xy(buses["x"], buses["y"])

    # First pass: Assign each plant to the nearest bus in the same reeds zone.
    # Only runs when plants carry a `country` column (sjoined from regions_onshore);
    # absent that, fall through to the zone-agnostic second pass.
    if "country" in plants_matched.columns:
        for zone_id in buses["reeds_zone"].unique():
            buses_in_zone = buses[buses["reeds_zone"] == zone_id]
            plants_in_zone = plants_matched[
                (plants_matched["country"] == zone_id) & (plants_matched["bus_assignment"].isnull())
            ]

            # Update plants_matched with the nearest bus within the same REEDS zone
            plants_matched.update(match_nearest_bus(plants_in_zone, buses_in_zone))

    # Second pass: Assign any remaining unmatched plants to the nearest bus regardless of REEDS zone
    unmatched_plants = plants_matched[plants_matched["bus_assignment"].isnull()]
    if not unmatched_plants.empty:
        plants_matched.update(match_nearest_bus(unmatched_plants, buses))

    return plants_matched


def _drop_distant_seam_plants(
    plants_must_add: pd.DataFrame,
    regions_onshore: gpd.GeoDataFrame,
    regions_offshore: gpd.GeoDataFrame,
    max_km: float = SEAM_PLANT_MAX_KM,
) -> pd.DataFrame:
    """
    Drop "must add" seam plants lying further than ``max_km`` from the model footprint.

    ``plants_must_add`` collects plants that fall outside every ReEDS shape of the
    run's interconnect and whose ReEDS membership disagrees with their EIA
    ``interconnection`` column. They are re-added unconditionally so imprecise ReEDS
    shapes never silently delete a legitimate border plant. In a footprint-scoped run
    (model_topology.include) the regions layers only tile the model footprint, so that
    unconditional add-back lets plants thousands of km away survive the filter and then
    attach to the nearest in-footprint bus — match_plant_to_bus applies no distance
    bound. Bounding the population here keeps nearby seam plants while cutting the leak.

    Plants inside the footprint have distance 0 and are always kept.
    """
    if plants_must_add.empty:
        return plants_must_add

    region_geoms = [
        regions.to_crs(epsg=5070).geometry
        for regions in (regions_onshore, regions_offshore)
        if regions is not None and not regions.empty
    ]
    if not region_geoms:
        return plants_must_add
    footprint = pd.concat(region_geoms)
    footprint = footprint[footprint.notna() & ~footprint.is_empty]
    if footprint.empty:
        return plants_must_add

    points = gpd.GeoSeries(
        gpd.points_from_xy(plants_must_add.longitude, plants_must_add.latitude),
        crs="EPSG:4326",
    ).to_crs(epsg=5070)
    # The distance to the footprint is the smallest distance to any one of its
    # regions, so take that minimum directly instead of unioning them first.
    # Reprojecting the region layer into EPSG:5070 can leave coarse cluster
    # polygons invalid (9 of 29 self-intersecting or degenerate at simpl=20,
    # none at simpl=''), and union_all() then dies with a GEOSException
    # "side location conflict"; pairwise distance is robust to that. Where the
    # union does succeed the two agree to 0.0 m, verified on the simpl='' layer.
    distance_km = points.apply(lambda point: footprint.distance(point).min()).to_numpy() / 1e3

    keep = distance_km <= max_km
    if keep.all():
        return plants_must_add

    dropped = plants_must_add[~keep]
    for (name, plant), distance in zip(dropped.iterrows(), distance_km[~keep], strict=False):
        logger.warning(
            f"Out-of-footprint seam plant dropped: '{name}' "
            f"(carrier={plant.get('carrier', 'n/a')}, state={plant.get('state', 'n/a')}, "
            f"{plant.get('p_nom', float('nan')):.1f} MW) sits {distance:.0f} km from the model "
            f"regions, beyond the {max_km:.0f} km seam bound.",
        )
    dropped_mw = float(dropped["p_nom"].sum()) if "p_nom" in dropped.columns else float("nan")
    logger.warning(
        f"Footprint-scoped run: dropped {int((~keep).sum())} of {len(plants_must_add)} 'must add' "
        f"seam plants ({dropped_mw:.1f} MW) further than {max_km:.0f} km from the model regions. "
        "Without this bound match_plant_to_bus attaches them to the nearest in-footprint bus at "
        "unbounded distance.",
    )
    return plants_must_add[keep]


def filter_plants_by_region(
    plants: pd.DataFrame,
    regions_onshore: gpd.GeoDataFrame,
    regions_offshore: gpd.GeoDataFrame,
    reeds_shapes: gpd.GeoDataFrame,
    all_reeds_shapes: gpd.GeoDataFrame,
    reeds_memberships: pd.DataFrame,
    footprint_scoped: bool = False,
) -> pd.DataFrame:
    """
    Filters the plants dataframe to remove plants not within the onshore and
    offshore geometries.

    ``footprint_scoped`` must be set when the run was scoped with
    model_topology.include. It bounds the "must add" seam-plant fallback below to
    SEAM_PLANT_MAX_KM of the (footprint-sized) regions. Left false, the fallback keeps
    its legacy unconditional behavior, so unfiltered interconnect/usa runs are
    unchanged.
    """
    plants = plants.copy()
    plants["geometry"] = gpd.points_from_xy(
        plants.longitude,
        plants.latitude,
        crs="EPSG:4326",
    )
    gdf_plants = gpd.GeoDataFrame(plants, geometry="geometry")
    plants_onshore = gpd.sjoin(gdf_plants, regions_onshore, how="inner")
    plants_offshore = gpd.sjoin(gdf_plants, regions_offshore, how="inner")
    if not plants_offshore.empty:
        logger.warning(f"Offshore plants: {plants_offshore}")
    plants_filt = pd.concat([plants_onshore, plants_offshore])

    # Some plants like Diablo Canyon near oceans don't have region due to
    # imprecise ReEDS Shapes. We filter plants that have no reeds regions,
    # then search these points again.
    plants_in_regions = gpd.sjoin(
        gdf_plants,
        reeds_shapes,
        how="inner",
        predicate="intersects",
    )
    plants_no_region = gdf_plants[~gdf_plants.index.isin(plants_in_regions.index)]
    if not plants_no_region.empty:
        # identify the plants for which the interconnection according to the reeds membership is different than the interconnection according to the EIA data. We need to include these plants since these are plants where the reeds shapes are not precise enough to assign a region.
        plants_no_region = plants_no_region.to_crs(epsg=3857)
        plants_no_region_all_shapes = gpd.sjoin(
            plants_no_region.reset_index(),
            all_reeds_shapes,
            how="inner",
            predicate="intersects",
        )
        plants_no_region_all_shapes = plants_no_region_all_shapes.to_crs(epsg=4326)
        reeds_memberships.loc[reeds_memberships.interconnect == "ercot", "interconnect"] = "texas"
        plants_no_region_all_shapes = plants_no_region_all_shapes.merge(
            reeds_memberships[["ba", "interconnect"]],
            left_on="rb",
            right_on="ba",
            how="left",
        )
        # Handles non-US wide interconnection cases (western, eastern, texas)
        if "interconnection" in plants_no_region_all_shapes.columns:
            plants_must_add = plants_no_region_all_shapes[
                plants_no_region_all_shapes.interconnect != plants_no_region_all_shapes.interconnection
            ]
            remaining_plants = plants_no_region_all_shapes[
                plants_no_region_all_shapes.interconnect == plants_no_region_all_shapes.interconnection
            ]
        # Handles US wide interconnection cases
        else:
            plants_must_add = plants_no_region_all_shapes
            remaining_plants = pd.DataFrame()
        plants_must_add.set_index("generator_name", inplace=True)

        # The regions layers only tile the model footprint when the run is scoped with
        # model_topology.include, so the unconditional add-back above leaks far-away
        # plants into the model. Bound it — but only for scoped runs, so unfiltered
        # interconnect/usa runs stay byte-identical.
        if footprint_scoped:
            plants_must_add = _drop_distant_seam_plants(
                plants_must_add,
                regions_onshore,
                regions_offshore,
            )

        if not remaining_plants.empty:
            remaining_clean = remaining_plants.drop(columns=["index_right"], errors="ignore")
            plants_nearshore = gpd.sjoin_nearest(
                remaining_clean,
                regions_onshore.to_crs(epsg=3857),
                how="inner",
                max_distance=2000,
                distance_col="distance",
            )
            plants_nearshore = plants_nearshore.to_crs(epsg=4326)
            plants_filt = pd.concat([plants_filt, plants_nearshore, plants_must_add])
        else:
            plants_filt = pd.concat([plants_filt, plants_must_add])

    plants_filt = plants_filt.drop(columns=["geometry"])
    plants_filt = plants_filt[~plants_filt.index.duplicated()]
    return pd.DataFrame(plants_filt)


def attach_renewable_capacities_to_atlite(
    n: pypsa.Network,
    plants_df: pd.DataFrame,
    renewable_carriers: list,
):
    plants = plants_df.query(
        "bus_assignment in @n.buses.index",
    )
    if "prime_mover_code" in plants:
        plants = plants[plants.prime_mover_code != "PS"]

    for tech in renewable_carriers:
        plants_filt = plants.query("carrier == @tech").copy()
        if plants_filt.empty:
            continue

        generators_tech = n.generators[n.generators.carrier == tech].copy()
        # After aggregate_to_substations, each bus is one substation, so sub_id is
        # collapsed into the bus index; use bus identity directly for grouping.
        generators_tech["sub_assignment"] = generators_tech.bus
        plants_filt["sub_assignment"] = plants_filt.bus_assignment

        fields = ["build_year"]
        if "lifetime" in plants_filt:
            plants_filt["retire_year"] = plants_filt.build_year + plants_filt.lifetime
            fields.append("retire_year")
        build_year_avg = plants_filt.groupby(["sub_assignment"])[plants_filt.columns].apply(
            lambda x: pd.Series(
                {field: weighted_avg(x, field, "p_nom") for field in fields},
            ),
        )

        caps_per_bus = (
            plants_filt[["sub_assignment", "p_nom"]].groupby("sub_assignment").sum().p_nom
        )  # namplate capacity per sub_id

        if caps_per_bus[~caps_per_bus.index.isin(generators_tech.sub_assignment)].sum() > 0:
            # p_all = plants_filt[["sub_assignment", "p_nom", "latitude", "longitude"]]
            # missing_plants = p_all[~p_all.sub_assignment.isin(generators_tech.sub_assignment)]
            missing_capacity = caps_per_bus[~caps_per_bus.index.isin(generators_tech.sub_assignment)].sum()
            # missing_plants.to_csv(f"missing_{tech}_plants.csv",)

            logger.info(
                f"There are {np.round(missing_capacity / 1000, 4)} GW of {tech} plants that are not in the network. See git issue #16.",
            )

        logger.info(
            f"{np.round(caps_per_bus.sum() / 1000, 2)} GW of {tech} capacity added.",
        )
        mapped_values = generators_tech.sub_assignment.map(caps_per_bus).dropna()
        n.generators.loc[mapped_values.index, "p_nom"] = mapped_values
        n.generators.loc[mapped_values.index, "p_nom_min"] = mapped_values
        mapped_values = generators_tech.sub_assignment.map(
            build_year_avg.build_year,
        ).dropna()
        n.generators.loc[mapped_values.index, "build_year"] = mapped_values.round().astype(int)
        if "retire_year" in build_year_avg:
            retire = generators_tech.sub_assignment.map(build_year_avg.retire_year).dropna()
            n.generators.loc[retire.index, "lifetime"] = retire - n.generators.loc[retire.index, "build_year"]


def attach_conventional_generators(
    n: pypsa.Network,
    costs: pd.DataFrame,
    plants: pd.DataFrame,
    conventional_carriers: list,
    extendable_carriers: list,
    renewable_carriers: list,
    unit_commitment=None,
):
    carriers = [
        carrier
        for carrier in set(conventional_carriers) | set(extendable_carriers["Generator"])
        if carrier not in renewable_carriers
    ]
    add_missing_carriers(n, carriers)

    plants = (
        plants.query("carrier in @carriers")
        .join(costs, on="carrier", rsuffix="_r")
        .rename(index=lambda s: "C" + str(s))
    )

    plants["efficiency"] = plants.efficiency.astype(float).fillna(plants.efficiency_r)

    # plant VOM (WECC ADS, imputed in build_powerplants); ATB where none was found
    no_vom = plants.vom.isna()
    plants["vom"] = plants.vom.fillna(plants.opex_variable_per_mwh)
    plants.loc[no_vom, "marginal_cost"] = plants.vom + plants.fuel_cost * plants.heat_rate
    if plants.marginal_cost.isna().any():
        missing = plants[plants.marginal_cost.isna()].carrier.value_counts().to_dict()
        logger.warning(f"No marginal cost for {missing} generators; pypsa will read it as 0 $/MWh")

    committable_fields = ["start_up_cost", "min_down_time", "min_up_time"]
    defaults = n.components["Generator"].defaults["default"]
    if unit_commitment:
        for attr in committable_fields:
            plants[attr] = plants[attr].astype(float).fillna(defaults[attr])
        # p_min_pu is the unit's minimum stable level. It must not exceed the
        # unit's net capability (the tighter of the EIA-860 summer and winter
        # ratings): build_powerplants.sanitize_uc_parameters already enforces
        # this at the source; the clip here is the second line of defence for
        # hand-edited or externally supplied powerplants.csv files, and the 0.95
        # factor leaves 5 % headroom against the rounding applied to p_max_pu.
        # The hourly ambient derate (p_max_pu) can sit lower still; it clips
        # p_min_pu again once applied (ambient_derate.clip_p_min_pu_to_p_max_pu).
        plants["p_min_pu"] = (
            (plants.minimum_load_mw / plants.p_nom)
            .clip(
                upper=np.minimum(plants.summer_derate, plants.winter_derate),
                lower=0,
            )
            .astype(float)
            .fillna(0)
            .mul(0.95)
        )
        # PyPSA defaults `up_time_before` to 1, i.e. every unit is assumed to have
        # been online in the snapshot before the horizon. Any unit with
        # min_up_time > 1 is then forced to stay online at the start of the
        # horizon, and its whole minimum stable level has to be absorbed by the
        # very first snapshots — a January night, the annual load minimum. With
        # `solving.options.load_shedding: false` that is an outright infeasibility,
        # not a cost. This is a greenfield planning model with no warm-start
        # state, so start every committable unit with no prior commitment
        # obligation in either direction (`down_time_before` already defaults to 0).
        plants["up_time_before"] = 0
        # Only committable units may carry a non-zero p_min_pu: on a
        # non-committable generator p_min_pu is an unconditional must-run.
        committable_fields = [*committable_fields, "p_min_pu", "up_time_before"]
    else:
        for attr in committable_fields:
            plants[attr] = defaults[attr]
    committable_attrs = {attr: plants[attr] for attr in committable_fields}

    # Define generators using modified ppl DataFrame
    caps = plants.groupby("carrier").p_nom.sum().div(1e3).round(2)
    logger.info(f"Adding {len(plants)} generators with capacities [GW] \n{caps}")
    n.add(
        "Generator",
        plants.index,
        carrier=plants.carrier,
        bus=plants.bus_assignment,
        p_nom_min=plants.p_nom.where(
            plants.carrier.isin(conventional_carriers),
            0,
        ),  # enforces that plants cannot be retired/sold-off at their capital cost
        p_nom=plants.p_nom.where(plants.carrier.isin(conventional_carriers), 0),
        p_nom_extendable=plants.carrier.isin(extendable_carriers["Generator"]),
        # ramp_limit_up=plants.ramp_limit_up,
        # ramp_limit_down=plants.ramp_limit_down,
        efficiency=plants.efficiency.round(3),
        marginal_cost=plants.marginal_cost,
        capital_cost=plants.annualized_capex_fom,
        build_year=plants.build_year.astype(int).fillna(0),
        lifetime=plants.get("lifetime", plants.carrier.map(costs.lifetime)),
        committable=unit_commitment,
        **committable_attrs,
    )

    # Add fuel and VOM costs to the network
    n.generators.loc[plants.index, "vom_cost"] = plants.vom
    n.generators.loc[plants.index, "fuel_cost"] = plants.fuel_cost
    n.generators.loc[plants.index, "heat_rate"] = plants.heat_rate_mmbtu_per_mwh
    n.generators.loc[plants.index, "ba_eia"] = plants.balancing_authority_code


def attach_wind_and_solar(
    n: pypsa.Network,
    costs: pd.DataFrame,
    input_profiles: str,
    carriers: list[str],
    extendable_carriers: dict[str, list[str]],
    config: dict,
) -> set[str]:
    """Attach wind/solar generators from the per-bus profiles.

    With ``costs: regional_multipliers: renewable_interconnection`` the profile's
    ReEDS interconnection cost replaces the ATB grid connection in
    ``capital_cost`` and is kept in the :data:`RENEWABLE_INTERCONNECTION_COL`
    column, so ``add_extra_components`` can price every vintage with that year's
    costs. Returns the carriers priced this way.
    """
    add_missing_carriers(n, carriers)
    use_interconnection = renewable_interconnection_enabled(config["costs"].get("regional_multipliers"))
    interconnection_carriers = set()

    # Check if we're using horizon-specific profiles
    dataset = config.get("renewable", {}).get("dataset")
    godeeep_future = dataset == "godeeep" and config["renewable_scenarios"][0] != "historical"

    for car in carriers:
        if car in ["hydro", "EGS"]:
            continue

        capital_cost = costs.at[car, "annualized_capex_fom"]
        interconnection_bus = None

        # Profile bus index already matches the network bus index after
        # cluster_simpl runs upstream — both are keyed by simpl-cluster bus.

        # For GODEEEP future scenarios, load horizon-specific profiles
        if godeeep_future:
            # Load horizon-specific profiles and concatenate
            logger.info(f"Loading multi-horizon {car} profiles for planning horizons: {n.investment_periods.tolist()}")

            all_profiles = []
            p_nom_max_bus = None
            weight_bus = None
            bus_list = None

            for horizon in n.investment_periods:
                profile_attr = f"profile_{car}_{horizon}"
                if not hasattr(input_profiles, profile_attr):
                    raise ValueError(f"Missing profile for {car} at horizon {horizon}")

                with xr.open_dataset(getattr(input_profiles, profile_attr)) as ds:
                    if ds.indexes["bus"].empty:
                        continue

                    # Get bus list (profile bus = network bus, both at cluster level)
                    if bus_list is None:
                        bus_list = ds.bus.values.astype(str)

                        p_nom_max_bus = (
                            ds["p_nom_max"]
                            .to_pandas()
                            .rename(
                                index=lambda b: str(b),
                            )
                        )
                        weight_bus = (
                            ds["weight"]
                            .to_pandas()
                            .rename(
                                index=lambda b: str(b),
                            )
                        )
                        if RENEWABLE_INTERCONNECTION_COL in ds:
                            interconnection_bus = ds[RENEWABLE_INTERCONNECTION_COL].to_pandas().rename(index=str)

                    # Get profile for this horizon — index already at bus level
                    horizon_profile = ds["profile"].transpose("time", "bus").to_pandas()
                    horizon_profile.columns = horizon_profile.columns.astype(str)

                    # Update timestamps to match the horizon year
                    horizon_profile.index = horizon_profile.index.map(lambda x: x.replace(year=int(horizon)))
                    all_profiles.append(horizon_profile)

            # No horizon contributed any buses (e.g. no eligible sites for
            # this carrier in the modeled region) — skip the carrier, matching
            # the single-profile branch's empty-bus `continue`.
            if not all_profiles:
                logger.warning(
                    f"No {car} profile buses found in any planning horizon; skipping {car}.",
                )
                continue

            # Concatenate all horizon profiles
            bus_profiles = pd.concat(all_profiles)

            # Align with network snapshots (which should already be multi-indexed)
            bus_profiles = bus_profiles.reindex(n.snapshots.get_level_values(1))
            bus_profiles.index = n.snapshots

        else:
            # Single profile
            with xr.open_dataset(getattr(input_profiles, "profile_" + car)) as ds:
                if ds.indexes["bus"].empty:
                    continue

                # GODEEEP CF were always laid on by position; an atlite profile
                # built before that rule would be a day off the other inputs.
                if dataset == "atlite":
                    check_weather_calendar(ds, getattr(input_profiles, "profile_" + car))

                bus_list = ds.bus.values.astype(str)
                p_nom_max_bus = (
                    ds["p_nom_max"]
                    .to_pandas()
                    .rename(
                        index=lambda b: str(b),
                    )
                )
                weight_bus = (
                    ds["weight"]
                    .to_pandas()
                    .rename(
                        index=lambda b: str(b),
                    )
                )
                bus_profiles = ds["profile"].transpose("time", "bus").to_pandas()
                bus_profiles.columns = bus_profiles.columns.astype(str)
                # Broadcast single profile across all horizons
                bus_profiles = broadcast_investment_horizons_index(n, bus_profiles)
                if RENEWABLE_INTERCONNECTION_COL in ds:
                    interconnection_bus = ds[RENEWABLE_INTERCONNECTION_COL].to_pandas().rename(index=str)

        if use_interconnection and interconnection_bus is not None:
            interconnection_bus = interconnection_bus.reindex(pd.Index(bus_list))
            capital_cost = renewable_interconnection_capital_cost(costs, car, interconnection_bus)
            interconnection_carriers.add(car)
            priced = interconnection_bus.notna() & (interconnection_bus > 0)
            logger.info(
                f"{car}: ReEDS interconnection cost replaces the ATB grid connection "
                f"({costs.at[car, 'capex_grid_connection_per_kw'] * 1e3:.0f} USD/MW) at {int(priced.sum())} of "
                f"{len(priced)} buses (median {interconnection_bus[priced].median():.0f} USD/MW); "
                f"capital_cost {capital_cost.min():.0f}-{capital_cost.max():.0f} USD/MW/yr.",
            )
        elif use_interconnection:
            logger.warning(
                f"{car} profile has no {RENEWABLE_INTERCONNECTION_COL}; keeping the uniform ATB capital cost.",
            )

        logger.info(f"Adding {car} capacity-factor profiles to the network.")

        n.add(
            "Generator",
            bus_list,
            " " + car,
            bus=bus_list,
            carrier=car,
            p_nom_extendable=car in extendable_carriers["Generator"],
            p_nom_max=p_nom_max_bus,
            weight=weight_bus,
            marginal_cost=costs.at[car, "marginal_cost"],
            capital_cost=capital_cost,
            efficiency=1,
            build_year=n.investment_periods[0],
            lifetime=costs.at[car, "lifetime"],
            p_max_pu=bus_profiles,
        )
        if car in interconnection_carriers:
            gens = pd.Index(bus_list) + " " + car
            n.generators.loc[gens, RENEWABLE_INTERCONNECTION_COL] = interconnection_bus.to_numpy()
            # 1 where a ReEDS cost replaced the ATB grid connection; clustering averages it
            n.generators.loc[gens, RENEWABLE_INTERCONNECTION_SHARE_COL] = (
                (interconnection_bus > 0).to_numpy().astype(float)
            )

    return interconnection_carriers


def apply_regional_multipliers(n: pypsa.Network, costs: pd.DataFrame, bus_multipliers) -> set[str]:
    """Price generators with the ReEDS county overnight-capex multiplier of their bus.

    Covers every generator of the carriers ``bus_multipliers`` maps and ``costs``
    prices. The multiplier is kept in the :data:`REGIONAL_MULTIPLIER_COL` column, so
    clustering can average it like ``capital_cost`` and ``add_extra_components`` can
    price every vintage with it. Returns the carriers the table maps (empty when the
    feature is off).
    """
    if bus_multipliers is None:
        return set()
    reeds_carriers = set(bus_multipliers.columns)
    for carrier in sorted(reeds_carriers & set(n.generators.carrier) & set(costs.index)):
        gens = n.generators.index[n.generators.carrier == carrier]
        buses = n.generators.loc[gens, "bus"]
        n.generators.loc[gens, "capital_cost"] = regional_capital_cost(costs, carrier, buses, bus_multipliers)
        n.generators.loc[gens, REGIONAL_MULTIPLIER_COL] = carrier_multiplier(bus_multipliers, carrier, pd.Index(buses))
        logger.info("Applied ReEDS regional overnight-capex multipliers to %d %s generator(s).", len(gens), carrier)
    return reeds_carriers


def attach_egs(
    n: pypsa.Network,
    costs: pd.DataFrame,
    input_profiles: str,
    carriers: list[str],
    extendable_carriers: dict[str, list[str]],
    egs_config: dict,
):
    """
    Attached STM Calculated wind and solar capacity factor profiles to the
    network.
    """
    car = "EGS"
    if (car not in carriers) and (car not in extendable_carriers["Generator"]):
        return
    add_missing_carriers(n, carriers)
    capital_recovery_period = 25  # Following EGS supply curves by Aljubran et al. (2024)
    discount_rate = 0.07  # load_costs(snakemake.input.tech_costs).loc["geothermal", "wacc_real"]
    drilling_cost = egs_config["drilling_cost"]

    with (
        xr.open_dataset(
            getattr(input_profiles, "specs_egs"),
        ) as ds_specs,
        xr.open_dataset(
            getattr(input_profiles, "profile_egs"),
        ) as ds_profile,
    ):
        # After aggregate_egs runs, the ``sub_id`` dimension contains the
        # simpl-cluster bus IDs already, so it can be used as ``bus_id`` directly.
        df_specs = ds_specs.to_dataframe().reset_index().dropna()
        df_specs = df_specs.rename(columns={"sub_id": "bus_id"})
        df_specs["bus_id"] = df_specs["bus_id"].astype(str)
        df_specs = df_specs.set_index("bus_id")

        # columns must be renamed to refer to the right quantities for pypsa to read it correctly
        logger.info(f"Using {drilling_cost} EGS drilling costs.")
        df_specs = df_specs.rename(
            columns={
                ("advanced_capex_usd_kw" if drilling_cost == "advanced" else "capex_usd_kw"): "capital_cost",
                "avail_capacity_mw": "p_nom_max",
                "fixed_om": "fixed_om",
            },
        )

        # TODO: come up with proper values for these params

        df_specs["capital_cost"] = 1000 * (
            df_specs["capital_cost"] * calculate_annuity(capital_recovery_period, discount_rate) + df_specs["fixed_om"]
        )  # convert and annualize USD/kW to USD/MW-year
        df_specs["efficiency"] = 1.0

        df_specs = df_specs.loc[~(df_specs.index == "nan")]

        seismic_path = getattr(input_profiles, "seismic_exclusion", [])
        if seismic_path:
            seismic_gdf = gpd.read_file(seismic_path).rename(
                columns={"seismic risk": "seismic_risk"},
            )
            egs_buses = df_specs.index.intersection(n.buses.index)
            bus_coords = n.buses.loc[egs_buses, ["x", "y"]]
            bus_gdf = gpd.GeoDataFrame(
                bus_coords,
                geometry=gpd.points_from_xy(bus_coords["x"], bus_coords["y"]),
                crs="EPSG:4326",
            ).to_crs(seismic_gdf.crs)
            bus_with_risk = gpd.sjoin_nearest(
                bus_gdf[["geometry"]],
                seismic_gdf[["geometry", "seismic_risk"]],
                how="left",
            )
            excluded_buses = bus_with_risk[bus_with_risk["seismic_risk"] == 1].index
            df_specs = df_specs[~df_specs.index.isin(excluded_buses)]
            logger.info(
                f"Seismic risk mask excluded {len(excluded_buses)} EGS buses. {len(df_specs)} buses remaining.",
            )

        qualities = egs_config.get("quality", [1])

        for q in qualities:
            suffix = " " + car + f" Q{q}"
            df_q = df_specs[df_specs["Quality"] == q]

            bus_list = df_q.index.values
            capital_cost = df_q["capital_cost"]
            p_nom_max_bus = df_q["p_nom_max"]
            efficiency = df_q["efficiency"]  # for now.

            df_q_profile = ds_profile.sel(Quality=q).to_dataframe().dropna().reset_index()
            df_q_profile = df_q_profile.rename(columns={"sub_id": "bus_id"})
            df_q_profile["bus_id"] = df_q_profile["bus_id"].astype(str)
            bus_profiles = pd.pivot_table(
                df_q_profile,
                columns="bus_id",
                index=["year", "Date"],
                values="capacity_factor",
            )

            # Align bus_profiles to network snapshots.
            # The EGS data has year=float (2030.0) and Date using the
            # investment year (2030-01-01...) at hourly resolution.
            # n.snapshots has period=int (2030) at the network's resolution.
            # Cast the outer level to int and reindex so that:
            #   (a) the float→int type is resolved, and
            #   (b) the hourly profile is downsampled to the network's timestep.
            # This also preserves the per-period production decline since the
            # EGS data already has different CF values for 2030/2040/2050.
            if hasattr(n.snapshots, "levels"):
                bus_profiles.index = bus_profiles.index.set_levels(
                    bus_profiles.index.levels[0].astype(int),
                    level=0,
                )
                bus_profiles = bus_profiles.reindex(n.snapshots)
            bus_profiles = bus_profiles.reindex(columns=bus_list)

            logger.info(
                f"Adding EGS (Resource Quality-{q}) capacity-factor profiles to the network.",
            )

            n.add(
                "Generator",
                bus_list,
                suffix,
                bus=bus_list,
                carrier=car,
                p_nom_extendable=car in extendable_carriers["Generator"],
                p_nom_max=p_nom_max_bus,
                capital_cost=capital_cost,
                efficiency=efficiency,
                p_max_pu=bus_profiles,
                build_year=n.investment_periods[0],
                lifetime=capital_recovery_period,
                land_region=bus_list,
            )


def attach_battery_storage(
    n: pypsa.Network,
    costs: pd.DataFrame,
    plants: pd.DataFrame,
):
    """Attaches Existing Battery Energy Storage Systems To the Network."""
    plants_filt = plants.query("carrier == 'battery' ")
    plants_filt.index = plants_filt.index.astype(str) + "_" + plants_filt.generator_id.astype(str)
    plants_filt.loc[:, "energy_storage_capacity_mwh"] = plants_filt.energy_storage_capacity_mwh.astype(float)
    plants_filt = plants_filt.dropna(subset=["energy_storage_capacity_mwh"])

    logger.info(
        f"Added Batteries as Storage Units to the network.\n{np.round(plants_filt.p_nom.sum() / 1000, 2)} GW Power Capacity \n{np.round(plants_filt.energy_storage_capacity_mwh.sum() / 1000, 2)} GWh Energy Capacity",
    )

    plants_filt = plants_filt.dropna(subset=["energy_storage_capacity_mwh"])
    n.add(  # Adds storage units which can retire economically or at their lifetime
        "StorageUnit",
        plants_filt.index,
        carrier="battery",
        bus=plants_filt.bus_assignment,
        p_nom=plants_filt.p_nom,
        p_nom_max=plants_filt.p_nom,
        p_nom_min=0,
        p_nom_extendable=False,  # Only Allow lifetime retirments for existing BESS
        capital_cost=costs.at["4hr_battery_storage", "opex_fixed_per_kw"] * 1e3,
        max_hours=plants_filt.energy_storage_capacity_mwh / plants_filt.p_nom / 0.85**0.5,
        build_year=plants_filt.build_year,
        lifetime=plants_filt.get("lifetime", costs.at["4hr_battery_storage", "lifetime"]),
        efficiency_store=0.85**0.5,
        efficiency_dispatch=0.85**0.5,
        cyclic_state_of_charge=True,
        cyclic_state_of_charge_per_period=True,  # pypsa v1 flipped this default to False
    )


#: Discharge hours of an existing pumped hydro plant missing from the ReEDS fleet data.
DEFAULT_PHS_HOURS = 24.0


def attach_phs_storage(
    n: pypsa.Network,
    plants: pd.DataFrame,
    cap_existing_psh: str | None = None,
    plant_counties: str | None = None,
):
    """Attach existing pumped hydro storage from EIA prime mover PS units.

    ``cap_existing_psh`` is ReEDS' existing fleet by county (``r``, operational
    capacity [MW], max energy [MWh]) and ``plant_counties`` maps each EIA plant to
    its ReEDS county. A plant discharges for its county's ``max_energy_MWh /
    operational_capacity_MW`` hours, as ReEDS does with ``GSw_HydroPSHDurData``;
    plants without one take :data:`DEFAULT_PHS_HOURS`.
    """
    efficiency_dispatch = 0.894427191
    plants_filt = plants.query(
        "prime_mover_code == 'PS' and bus_assignment in @n.buses.index",
    ).copy()
    plants_filt = plants_filt.dropna(subset=["p_nom"])
    if plants_filt.empty:
        logger.info("No PHS storage units found in powerplants.csv.")
        return

    hours = pd.Series(np.nan, index=plants_filt.index)
    if cap_existing_psh is not None:
        fleet = pd.read_csv(cap_existing_psh).groupby("r")[["operational_capacity_MW", "max_energy_MWh"]].sum()
        county = pd.read_csv(plant_counties).set_index("plant_id_eia").r
        hours = plants_filt.plant_id_eia.map(county).map(fleet.max_energy_MWh / fleet.operational_capacity_MW)
    if hours.isna().any():
        missing = plants_filt[hours.isna()].groupby("plant_name_eia").p_nom.sum()
        logger.warning(
            "No ReEDS storage duration for %d PHS plant(s) (%.0f MW); using %.0f h:\n%s",
            len(missing),
            missing.sum(),
            DEFAULT_PHS_HOURS,
            missing.to_string(),
        )
    hours = hours.fillna(DEFAULT_PHS_HOURS)

    logger.info(
        "Added PHS as Storage Units to the network: %.2f GW, %.1f GWh (%.1f h on average).",
        plants_filt.p_nom.sum() / 1e3,
        (plants_filt.p_nom * hours).sum() / 1e3,
        (plants_filt.p_nom * hours).sum() / plants_filt.p_nom.sum(),
    )

    n.add(
        "StorageUnit",
        plants_filt.index,
        carrier="PHS",
        bus=plants_filt.bus_assignment,
        p_nom=plants_filt.p_nom,
        p_nom_extendable=False,
        build_year=plants_filt.build_year.astype(int),
        lifetime=plants_filt.get("lifetime", np.inf),
        # max_hours is stored energy over p_nom; the ReEDS hours are discharge energy
        max_hours=hours / efficiency_dispatch,
        efficiency_store=efficiency_dispatch,
        efficiency_dispatch=efficiency_dispatch,
        cyclic_state_of_charge=True,
        cyclic_state_of_charge_per_period=True,  # pypsa v1 flipped this default to False
    )


def _parse_eia_plant_ids(value) -> list[int]:
    """Parse the ``eia_plant_id`` cell of the CPUC out-of-state ledger.

    The column is usually a single EIA plant id, but a contract can span
    several physical plants (Hoover is EIA 154 *and* 8902, the NV and AZ
    halves of the same dam) in which case the ids are ``;``-joined. Empty
    cells (Mexico/BC units, pure entitlement rows) yield an empty list.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return []
    ids = []
    for token in str(value).replace(",", ";").split(";"):
        token = token.strip()
        if not token:
            continue
        try:
            ids.append(int(float(token)))
        except ValueError:
            logger.warning(f"Unparseable eia_plant_id token '{token}' in the remote contracted-resource file.")
    return ids


def _servm_region_buses(weights: pd.DataFrame, n: pypsa.Network) -> pd.Series:
    """Map each SERVM region onto the single network bus carrying most of its load.

    ``build_servm_load_weights`` writes a long (bus, servm_region, laf) table; the
    max-LAF bus is the region's load centroid and is where a contracted
    out-of-state resource is attributed. Buses absent from the network (a
    coarser ``{simpl}`` than the weights file was built for) are dropped first.
    """
    w = weights.copy()
    w["bus"] = w["bus"].astype(str)
    w["laf"] = pd.to_numeric(w["laf"], errors="coerce")
    w = w.dropna(subset=["laf"])

    known = w[w["bus"].isin(n.buses.index)]
    if len(known) < len(w):
        logger.warning(
            f"SERVM load weights reference {len(w) - len(known)} bus(es) absent from the network; ignoring them "
            "when picking remote-resource attachment buses.",
        )
    if known.empty:
        raise ValueError(
            "None of the buses in the SERVM load-weights file are present in the network; cannot attribute "
            "remote contracted resources to California buses.",
        )
    # Deterministic tie-break: highest laf, then lexicographically largest bus.
    ranked = known.sort_values(["servm_region", "laf", "bus"])
    return ranked.groupby("servm_region").tail(1).set_index("servm_region")["bus"]


def _carrier_category_maps(tech_map: pd.DataFrame | None) -> tuple[dict, dict]:
    """Build (model carrier -> compare_category, compare_category -> carrier) maps.

    Both come from ``repo_data/CPUC/servm_tech_map.csv`` (``side == "pypsa"``);
    the reverse map keeps the first carrier listed for a category, which the file
    orders so that the canonical model carrier comes first (Gas CC -> CCGT,
    Battery -> battery, ...).
    """
    if tech_map is None or tech_map.empty:
        return {}, {}
    pypsa_side = tech_map[tech_map["side"] == "pypsa"]
    carrier_to_category = dict(zip(pypsa_side["source_category"], pypsa_side["compare_category"], strict=False))
    category_to_carrier: dict[str, str] = {}
    for carrier, category in carrier_to_category.items():
        category_to_carrier.setdefault(category, carrier)
    return carrier_to_category, category_to_carrier


def _cost(costs: pd.DataFrame, carrier: str, field: str, default: float = np.nan) -> float:
    """Look up a cost-table field, tolerating carriers the table does not cover."""
    try:
        return float(costs.at[carrier, field])
    except (KeyError, TypeError, ValueError):
        return default


def _select_remote_constituents(
    row: pd.Series,
    plants_prefilter: pd.DataFrame,
    carrier_to_category: dict,
    category_to_carrier: dict,
) -> tuple[pd.DataFrame, str, str]:
    """Pick the powerplants.csv rows that back one CPUC contract row.

    Returns ``(constituent rows, carrier, note)``. The plant's live generator
    rows are first restricted to those whose model carrier maps to the contract's
    ``compare_category``; within that subset the dominant (max summed ``p_nom``)
    carrier wins. When the plant carries no unit of the contracted category at all
    -- e.g. the 6 MW solar entitlement ``MCFLND_5_MFAUXL1`` pointed at EIA 67498,
    which powerplants.csv knows only as a battery -- the category's canonical
    carrier is used with the whole plant as the techno-economic donor, rather than
    silently converting a solar contract into a battery.
    """
    ids = _parse_eia_plant_ids(row.get("eia_plant_id"))
    live = plants_prefilter[plants_prefilter["plant_id_eia"].isin(ids)]
    if live.empty:
        return live, "", "no_live_units"

    live = live.copy()
    live["compare_category"] = live["carrier"].map(carrier_to_category)
    matched = live[live["compare_category"] == row["compare_category"]]
    if not matched.empty:
        carrier = matched.groupby("carrier")["p_nom"].sum().idxmax()
        return matched[matched["carrier"] == carrier], carrier, "ok"

    carrier = category_to_carrier.get(row["compare_category"])
    if carrier is None:
        carrier = live.groupby("carrier")["p_nom"].sum().idxmax()
    logger.warning(
        f"Remote contracted unit '{row['cpuc_unit_name']}' is categorised '{row['compare_category']}' but EIA plant(s) "
        f"{ids} carry no unit of that category (carriers present: {sorted(set(live['carrier']))}). Attaching it as "
        f"'{carrier}' with the whole plant as the techno-economic donor.",
    )
    return live, carrier, "category_fallback"


def _remote_unit_attributes(
    constituents: pd.DataFrame,
    p_nom: float,
    carrier: str,
    costs: pd.DataFrame,
) -> dict:
    """Capacity-weighted techno-economics for one remote contracted unit."""
    fields = [
        "efficiency",
        "marginal_cost",
        "heat_rate",
        "summer_derate",
        "winter_derate",
        "ramp_limit_up",
        "ramp_limit_down",
        "min_up_time",
        "min_down_time",
        "start_up_cost",
        "fuel_cost",
        "vom",
    ]
    attrs = {field: weighted_avg(constituents, field, "p_nom") for field in fields}

    plant_p_nom = float(constituents["p_nom"].sum())
    scale = (p_nom / plant_p_nom) if plant_p_nom > 0 else 0.0
    # start-up cost is an absolute $/start, so it scales with the contracted share
    attrs["start_up_cost"] = float(np.nan_to_num(attrs["start_up_cost"])) * scale

    min_load = float(constituents["minimum_load_mw"].fillna(0).sum())
    attrs["min_load_pu"] = (min_load / plant_p_nom) if plant_p_nom > 0 else 0.0

    for field, fallback in (
        ("efficiency", _cost(costs, carrier, "efficiency", 1.0)),
        ("marginal_cost", _cost(costs, carrier, "marginal_cost", 0.0)),
        ("heat_rate", _cost(costs, carrier, "heat_rate_mmbtu_per_mwh", 0.0)),
        ("summer_derate", 1.0),
        ("winter_derate", 1.0),
        ("fuel_cost", 0.0),
        ("vom", _cost(costs, carrier, "opex_variable_per_mwh", 0.0)),
    ):
        if pd.isna(attrs[field]):
            attrs[field] = fallback

    build_year = weighted_avg(constituents, "build_year", "p_nom")
    attrs["build_year"] = int(build_year) if not pd.isna(build_year) else 0

    storage_mwh = constituents["energy_storage_capacity_mwh"].astype(float).sum()
    attrs["duration"] = (
        (storage_mwh / plant_p_nom) if (plant_p_nom > 0 and storage_mwh > 0) else DEFAULT_REMOTE_DURATION_H
    )
    return attrs


def _remote_vre_profile(n: pypsa.Network, bus: str, carrier: str) -> pd.Series | None:
    """Per-unit availability for a remote VRE unit attached at ``bus``.

    Preference order: the attachment bus's own profile for that carrier, then the
    mean profile of that carrier across every bus that has one. Returns ``None``
    when the network carries no profile for the carrier at all -- attaching a
    resource with an implicit flat 100 % capacity factor would be worse than
    dropping it.
    """
    profiles = n.generators_t.p_max_pu
    same_carrier = n.generators.index[n.generators.carrier == carrier]
    available = [gen for gen in same_carrier if gen in profiles.columns]
    if not available:
        return None
    own = f"{bus} {carrier}"
    if own in available:
        return profiles[own]
    logger.info(
        f"No {carrier} profile at bus '{bus}'; using the network mean {carrier} profile "
        f"({len(available)} buses) for the remote contracted unit(s) attached there.",
    )
    return profiles[available].mean(axis=1)


def attach_remote_contracted_resources(
    n: pypsa.Network,
    plants_prefilter: pd.DataFrame,
    remote_df: pd.DataFrame,
    weights: pd.DataFrame,
    costs: pd.DataFrame,
    conventional_carriers: list,
    extendable_carriers: dict,
    tech_map: pd.DataFrame | None = None,
    unit_commitment: bool = False,
) -> pd.DataFrame:
    """Attach California's out-of-state CONTRACTED resources at California buses.

    The CPUC ledger attributes ~10.9 GW of physically out-of-state capacity to
    California load regions (Palo Verde's SCE share, LADWP's Intermountain and
    Apex, the Hoover entitlements, ~2 GW of AZ/NV solar and battery contracts,
    ...). A California-scoped run drops those plants in
    :func:`filter_plants_by_region` because they sit outside the model footprint,
    which understates the fleet that actually serves California load. This
    function adds them back as generators / storage units at California buses, at
    their CONTRACTED capacity, with techno-economics taken from the same PUDL
    fleet build (``plants_prefilter``, captured before the regional filter).

    Parameters
    ----------
    n
        Network at the ``elec_s{simpl}_dem`` stage; VRE profiles must already be
        attached (this function copies them for remote VRE contracts).
    plants_prefilter
        ``load_powerplants`` output BEFORE ``filter_plants_by_region``, so the
        out-of-state plants are still present. Retirement and vintage filtering
        has already been applied, and is respected: a contract whose plant has no
        live rows is skipped.
    remote_df
        ``repo_data/CPUC/servm_out_of_state_units.csv``.
    weights
        ``build_servm_load_weights`` output — the (bus, servm_region, laf) table
        that decides which California bus a region's contracts attach to.
    tech_map
        ``repo_data/CPUC/servm_tech_map.csv``, used to reconcile the ledger's
        ``compare_category`` with model carriers.

    Notes
    -----
    Simplifications, all deliberate:

    * ``p_nom`` is ``min(capmax_mw, live plant capacity)`` — a contract can never
      exceed what the physical plant has, and the ledger's contracted share is
      otherwise taken at face value.
    * Remote VRE units borrow the CAPACITY FACTOR PROFILE OF THEIR CALIFORNIA
      ATTACHMENT BUS, not of their physical location. Desert-southwest solar is
      better-correlated with CAISO's own solar than this implies.
    * Remote HYDRO (the Hoover entitlements) is attached as a firm,
      energy-unlimited generator carrying only the EIA-860 seasonal derate. CRSP
      hydrology, Lake Mead elevation and the monthly energy schedules that
      actually bound those entitlements are NOT modelled.
    * Ledger rows with no ``eia_plant_id`` (Mexicali TDM/LR2, Powerex/BC,
      ESJ Baja wind, a few pure entitlement rows) are skipped: they have no PUDL
      techno-economics to inherit and remain in import-machinery territory.
    * Contracts are attached NON-EXTENDABLE. They represent existing contracted
      capacity, not expansion candidates; ``extendable_carriers`` deliberately
      does not make them expandable.

    Returns
    -------
    pd.DataFrame
        One row per ledger row with its disposition (``status``, ``carrier``,
        ``bus``, ``p_nom``), for logging and testing.
    """
    unit_df, summary = build_remote_contracted_units(n, plants_prefilter, remote_df, weights, costs, tech_map)
    if unit_df.empty:
        return summary

    dropped_vre = attach_remote_units(n, unit_df, costs, conventional_carriers, unit_commitment)
    return _finalize_remote_summary(summary, dropped_vre)


def build_remote_contracted_units(
    n: pypsa.Network,
    plants_prefilter: pd.DataFrame,
    remote_df: pd.DataFrame,
    weights: pd.DataFrame,
    costs: pd.DataFrame,
    tech_map: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive the CPUC contracted-unit table without touching the network.

    This is the half of :func:`attach_remote_contracted_resources` that only
    needs data: it resolves each ledger row onto its live ``powerplants.csv``
    rows, derives capacity-weighted techno-economics, and picks the California
    attachment bus (the region's max-LAF bus). In ``imports.representation:
    generator`` the units are attached at an EXTERNAL bus instead, but the
    California bus is still resolved here because remote VRE units borrow that
    bus's capacity-factor profile.

    Returns
    -------
    (unit_df, summary)
        ``unit_df`` is indexed by ``REMOTE_PREFIX + cpuc_unit_name`` and carries
        every attribute the ``n.add`` calls need, plus the physical ``state`` of
        the constituent plants (used to place the unit behind the right external
        zone). ``summary`` is the per-ledger-row disposition table.
    """
    region_bus = _servm_region_buses(weights, n)
    carrier_to_category, category_to_carrier = _carrier_category_maps(tech_map)

    missing_regions = sorted(set(remote_df["servm_region"]) - set(region_bus.index))
    if missing_regions:
        raise ValueError(
            f"SERVM regions {missing_regions} appear in the remote contracted-resource file but have no bus in the "
            "SERVM load-weights table; cannot attribute their contracts to a California bus.",
        )

    records: list[dict] = []
    units: list[dict] = []
    for _, row in remote_df.iterrows():
        name = str(row["cpuc_unit_name"])
        record = {
            "cpuc_unit_name": name,
            "servm_region": row["servm_region"],
            "compare_category": row["compare_category"],
            "capmax_mw": float(row["capmax_mw"]),
            "status": "",
            "carrier": "",
            "bus": "",
            "p_nom": 0.0,
        }
        if not _parse_eia_plant_ids(row.get("eia_plant_id")):
            record["status"] = "skipped_no_eia_id"
            records.append(record)
            continue

        constituents, carrier, note = _select_remote_constituents(
            row,
            plants_prefilter,
            carrier_to_category,
            category_to_carrier,
        )
        if note == "no_live_units":
            logger.info(
                f"Remote contracted unit '{name}' ({record['capmax_mw']:.1f} MW) skipped: EIA plant(s) "
                f"{_parse_eia_plant_ids(row.get('eia_plant_id'))} have no live generator rows in powerplants.csv "
                "(retired, not yet built, or absent from the fleet).",
            )
            record["status"] = "skipped_no_live_units"
            records.append(record)
            continue

        bus = region_bus[row["servm_region"]]
        p_nom = float(min(record["capmax_mw"], constituents["p_nom"].sum()))
        attrs = _remote_unit_attributes(constituents, p_nom, carrier, costs)
        state = _remote_unit_state(constituents)

        record.update(
            {
                "status": "attached" if note == "ok" else "attached_category_fallback",
                "carrier": carrier,
                "bus": bus,
                "p_nom": p_nom,
            },
        )
        records.append(record)
        units.append(
            {"name": REMOTE_PREFIX + name, "carrier": carrier, "bus": bus, "p_nom": p_nom, "state": state, **attrs},
        )

        logger.info(
            f"Remote contracted unit '{name}' -> bus '{bus}' ({row['servm_region']} max-LAF bus), carrier "
            f"'{carrier}', {p_nom:.1f} MW of a contracted {record['capmax_mw']:.1f} MW.",
        )

    summary = pd.DataFrame(records)
    if not units:
        logger.warning("Remote contracted resources enabled but no ledger row could be attached.")
        return pd.DataFrame(), summary

    unit_df = pd.DataFrame(units).set_index("name")
    if unit_df.index.has_duplicates:
        raise ValueError(
            f"Duplicate cpuc_unit_name(s) in the remote contracted-resource file: "
            f"{sorted(unit_df.index[unit_df.index.duplicated()])}",
        )
    return unit_df, summary


def _remote_unit_state(constituents: pd.DataFrame) -> str:
    """Physical state of a contract's constituent plants (dominant by capacity).

    Hoover is the reason this is capacity-weighted rather than a single lookup:
    the contract spans EIA 154 (NV) and 8902 (AZ), two halves of the same dam.
    """
    if "state" not in constituents.columns:
        return ""
    states = constituents.dropna(subset=["state"])
    if states.empty:
        return ""
    return str(states.groupby("state")["p_nom"].sum().idxmax())


def attach_remote_units(
    n: pypsa.Network,
    unit_df: pd.DataFrame,
    costs: pd.DataFrame,
    conventional_carriers: list,
    unit_commitment: bool,
    profiles: pd.DataFrame | None = None,
) -> list[str]:
    """Add a derived contracted-unit table to the network at ``unit_df['bus']``.

    Shared by both import representations: in ``store`` mode the buses are
    California buses and the profiles are derived here; in ``generator`` mode
    ``external_regions`` rewrites ``bus`` to an external bus and supplies the
    profiles that were borrowed at the pre-clustering stage.

    Returns the ledger names dropped for want of a VRE profile.
    """
    add_missing_carriers(n, sorted(set(unit_df["carrier"])))

    batteries = unit_df[unit_df["carrier"] == "battery"]
    vre = unit_df[unit_df["carrier"].isin(VRE_PROFILE_CARRIERS)]
    firm = unit_df.drop(index=batteries.index.union(vre.index))

    _attach_remote_firm(n, firm, costs, conventional_carriers, unit_commitment)
    dropped_vre = _attach_remote_vre(n, vre, costs, profiles=profiles)
    _attach_remote_batteries(n, batteries, costs)
    return dropped_vre


def build_remote_unit_bundle(
    n: pypsa.Network,
    unit_df: pd.DataFrame,
    summary: pd.DataFrame,
    costs: pd.DataFrame,
    conventional_carriers: list,
    unit_commitment: bool,
) -> dict:
    """Serialize the contracted units instead of attaching them.

    Used by ``imports.representation: generator``, where the units belong at an
    external bus that only exists later, in ``add_extra_components``. Everything
    that stage cannot recompute is carried across: the derived unit table, the
    CF profiles borrowed from the (pre-clustering) California buses, and the
    cost table the ``n.add`` calls resolve ``capital_cost``/``lifetime`` from.
    """
    vre = unit_df[unit_df["carrier"].isin(VRE_PROFILE_CARRIERS)]
    profiles, dropped_vre = collect_remote_vre_profiles(n, vre)
    unit_df = unit_df.drop(index=[REMOTE_PREFIX + name for name in dropped_vre], errors="ignore")

    bundle = {
        "units": unit_df,
        "vre_profiles": pd.DataFrame(profiles) if profiles else pd.DataFrame(index=n.snapshots),
        "costs": costs,
        "conventional_carriers": list(conventional_carriers),
        "unit_commitment": bool(unit_commitment),
        "summary": _finalize_remote_summary(summary, dropped_vre),
    }
    logger.info(
        f"Serialized {len(unit_df)} remote contracted unit(s) ({unit_df['p_nom'].sum():.1f} MW) for attachment "
        "behind the model boundary (imports.representation: generator).",
    )
    return bundle


def _finalize_remote_summary(summary: pd.DataFrame, dropped_vre: list[str]) -> pd.DataFrame:
    """Fold the dropped-VRE outcome into the summary and log the totals."""
    if dropped_vre:
        summary.loc[summary["cpuc_unit_name"].isin(dropped_vre), "status"] = "skipped_no_profile"
        summary.loc[summary["cpuc_unit_name"].isin(dropped_vre), "p_nom"] = 0.0

    attached = summary[summary["status"].str.startswith("attached")]
    skipped = summary[~summary["status"].str.startswith("attached")]
    logger.info(
        f"Remote contracted resources: attached {len(attached)} of {len(summary)} CPUC ledger rows, "
        f"{attached['p_nom'].sum():.1f} MW of a contracted {summary['capmax_mw'].sum():.1f} MW.\n"
        f"By carrier [MW]:\n{attached.groupby('carrier')['p_nom'].sum().round(1).to_string()}",
    )
    if not skipped.empty:
        detail = ", ".join(f"{r.cpuc_unit_name} ({r.capmax_mw:.1f} MW, {r.status})" for r in skipped.itertuples())
        logger.warning(
            f"Remote contracted resources: {len(skipped)} ledger row(s) totalling "
            f"{skipped['capmax_mw'].sum():.1f} MW were NOT added to the model: {detail}.",
        )
    return summary


def _attach_remote_firm(
    n: pypsa.Network,
    firm: pd.DataFrame,
    costs: pd.DataFrame,
    conventional_carriers: list,
    unit_commitment: bool,
):
    """Attach firm (thermal, nuclear, geothermal, hydro) remote contracts as generators."""
    if firm.empty:
        return

    committable = bool(unit_commitment) and bool(firm["carrier"].isin(conventional_carriers).any())
    kwargs = {}
    if committable:
        commit_flags = firm["carrier"].isin(conventional_carriers)
        # p_min_pu is a hard must-run on a non-committable generator, so it is
        # only carried for units that are actually committable. The 0.95 factor
        # and the clip to the EIA-860 net ratings mirror attach_conventional_generators.
        p_min_pu = (
            firm["min_load_pu"]
            .clip(upper=np.minimum(firm["summer_derate"], firm["winter_derate"]), lower=0)
            .astype(float)
            .fillna(0)
            .mul(0.95)
            .where(commit_flags, 0.0)
        )
        defaults = n.components["Generator"].defaults["default"]
        kwargs = {
            "committable": commit_flags,
            "p_min_pu": p_min_pu,
            "start_up_cost": firm["start_up_cost"].astype(float).fillna(defaults["start_up_cost"]),
            "min_up_time": firm["min_up_time"].astype(float).fillna(defaults["min_up_time"]),
            "min_down_time": firm["min_down_time"].astype(float).fillna(defaults["min_down_time"]),
            # greenfield planning model: no warm-start commitment obligation
            "up_time_before": 0,
        }

    n.add(
        "Generator",
        firm.index,
        carrier=firm["carrier"],
        bus=firm["bus"],
        p_nom=firm["p_nom"],
        p_nom_min=firm["p_nom"],
        p_nom_extendable=False,
        ramp_limit_up=firm["ramp_limit_up"],
        ramp_limit_down=firm["ramp_limit_down"],
        efficiency=firm["efficiency"].round(3),
        marginal_cost=firm["marginal_cost"],
        capital_cost=firm["carrier"].map(lambda c: _cost(costs, c, "annualized_capex_fom", 0.0)),
        build_year=firm["build_year"].astype(int),
        lifetime=firm["carrier"].map(lambda c: _cost(costs, c, "lifetime", np.inf)),
        **kwargs,
    )
    n.generators.loc[firm.index, "vom_cost"] = firm["vom"]
    n.generators.loc[firm.index, "fuel_cost"] = firm["fuel_cost"]
    n.generators.loc[firm.index, "heat_rate"] = firm["heat_rate"]
    # p_max_pu: the ambient-temperature derate (ambient_derate.apply_ambient_derate)
    # reaches these units in the caller, at their attachment bus


def collect_remote_vre_profiles(n: pypsa.Network, vre: pd.DataFrame) -> tuple[dict[str, pd.Series], list[str]]:
    """Borrow a CF profile per remote VRE unit from its attachment bus.

    Returns ``(profiles, dropped)``; ``dropped`` holds the ledger names for which
    the network carries no profile of that carrier at all.
    """
    profiles: dict[str, pd.Series] = {}
    dropped: list[str] = []
    for name, unit in vre.iterrows():
        profile = _remote_vre_profile(n, unit["bus"], unit["carrier"])
        if profile is None:
            logger.error(
                f"Remote contracted unit '{name}' (carrier '{unit['carrier']}', {unit['p_nom']:.1f} MW) dropped: the "
                "network carries no capacity-factor profile for that carrier, so no availability can be assigned.",
            )
            dropped.append(name[len(REMOTE_PREFIX) :])
            continue
        profiles[name] = profile
    return profiles, dropped


def _attach_remote_vre(
    n: pypsa.Network,
    vre: pd.DataFrame,
    costs: pd.DataFrame,
    profiles: pd.DataFrame | None = None,
) -> list[str]:
    """Attach remote wind/solar contracts, borrowing the attachment bus's CF profile.

    ``profiles`` short-circuits the borrowing: in ``imports.representation:
    generator`` the units land on an external bus that has no profile of its
    own, so the profiles borrowed before clustering are carried in on the
    serialized bundle instead.

    Returns the ledger names that had to be dropped for want of any profile.
    """
    dropped: list[str] = []
    if vre.empty:
        return dropped

    if profiles is None:
        profiles, dropped = collect_remote_vre_profiles(n, vre)
    else:
        profiles = {name: profiles[name] for name in vre.index if name in profiles.columns}

    vre = vre.loc[list(profiles)]
    if vre.empty:
        return dropped

    p_max_pu = pd.DataFrame(profiles).reindex(columns=vre.index)
    p_max_pu = p_max_pu.set_axis(n.snapshots)
    n.add(
        "Generator",
        vre.index,
        carrier=vre["carrier"],
        bus=vre["bus"],
        p_nom=vre["p_nom"],
        p_nom_min=vre["p_nom"],
        p_nom_extendable=False,
        efficiency=1.0,
        marginal_cost=vre["carrier"].map(lambda c: _cost(costs, c, "marginal_cost", 0.0)),
        capital_cost=vre["carrier"].map(lambda c: _cost(costs, c, "annualized_capex_fom", 0.0)),
        build_year=vre["build_year"].astype(int),
        lifetime=vre["carrier"].map(lambda c: _cost(costs, c, "lifetime", np.inf)),
        p_max_pu=p_max_pu,
    )
    return dropped


def _attach_remote_batteries(n: pypsa.Network, batteries: pd.DataFrame, costs: pd.DataFrame):
    """Attach remote battery contracts as non-extendable storage units."""
    if batteries.empty:
        return
    efficiency = 0.85**0.5
    n.add(
        "StorageUnit",
        batteries.index,
        carrier="battery",
        bus=batteries["bus"],
        p_nom=batteries["p_nom"],
        p_nom_max=batteries["p_nom"],
        p_nom_min=0,
        p_nom_extendable=False,
        capital_cost=_cost(costs, "4hr_battery_storage", "opex_fixed_per_kw", 0.0) * 1e3,
        # attach_battery_storage divides the reported duration by the dispatch
        # efficiency so the DELIVERABLE energy matches the reported MWh; mirror it
        # so remote and in-state batteries are sized on the same convention.
        max_hours=batteries["duration"] / efficiency,
        build_year=batteries["build_year"].astype(int),
        lifetime=_cost(costs, "4hr_battery_storage", "lifetime", np.inf),
        efficiency_store=efficiency,
        efficiency_dispatch=efficiency,
        cyclic_state_of_charge=True,
        cyclic_state_of_charge_per_period=True,  # pypsa v1 flipped this default to False
    )


def broadcast_investment_horizons_index(n: pypsa.Network, df: pd.DataFrame):
    """
    Broadcast the index of a dataframe to match the potentially multi-indexed
    investment periods of a PyPSA network.
    """
    sns = n.snapshots
    if not len(df.index) == len(sns):  # if broadcasting is necessary
        df.index = pd.to_datetime(df.index)
        dfs = []
        for planning_horizon in n.investment_periods.to_list():
            period_data = df.copy()
            period_data.index = df.index.map(lambda x: x.replace(year=planning_horizon))
            dfs.append(period_data)
        df = pd.concat(dfs)
        df = pd.merge(
            df,
            sns.to_frame().droplevel(0),
            left_index=True,
            right_index=True,
        ).drop(columns=["period", "timestep"])
        assert len(df.index) == len(sns)
    df.index = sns
    return df


def apply_must_run_ratings(
    n: pypsa.Network,
    plants: pd.DataFrame,
    conventional_carriers: list,
    sns: pd.DatetimeIndex,
):
    """Applies Minimum Loading Capacities only to WECC ADS designated Plants."""
    conv_plants = plants.query("carrier in @conventional_carriers").copy()
    conv_plants.index = "C" + conv_plants.index

    conv_plants.loc[:, "ads_mustrun"] = conv_plants.ads_mustrun.infer_objects(
        copy=False,
    ).fillna(False)

    conv_plants.loc[:, "minimum_load_pu"] = conv_plants.minimum_load_mw / conv_plants.p_nom
    conv_plants.loc[:, "minimum_load_pu"] = (
        conv_plants.minimum_load_pu.clip(
            upper=np.minimum(conv_plants.summer_derate, conv_plants.winter_derate),
            lower=0,
        )
        .astype(float)
        .fillna(0)
    )
    must_run = conv_plants.query("ads_mustrun == True")
    n.generators.loc[must_run.index, "p_min_pu"] = must_run.minimum_load_pu.round(3) * 0.95
    # the ambient derate makes p_max_pu vary hourly, and it can fall below
    # the EIA-860 ratings the minimum load was clipped to above
    clip_p_min_pu_to_p_max_pu(n, must_run.index)


def clean_bus_data(n: pypsa.Network):
    """Drops data from the network that are no longer needed in workflow."""
    col_list = [
        # "Pd",
        "load_dissag",
        "LAF",
        "LAF_state",
    ]
    n.buses = n.buses.drop(columns=[col for col in col_list if col in n.buses])


#: BE hydro units this close to an EIA pumped-storage plant (and closer to it than to any
#: conventional hydro plant) are pumped storage, which BE lists as hydro with a generic profile
HYDRO_PS_SITE_KM = 5.0
#: a BE hydro unit lends its profile to the nearest EIA hydro plant within this distance
#: (BE units sit a median 1.8 km, 90 % within 4.7 km, from the nearest EIA hydro plant)
HYDRO_MATCH_KM = 10.0
#: an EIA hydro plant without a BE unit in reach takes the mean shape of this many nearest units
HYDRO_FALLBACK_UNITS = 5
EARTH_RADIUS_KM = 6371.0


def _nearest_km(sites: pd.DataFrame, points: pd.DataFrame, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Great-circle distance (km) and position in ``sites`` of the ``k`` nearest sites to each point."""
    tree = BallTree(np.radians(sites[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, pos = tree.query(np.radians(points[["lat", "lon"]].to_numpy()), k=k)
    return dist * EARTH_RADIUS_KM, pos


def hydro_profile_shapes(
    hydro_plants: pd.DataFrame,
    be_units: pd.DataFrame,
    be_profiles: pd.DataFrame,
    ps_plants: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Hourly availability (p.u.) of each EIA conventional hydro plant from the Breakthrough profiles.

    Breakthrough Energy (BE) supplies an hourly output profile per hydro unit; EIA-860 supplies
    the fleet. BE units at pumped-storage sites (within ``HYDRO_PS_SITE_KM`` of a plant of
    ``ps_plants`` and closer to it than to any of ``hydro_plants``) are dropped. Every other unit
    lends its shape (output / ``Pmax``, clipped to [0, 1]) to the nearest hydro plant within
    ``HYDRO_MATCH_KM``; a plant takes the ``Pmax``-weighted mean shape of its units, or, with
    none, that of the ``HYDRO_FALLBACK_UNITS`` nearest units.

    ``hydro_plants`` and ``ps_plants`` are indexed by EIA plant id with ``lat``, ``lon``;
    ``be_units`` by BE plant id with ``lat``, ``lon``, ``Pmax``; ``be_profiles`` has one MW column
    per BE unit. Returns the shapes (one column per hydro plant) and the plants that fell back.
    """
    be_units = be_units[be_units.index.isin(be_profiles.columns)].dropna(subset=["lat", "lon"])
    if not ps_plants.empty:
        d_ps, _ = _nearest_km(ps_plants, be_units)
        d_hy, _ = _nearest_km(hydro_plants, be_units)
        at_ps_site = (d_ps[:, 0] < HYDRO_PS_SITE_KM) & (d_ps[:, 0] < d_hy[:, 0])
        if at_ps_site.any():
            logger.info(
                f"Hydro profiles: dropping {at_ps_site.sum()} Breakthrough units "
                f"({be_units.Pmax[at_ps_site].sum() / 1e3:.1f} GW) at pumped-storage sites.",
            )
        be_units = be_units[~at_ps_site]

    output = be_profiles[be_units.index]
    rating = be_units.Pmax.where(be_units.Pmax > 0, output.max())
    shapes = (output / rating).clip(0.0, 1.0).fillna(0.0)
    weights = rating.where(rating > 0, 0.0)

    d_plant, pos = _nearest_km(hydro_plants, be_units)
    owner = pd.Series(hydro_plants.index[pos[:, 0]], index=be_units.index)[d_plant[:, 0] < HYDRO_MATCH_KM]
    matched = shapes[owner.index].mul(weights[owner.index]).T.groupby(owner).sum().T
    matched = matched.div(weights[owner.index].groupby(owner).sum().replace(0, np.nan)).fillna(0.0)

    missing = hydro_plants.index.difference(matched.columns)
    fallback = {}
    if len(missing):
        k = min(HYDRO_FALLBACK_UNITS, len(be_units))
        _, near = _nearest_km(be_units, hydro_plants.loc[missing], k=k)
        for plant, units in zip(missing, near):
            ids = be_units.index[units]
            w = weights[ids]
            fallback[plant] = shapes[ids].mul(w).sum(axis=1) / w.sum() if w.sum() > 0 else shapes[ids].mean(axis=1)
    shapes = pd.concat([matched, pd.DataFrame(fallback, index=shapes.index)], axis=1)
    return shapes[hydro_plants.index], pd.Series(missing, dtype=hydro_plants.index.dtype)


def attach_hydro(
    n: pypsa.Network,
    plants: pd.DataFrame,
    hydro_sites: pd.DataFrame,
    be_plant_fn: str,
    be_bus2sub_fn: str,
    be_sub_fn: str,
    be_profile_fn: str,
) -> None:
    """
    Attach the existing conventional hydro fleet: EIA-860 units, Breakthrough profiles.

    The fleet is the EIA prime mover ``HY`` units of ``plants`` (already filtered by status,
    retirement and region, and matched to buses), one generator per plant and bus with the
    capacity-weighted build year of its units. Pumped storage (``PS``) is a StorageUnit
    (:func:`attach_phs_storage`), so it is not counted here as well. The hourly availability
    comes from the Breakthrough hydro profiles (:func:`hydro_profile_shapes`); ``hydro_sites``
    holds every EIA ``HY`` and ``PS`` unit before the regional filter, so units across the
    footprint's border still mark pumped-storage sites. The Breakthrough unit locations are
    those of their original base-grid substations.
    """
    units = plants.query("prime_mover_code == 'HY' and bus_assignment in @n.buses.index").dropna(subset=["p_nom"])
    units = units[units.p_nom > 0]
    if units.empty:
        logger.info("No conventional hydro units on this network.")
        return
    add_missing_carriers(n, ["hydro"])

    retire_year = units.build_year + units.get("lifetime", np.inf)
    fleet = (
        units.assign(weighted_year=units.build_year * units.p_nom, weighted_retire=retire_year * units.p_nom)
        .groupby(["plant_id_eia", "bus_assignment"])
        .agg(p_nom=("p_nom", "sum"), weighted_year=("weighted_year", "sum"), weighted_retire=("weighted_retire", "sum"))
        .reset_index()
    )
    fleet["build_year"] = (fleet.weighted_year / fleet.p_nom).round().astype(int)
    fleet["lifetime"] = fleet.weighted_retire / fleet.p_nom - fleet.build_year
    fleet.index = "hydro " + fleet.plant_id_eia.astype(str) + " " + fleet.bus_assignment.astype(str)

    def site_coords(code: str) -> pd.DataFrame:
        s = hydro_sites[hydro_sites.prime_mover_code == code]
        return s.groupby("plant_id_eia")[["latitude", "longitude"]].first().set_axis(["lat", "lon"], axis=1).dropna()

    be = pd.read_csv(be_plant_fn, index_col=0)
    be = be[be.type == "hydro"]
    sub_of_bus = pd.read_csv(be_bus2sub_fn, index_col=0).sub_id
    sub = pd.read_csv(be_sub_fn, index_col=0)
    be_units = pd.DataFrame(
        {"lat": be.bus_id.map(sub_of_bus).map(sub.lat), "lon": be.bus_id.map(sub_of_bus).map(sub.lon), "Pmax": be.Pmax},
    )
    be_profiles = pd.read_csv(be_profile_fn, index_col=0, parse_dates=True)
    be_profiles.columns = be_profiles.columns.astype(be_units.index.dtype)

    hydro_plants = site_coords("HY").reindex(fleet.plant_id_eia.unique())
    no_coords = hydro_plants.index[hydro_plants.lat.isna()]
    if len(no_coords):
        logger.warning(f"Dropping {len(no_coords)} hydro plants without coordinates.")
        fleet = fleet[~fleet.plant_id_eia.isin(no_coords)]
        hydro_plants = hydro_plants.dropna()
    shapes, fallback = hydro_profile_shapes(hydro_plants, be_units, be_profiles, site_coords("PS"))

    p_max_pu = shapes[fleet.plant_id_eia].set_axis(fleet.index, axis=1)
    # The Breakthrough profile is the leap year 2016 on its real calendar.
    # It goes onto the model calendar as every weather-driven input does:
    # 29 February takes the 1 March label and 31 December is not used.
    p_max_pu = broadcast_investment_horizons_index(n, lay_on_model_calendar(p_max_pu))

    n.add(
        "Generator",
        fleet.index,
        bus=fleet.bus_assignment,
        p_nom_min=fleet.p_nom,
        p_nom=fleet.p_nom,
        marginal_cost=0,
        p_max_pu=p_max_pu,
        p_nom_extendable=False,
        carrier="hydro",
        weight=1.0,
        build_year=fleet.build_year,
        lifetime=fleet.lifetime,
    )
    cf = (p_max_pu.mean() * fleet.p_nom).sum() / fleet.p_nom.sum()
    fallback_mw = fleet.p_nom[fleet.plant_id_eia.isin(fallback)].sum()
    logger.info(
        f"Added {fleet.p_nom.sum() / 1e3:.1f} GW of EIA hydro in {len(fleet)} plants (capacity factor {cf:.3f}); "
        f"{fallback_mw / 1e3:.2f} GW without a Breakthrough unit within {HYDRO_MATCH_KM:.0f} km "
        f"take the shape of the {HYDRO_FALLBACK_UNITS} nearest units.",
    )


def apply_pudl_fuel_costs(
    n,
    plants,
    pudl_fuel_costs_fn,
):
    # Apply PuDL Fuel Costs for plants where listed
    pudl_fuel_costs = pd.read_csv(pudl_fuel_costs_fn, index_col=0)

    # Check if any of the plants are in the pudl fuel costs
    if not set(plants.index).intersection(pudl_fuel_costs.columns):
        return n

    # Drop any columns that are not in the network
    pudl_fuel_costs.columns = "C" + pudl_fuel_costs.columns
    pudl_fuel_costs = pudl_fuel_costs[[x for x in pudl_fuel_costs.columns if x in n.generators.index]]

    # Apply each plant's own VOM to the fuel costs
    pudl_fuel_costs = pudl_fuel_costs + n.generators.loc[pudl_fuel_costs.columns, "vom_cost"].fillna(0)
    pudl_fuel_costs = broadcast_investment_horizons_index(n, pudl_fuel_costs)

    # drop any data that has been assigned at a coarser resolution
    n.generators_t["marginal_cost"] = n.generators_t["marginal_cost"][
        [x for x in n.generators_t["marginal_cost"] if x not in pudl_fuel_costs]
    ]

    # assign new marginal costs
    n.generators_t["marginal_cost"] = n.generators_t["marginal_cost"].join(
        pudl_fuel_costs,
    )
    logger.info(
        f"Applied PuDL fuel costs to {len(pudl_fuel_costs.columns)} generators.",
    )
    return n


def main(snakemake):
    params = snakemake.params
    interconnection = snakemake.wildcards["interconnect"]

    n = pypsa.Network(snakemake.input.base_network)
    schema_entry = log_network_schema(n, stage="entry")

    regions_onshore = gpd.read_file(snakemake.input.regions_onshore)
    regions_offshore = gpd.read_file(snakemake.input.regions_offshore)
    reeds_shapes = gpd.read_file(snakemake.input.reeds_shapes)
    all_reeds_shapes = gpd.read_file(snakemake.input.all_reeds_shapes)
    reeds_memberships = pd.read_csv(snakemake.input.reeds_memberships)

    costs = load_costs(snakemake.input.tech_costs, params.costs)
    # In the simplify-early DAG this network comes from aggregate_to_substations,
    # whose assign_line_lengths already folded lines.length_factor into `length`.
    # Passing the factor again here would compound it (25% CAPEX inflation on
    # every line) — the pre-refactor pipeline applied it exactly once.
    # DECISION (user, 2026-08-18): keep length_factor=1.0 here so this stage
    # never edits the length data. NOTE: these capital costs only reach the
    # solve on the TAMU (line-preserving) network; under the reeds transport
    # model, lines/DC links are dropped at clustering and ITL link costs are
    # rebuilt from the ReEDS distance-cost tables (see deltas ledger DL-1/DL-2).
    # With lines.regional_costs the cost comes from the region/voltage-resolved
    # unit cost stored in aggregate_to_substations, priced per great-circle km
    # of the current buses, so `length` is not touched either way.
    update_transmission_costs(
        n,
        costs,
        length_factor=1.0,
        regional=snakemake.config["lines"].get("regional_costs", True),
    )

    renewable_carriers = set(params.renewable_carriers)
    extendable_carriers = params.extendable_carriers
    conventional_carriers = params.conventional_carriers

    plants = load_powerplants(
        snakemake.input["powerplants"],
        n.investment_periods,
        interconnect=interconnection,
        honor_planned_retirements=snakemake.config["electricity"].get("honor_planned_retirements", True),
    )
    # retirement as ReEDS sets it; the fleet data are of the year its latest unit came online
    data_year = int(plants.loc[plants.operational_status == "existing", "build_year"].max())
    plants["lifetime"] = unit_lifetimes(plants, costs, data_year)

    # California's out-of-state CONTRACTED resources are physically outside a
    # CA-scoped footprint, so filter_plants_by_region below drops them. Stash the
    # (small) slice of the fleet the CPUC ledger points at BEFORE that filter runs;
    # attach_remote_contracted_resources adds them back at CA buses later.
    remote_contracted = dict(getattr(params, "remote_contracted", None) or {})
    imports_representation = getattr(params, "imports_representation", "store") or "store"
    remote_df = None
    plants_prefilter = None
    if remote_contracted.get("enable", False):
        remote_df = pd.read_csv(snakemake.input["remote_resources"])
        remote_ids = {pid for value in remote_df["eia_plant_id"] for pid in _parse_eia_plant_ids(value)}
        plants_prefilter = plants[plants["plant_id_eia"].isin(remote_ids)].copy()

    # every hydro and pumped-storage site, before the regional filter, to tell the
    # Breakthrough hydro units at pumped-storage sites apart (attach_hydro)
    hydro_sites = plants.loc[
        plants.prime_mover_code.isin(["HY", "PS"]),
        ["plant_id_eia", "prime_mover_code", "latitude", "longitude"],
    ]

    # A run scoped with model_topology.include tiles regions over the footprint only;
    # the seam-plant fallback in filter_plants_by_region must then be distance-bounded.
    include_filter = snakemake.config.get("model_topology", {}).get("include") or {}
    plants = filter_plants_by_region(
        plants,
        regions_onshore,
        regions_offshore,
        reeds_shapes,
        all_reeds_shapes,
        reeds_memberships,
        footprint_scoped=bool(include_filter),
    )
    # Match plants to SUBSTATIONS (bus2sub carries master's own bus set, every
    # row, un-deduplicated) and map the result through busmap_s{simpl}, instead
    # of matching to this network's {simpl} cluster CENTROIDS — see
    # _match_plants_through_busmap for why the centroid match crosses ReEDS
    # zone boundaries.
    plants = match_plant_to_bus(
        n,
        plants,
        bus_locations=pd.read_csv(snakemake.input.bus2sub),
        busmap=pd.read_csv(snakemake.input.busmap_s, dtype=str),
    )

    attach_egs(
        n,
        costs,
        snakemake.input,
        renewable_carriers,
        extendable_carriers,
        snakemake.config["renewable"]["EGS"],
    )

    attach_conventional_generators(
        n,
        costs,
        plants,
        conventional_carriers,
        extendable_carriers,
        renewable_carriers,
        unit_commitment=params.conventional["unit_commitment"],
    )
    # Temperature-dependent forced-outage derate of thermal units:
    # p_max_pu(t) = 1 - FOR(T_bus(t)), at the {simpl} bus, before clustering.
    ambient_temperature, _ = load_bus_temperature(snakemake.input.ambient_temperature)
    ambient_settings = ambient_derate_settings(params.conventional)
    outage_curves = load_outage_curves(snakemake.input.outage_curves)

    def ambient_derate():
        return apply_ambient_derate(
            n,
            ambient_temperature,
            ambient_settings,
            outage_curves,
            broadcast_investment_horizons_index,
        )

    ambient_derate()

    if params.conventional.get("must_run", False):
        # TODO (@ktehranchi): In the future the plants that are must-run should
        # not be clustered and instead retire according to lifetime
        apply_must_run_ratings(
            n,
            plants,
            conventional_carriers,
            n.snapshots,
        )

    attach_battery_storage(
        n,
        costs,
        plants,
    )
    attach_phs_storage(
        n,
        plants,
        snakemake.input.cap_existing_psh,
        snakemake.input.existing_psh_counties,
    )

    interconnection_carriers = attach_wind_and_solar(
        n,
        costs,
        snakemake.input,
        renewable_carriers,
        extendable_carriers,
        snakemake.config,
    )
    renewable_carriers = list(
        set(snakemake.config["electricity"]["renewable_carriers"]).intersection(
            {"onwind", "solar", "offwind", "offwind_floating"},
        ),
    )
    attach_renewable_capacities_to_atlite(
        n,
        plants,
        renewable_carriers,
    )

    attach_hydro(
        n,
        plants,
        hydro_sites,
        be_plant_fn=snakemake.input.hydro_breakthrough_plant,
        be_bus2sub_fn=snakemake.input.hydro_breakthrough_bus2sub,
        be_sub_fn=snakemake.input.hydro_breakthrough_sub,
        be_profile_fn=snakemake.input.hydro_breakthrough,
    )

    # Runs last among the attach_* steps: remote VRE contracts copy the
    # capacity-factor profile of their California attachment bus, which only
    # exists once attach_wind_and_solar has run.
    #
    # `imports.representation: generator` moves these units BEHIND the model
    # boundary, so they must not be added here — add_extra_components attaches
    # them at the external import buses instead. The bundle output is declared
    # unconditionally by the rule, so a sentinel is written when there is
    # nothing to hand over.
    remote_bundle = None
    if remote_df is not None:
        unit_df, summary = build_remote_contracted_units(
            n,
            plants_prefilter,
            remote_df,
            pd.read_csv(snakemake.input["servm_load_weights"]),
            costs,
            tech_map=pd.read_csv(snakemake.input["servm_tech_map"]),
        )
        if unit_df.empty:
            pass
        elif imports_representation == "generator":
            remote_bundle = build_remote_unit_bundle(
                n,
                unit_df,
                summary,
                costs,
                conventional_carriers,
                params.conventional["unit_commitment"],
            )
        else:
            dropped_vre = attach_remote_units(
                n,
                unit_df,
                costs,
                conventional_carriers,
                params.conventional["unit_commitment"],
            )
            _finalize_remote_summary(summary, dropped_vre)
        # firm remote units take the derate of their attachment bus
        ambient_derate()

    update_p_nom_max(n)

    # Regional capital costs. Carriers mapped in costs.regional_multipliers get the
    # ReEDS county overnight-capex multiplier (FOM untouched); every other carrier
    # keeps the EIA state-level locational multiplier below.
    bus_multipliers = build_bus_multipliers(
        n,
        params.costs.get("regional_multipliers"),
        snakemake.input.get("reg_cap_cost_diff"),
        snakemake.input.get("county_shapes"),
    )
    reeds_carriers = apply_regional_multipliers(n, costs, bus_multipliers)

    # Wind/solar priced with the ReEDS per-site interconnection cost take their
    # regional differentiation from it, as in ReEDS; the EIA state multiplier would
    # also rebuild capital_cost from the uniform ATB value and drop that cost.
    for carrier, multiplier_data in const.CAPEX_LOCATIONAL_MULTIPLIER.items():
        if carrier in interconnection_carriers:
            logger.info("%s carries the ReEDS interconnection cost; skipping its EIA state multiplier.", carrier)
            continue
        if carrier in reeds_carriers or n.generators.query(f"carrier == '{carrier}'").empty:
            continue
        multiplier_file = snakemake.input[f"gen_cost_mult_{multiplier_data}"]
        df_multiplier = pd.read_csv(multiplier_file)
        df_multiplier = clean_locational_multiplier(df_multiplier)
        update_capital_costs(n, carrier, costs, df_multiplier)

    if params.conventional["dynamic_fuel_price"].get("enable", False):
        logger.info("Applying dynamic fuel pricing to conventional generators")
        if params.conventional["dynamic_fuel_price"]["wholesale"]:
            assert params.eia_api, "Must provide EIA API key for dynamic fuel pricing"

            dynamic_fuel_prices = {
                "OCGT": {
                    "state": "state_ng_fuel_prices",
                    "balancing_area": "ba_ng_fuel_prices",  # name of file in snakefile
                },
                "CCGT": {
                    "state": "state_ng_fuel_prices",
                    "balancing_area": "ba_ng_fuel_prices",
                },
                "coal": {"state": "state_coal_fuel_prices"},
            }

            # NOTE: Must go from most to least coarse data (ie. state then ba) to apply the
            # data correctly!
            for carrier, prices in dynamic_fuel_prices.items():
                for area in ("state", "reeds_zone", "balancing_area"):
                    # check if data is supplied for the area
                    try:
                        datafile = prices[area]
                    except KeyError:
                        continue
                    # if data should exist, try to read it in
                    try:
                        df = pd.read_csv(
                            snakemake.input[datafile],
                            index_col="snapshot",
                        )
                        if df.empty:
                            logger.warning(f"No data provided for {datafile}")
                            continue
                    except KeyError:
                        logger.warning(f"Can not find dynamic price file {datafile}")
                        continue

                    vom = costs.at[carrier, "opex_variable_per_mwh"]

                    apply_dynamic_pricing(
                        n=n,
                        carrier=carrier,
                        geography=area,
                        df=df,
                        vom=vom,
                    )
                    logger.info(
                        f"Applied dynamic price data for {carrier} from {datafile}",
                    )

        if params.conventional["dynamic_fuel_price"]["pudl"]:
            n = apply_pudl_fuel_costs(n, plants, snakemake.input["pudl_fuel_costs"])

    # fix p_nom_min for extendable generators
    # The "- 0.001" is just to avoid numerical issues
    n.generators["p_nom_min"] = n.generators.apply(
        lambda x: (x["p_nom"] - 0.001) if (x["p_nom_extendable"] and x["p_nom_min"] == 0) else x["p_nom_min"],
        axis=1,
    )

    output_folder = os.path.dirname(snakemake.output.network) + "/base_network"
    export_network_for_gis_mapping(n, output_folder)

    clean_bus_data(n)
    sanitize_carriers(n, snakemake.config)
    n.meta = snakemake.config

    log_network_schema(n, stage="exit", baseline=schema_entry)
    # n.export_to_netcdf(snakemake.output.network)
    pickle.dump(n, open(snakemake.output.network, "wb"))

    # Always written, even when it holds nothing: snakemake requires every
    # declared output to exist.
    pickle.dump(remote_bundle, open(snakemake.output.remote_units, "wb"))


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake("add_electricity", interconnect="western")
    configure_logging(snakemake)
    main(snakemake)
