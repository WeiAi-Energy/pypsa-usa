"""
Solves optimal operation and capacity for a network with the option to
iteratively optimize while updating line reactances.

This script is used for optimizing the electrical network as well as the
sector coupled network.

Description
-----------

Total annual system costs are minimised with PyPSA. The full formulation of the
linear optimal power flow (plus investment planning
is provided in the
`documentation of PyPSA <https://pypsa.readthedocs.io/en/latest/optimal_power_flow.html#linear-optimal-power-flow>`_.

The optimization is based on the :func:`network.optimize` function.
Additionally, some extra constraints specified in :mod:`solve_network` are added.

.. note::

    The rules ``solve_elec_networks`` and ``solve_sector_networks`` run
    the workflow for all scenarios in the configuration file (``scenario:``)
    based on the rule :mod:`solve_network`.
"""

import logging

import numpy as np
import pandas as pd
import pypsa
import yaml
from _helpers import (
    configure_logging,
    log_network_schema,
    update_config_from_wildcards,
)
from constants import HOURS_PER_YEAR
from opts.bidirectional_link import add_bidirectional_link_constraints
from opts.capacity_copies import add_capacity_copies
from opts.growth import add_growth_limits
from opts.interchange import add_interchange_constraints
from opts.interfaces import add_interface_transmission_limits
from opts.land import add_land_use_constraints
from opts.line_upgrades import (
    add_line_upgrade_constraints,
    attach_line_upgrades,
    correct_iterated_objective,
    store_line_upgrades,
)
from opts.policy import (
    add_regional_co2limit,
    add_RPS_constraints,
    add_RPS_constraints_sector,
    add_technology_capacity_target_constraints,
    apply_forced_retirements,
)
from opts.ramp_limits import drop_ineffective_ramp_limits
from opts.representative_periods import META_KEY as REPRESENTATIVE_PERIODS_META_KEY
from opts.representative_periods import add_representative_period_constraints, representative_periods_metadata
from opts.reserves import (
    add_ERM_constraints,
    store_ERM_duals,
)
from opts.sector import (
    add_cooling_heat_pump_constraints,
    add_demand_response_constraint,
    add_ev_generation_constraint,
    add_fossil_generation_constraint,
    add_gas_storage_contraction_constraints,
    add_gshp_capacity_constraint,
    add_ng_import_export_limits,
    add_sector_co2_constraints,
    add_sector_demand_response_constraints,
    add_water_heater_tank_constraints,
)
from opts.sssc import add_period_sssc_constraints, store_period_sssc_capacity
from opts.transmission import (
    add_period_transmission_limits,
    mark_staged_transmission,
    store_period_transmission_capacity,
)

logger_gurobi = logging.getLogger("gurobipy")
logger_gurobi.propagate = False

logger = logging.getLogger(__name__)
logging.getLogger("pypsa.network.power_flow").setLevel(logging.WARNING)


def prepare_network(n, solve_opts=None):
    if "clip_p_max_pu" in solve_opts:
        df = n.generators_t.p_max_pu
        n.generators_t.p_max_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)
        df = n.generators_t.p_min_pu
        n.generators_t.p_min_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)

        df = n.links_t.p_max_pu
        n.links_t.p_max_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)
        df = n.links_t.p_min_pu
        n.links_t.p_min_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)

        df = n.storage_units_t.inflow
        n.storage_units_t.inflow = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)
    load_shedding = solve_opts.get("load_shedding")
    if load_shedding:
        # intersect between macroeconomic and surveybased willingness to pay
        # http://journal.frontiersin.org/article/10.3389/fenrg.2015.00055/full
        # TODO: retrieve color and nice name from config
        logger.warning("Adding load shedding generators.")
        n.add("Carrier", "load", color="#dd2e23", nice_name="Load shedding")
        buses_i = n.buses.query("carrier == 'AC'").index
        if not np.isscalar(load_shedding):
            # TODO: do not scale via sign attribute (use Eur/MWh instead of Eur/kWh)
            load_shedding = 1e2  # Eur/kWh

        n.add(
            "Generator",
            buses_i,
            " load",
            bus=buses_i,
            carrier="load",
            sign=1e-3,  # Adjust sign to measure p and p_nom in kW instead of MW
            marginal_cost=load_shedding,  # Eur/kWh
            p_nom=1e9,  # kW
        )

    if solve_opts.get("noisy_costs"):  ##random noise to costs of generators
        for t in n.components:
            if "marginal_cost" in t.static:
                t.static["marginal_cost"] += 1e-2 + 2e-3 * (np.random.random(len(t.static)) - 0.5)

        for t in (n.components[c] for c in ["Line", "Link"]):
            t.static["capital_cost"] += (1e-1 + 2e-2 * (np.random.random(len(t.static)) - 0.5)) * t.static["length"]

    if solve_opts.get("nhours"):
        nhours = solve_opts["nhours"]
        # Get first nhours for each level of the multi-index
        first_nhours = pd.MultiIndex.from_tuples(
            [
                snap
                for year in n.snapshots.get_level_values(0).unique()
                for snap in n.snapshots[n.snapshots.get_level_values(0) == year][:nhours]
            ],
            names=n.snapshots.names,
        )
        n.set_snapshots(first_nhours)
        n.snapshot_weightings[:] = HOURS_PER_YEAR / nhours

    # on the final dispatch bounds: ramp limits of 0 (no data) and those that cannot bind -> none
    drop_ineffective_ramp_limits(n)

    return n


def extra_functionality(n, snapshots):
    """
    Collects supplementary constraints which will be passed to
    ``pypsa.optimization.optimize``.

    If you want to enforce additional custom constraints, this is a good
    location to add them. The arguments ``opts`` and
    ``snakemake.config`` are expected to be attached to the network.
    """
    opts = n.opts
    config = n.config
    sector_enabled = "sector" in opts

    # Make snakemake available in function scope if it exists in global scope
    global_snakemake = globals().get("snakemake")

    # Representative periods: storage cycles within each period, no ramping between periods
    if representative_periods_metadata(n):
        if sector_enabled:
            raise NotImplementedError("Representative periods support electricity-only networks only.")
        add_representative_period_constraints(n, snapshots)

    # Define constraint application functions in a registry
    # Each function should take network and necessary parameters
    constraint_registry = {
        "RPS": lambda: (
            add_RPS_constraints(n, config, global_snakemake) if n.generators.p_nom_extendable.any() else None
        ),
        "REM": lambda: add_regional_co2limit(n, config) if n.generators.p_nom_extendable.any() else None,
        "ERM": lambda: (
            add_ERM_constraints(n, snapshots, config, global_snakemake) if n.generators.p_nom_extendable.any() else None
        ),
        "TCT": lambda: (
            add_technology_capacity_target_constraints(n, config) if n.generators.p_nom_extendable.any() else None
        ),
    }

    # Some constraints have different logic for sector networks
    if sector_enabled:
        constraint_registry["RPS"] = lambda: (
            add_RPS_constraints_sector(n, config, global_snakemake) if n.generators.p_nom_extendable.any() else None
        )
        constraint_registry["REM"] = lambda: (
            add_sector_co2_constraints(n, config) if n.generators.p_nom_extendable.any() else None
        )

    # Apply constraints based on options
    for opt in opts:
        if opt in constraint_registry:
            constraint_registry[opt]()

    # Always apply land use constraints
    add_land_use_constraints(n)

    # Per-carrier limits on the new builds of each investment period (`costs: max_growth`)
    add_growth_limits(n, config)

    # Always apply bidirectional link constraints
    add_bidirectional_link_constraints(n)

    # Apply demand response if configured
    dr_config = config["electricity"].get("demand_response", {})
    if dr_config:
        add_demand_response_constraint(n, config, sector_enabled)

    # Apply interchange constraints if configured
    if config["electricity"].get("imports", {}).get("enable", False):
        if config["electricity"].get("imports", {}).get("volume_limit", False):
            add_interchange_constraints(n, config, "imports", sector_enabled)

    # Apply interchange constraints if configured
    if config["electricity"].get("exports", {}).get("enable", False):
        if config["electricity"].get("exports", {}).get("volume_limit", False):
            add_interchange_constraints(n, config, "exports", sector_enabled)

    # Per-period transmission capacities and ll limits (networks with several investment periods)
    add_period_transmission_limits(n, snapshots)

    # Per-period SSSC capacities (`lines: sssc`), limited by the per-period line capacities above
    add_period_sssc_constraints(n, snapshots)

    # Reconductoring and DLR investment (`lines: reconductoring`, `lines: dlr`); widens the
    # flow limits of every period, so after the per-period transmission constraints above
    add_line_upgrade_constraints(n, snapshots)

    # Apply aggregate interface transmission limits if configured
    if config["model_topology"].get("interface_transmission_limits", False):
        add_interface_transmission_limits(n, global_snakemake.input.interface_limits)

    # Apply sector-specific constraints if sector is enabled
    if sector_enabled:
        # Heat pump constraints
        add_cooling_heat_pump_constraints(n, config)

        # Apply GSHP capacity constraint if urban/rural not split
        if not config["sector"]["service_sector"].get("split_urban_rural", False):
            add_gshp_capacity_constraint(n, config, global_snakemake)

        # Natural gas import/export constraints
        if config["sector"]["natural_gas"].get("imports", False):
            add_ng_import_export_limits(n, config)

        # A contracting gas storage keeps its injection at least as large as its other parts
        if config["sector"]["natural_gas"].get("infra_contraction", False):
            add_gas_storage_contraction_constraints(n)

        # Water heater tanks are sized to their heaters
        add_water_heater_tank_constraints(n)

        # EV generation constraints
        if config["sector"]["transport_sector"].get("ev_policy", {}):
            add_ev_generation_constraint(n, config, global_snakemake)

        # Sector demand response constraints
        add_sector_demand_response_constraints(n, config)

        # Fossil generation constraints
        add_fossil_generation_constraint(n, config)

    # Last, once every constraint is in place: one copy of each capacity variable per
    # representative period, which shortens the capacity columns of the barrier's A D A'
    if config["solving"]["options"].get("capacity_copies", True) and representative_periods_metadata(n):
        add_capacity_copies(n, snapshots)


# optional `solving.options` passed on to optimize_transmission_expansion_iteratively
# when set; pypsa-bill's defaults apply otherwise
ITERATION_OPTIONS = (
    "msq_threshold",
    "cost_threshold",
    "proximal_weight",
    "proximal_adaptive",
    "proximal_ceiling",
    "sensitivity_tolerance",
    "capacity_tolerance",
)


def run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **kwargs):
    """Initiate the correct type of pypsa.optimize function."""
    if rolling_horizon:
        kwargs["horizon"] = cf_solving.get("horizon", 365)
        kwargs["overlap"] = cf_solving.get("overlap", 0)
        n.optimize.optimize_with_rolling_horizon(**kwargs)
        status, condition = "", ""
    elif skip_iterations:
        status, condition = n.optimize(**kwargs)
    else:
        # pypsa-bill: `iteration_method` is `fp` (fixed point) or `slp` (sequential
        # LP with an adaptive proximal term, a QP per iteration); the iteration
        # stops once both `msq_threshold` and `cost_threshold` are met
        kwargs["method"] = cf_solving.get("iteration_method", "slp")
        kwargs["track_iterations"] = cf_solving.get("track_iterations", False)
        kwargs["max_iterations"] = cf_solving.get("max_iterations", 6)
        for key in ITERATION_OPTIONS:
            if key in cf_solving:
                kwargs[key] = cf_solving[key]
        status, condition = n.optimize.optimize_transmission_expansion_iteratively(
            **kwargs,
        )
        # the final solve's lines were charged at capital_cost, their uprate included;
        # charge the uprate at its reconductoring cost
        correct_iterated_objective(n, kwargs.get("snapshots"))

    if status != "ok" and not rolling_horizon:
        logger.warning(
            f"Solving status '{status}' with termination condition '{condition}'",
        )
    if "infeasible" in condition:
        n.model.print_infeasibilities()
        raise RuntimeError("Solving status 'infeasible'")


# Lower bounds the myopic loop raises to what earlier horizons built (see
# carry_transmission_forward); restored after the last horizon, so that downstream they
# keep meaning "before expansion"
CARRIED_MINIMA = {"Line": ["s_nom_min", "sssc_nom_min"], "Link": ["p_nom_min"]}


def _stash_original_nominal(n: pypsa.Network) -> None:
    """Snapshot the pre-solve p_nom / e_nom into `*_initial` once, on first call.

    PyPSA's statistics use `n.components[c].static[p_nom]` as the "installed" baseline. The
    myopic freeze loop overwrites p_nom with p_nom_opt between horizons, which
    erases the original baseline. Stashing it lets us restore it after the
    final horizon so downstream tools can recover (p_nom_opt - p_nom_initial)
    as "what was actually built across all horizons". The transmission minima of
    CARRIED_MINIMA are stashed likewise.
    """
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        attr = "e_nom" if c.name == "Store" else "p_nom"
        col = f"{attr}_initial"
        if col not in c.static.columns:
            c.static[col] = c.static[attr]
    for name, attrs in CARRIED_MINIMA.items():
        static = n.components[name].static
        for attr in attrs:
            if attr in static.columns and f"{attr}_initial" not in static.columns:
                static[f"{attr}_initial"] = static[attr]


def _restore_original_nominal(n: pypsa.Network) -> None:
    """Restore stashed pre-solve p_nom / e_nom (and transmission minima) so statistics see original baseline."""
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        attr = "e_nom" if c.name == "Store" else "p_nom"
        col = f"{attr}_initial"
        if col in c.static.columns:
            c.static[attr] = c.static[col]
    for name, attrs in CARRIED_MINIMA.items():
        static = n.components[name].static
        for attr in attrs:
            col = f"{attr}_initial"
            if col in static.columns:
                static[attr] = static[col]
                static.drop(columns=col, inplace=True)


def _carried_links(n: pypsa.Network) -> pd.Index:
    """Transmission links that grow from horizon to horizon like lines (``p_nom_staged``, see mark_staged_transmission)."""
    links = n.links
    if links.empty or "p_nom_staged" not in links:
        return pd.Index([])
    return links.index[links.p_nom_staged.fillna(False).astype(bool).to_numpy()]


def carry_transmission_forward(n: pypsa.Network) -> None:
    """
    Keep what a myopic horizon built in AC lines, SSSCs and transmission links for the next.

    They stay extendable, with their minimum raised to the capacity built so far, so that
    their capacity never decreases from one horizon to the next while it can still grow.
    Transmission links are left out of freeze_prior_periods for that reason.
    """
    lines = n.lines
    ext = lines.s_nom_extendable.astype(bool)
    lines.loc[ext, "s_nom_min"] = lines.loc[ext, ["s_nom_min", "s_nom_opt"]].max(axis=1)
    if "sssc_nom_extendable" in lines and "sssc_nom_opt" in lines:
        sssc = lines.sssc_nom_extendable.fillna(False).astype(bool)
        built = lines.loc[sssc, "sssc_nom_opt"].astype(float).fillna(0.0)
        lines.loc[sssc, "sssc_nom_min"] = np.maximum(lines.loc[sssc, "sssc_nom_min"].astype(float), built)
    links = _carried_links(n)
    links = links[n.links.loc[links, "p_nom_extendable"].astype(bool).to_numpy()]
    n.links.loc[links, "p_nom_min"] = n.links.loc[links, ["p_nom_min", "p_nom_opt"]].max(axis=1)


def store_myopic_period_columns(n: pypsa.Network, period: int) -> None:
    """
    Copy the solved line upgrades and SSSCs of a myopic horizon to the columns of its period.

    A perfect-foresight solve writes ``<attr>_<period>_opt`` for its earlier periods; a myopic
    horizon solves one period and writes ``<attr>_opt``, which the next horizon overwrites.
    The summary reads each period from these columns. Generators and storage get theirs as
    well (``p_nom_<period>_opt``, ``e_nom_<period>_opt``): existing plants may retire from one
    horizon to the next.
    """
    lines = n.lines
    active = n.components["Line"].get_active_assets(investment_period=period).reindex(lines.index, fill_value=False)
    for attr in ("s_nom_uprate", "reconductored", "reconductor_cost", "dlr_capacity", "dlr_cost", "sssc_nom"):
        if f"{attr}_opt" in lines:
            lines[f"{attr}_{period}_opt"] = lines[f"{attr}_opt"].where(active, 0.0)
    for name, attr in (("Generator", "p_nom"), ("StorageUnit", "p_nom"), ("Store", "e_nom")):
        c = n.components[name]
        if c.static.empty or f"{attr}_opt" not in c.static:
            continue
        on = c.get_active_assets(investment_period=period).reindex(c.static.index, fill_value=False)
        c.static[f"{attr}_{period}_opt"] = c.static[f"{attr}_opt"].where(on, 0.0)


def freeze_prior_periods(n: pypsa.Network, prior_period: int):
    renewable_carriers = set(n.config["electricity"].get("renewable_carriers", []))
    economic = n.config["electricity"].get("retirement", "technical") == "economic"
    carried = _carried_links(n)
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        # empty components carry an int64 index under pypsa v1, which breaks .str
        if c.static.empty:
            continue
        attr = "e_nom" if c.name == "Store" else "p_nom"

        # transmission links keep expanding like lines (carry_transmission_forward)
        prior = (c.static.build_year <= prior_period) & ~c.static.index.isin(carried)
        # Only assets explicitly tagged "existing" in their name (split out by
        # split_retirement_gens in add_extra_components.py) AND not on a renewable
        # carrier are eligible for economic retirement, and only with
        # `retirement: economic`. Renewables, and every asset under technical
        # retirement, attrite via lifetime, not economics.
        existing = c.static.index.str.contains("existing", case=False, na=False)
        not_renewable = ~c.static["carrier"].isin(renewable_carriers)
        retirable = prior & existing & not_renewable & economic

        # lock in the optimized capacity from the prior period as the starting point
        # for the next period — without this, p_nom still holds the pre-solve value
        # (e.g. 0 for a new-build), so the next period's dispatch constraints would
        # see the wrong installed capacity
        c.static.loc[prior, attr] = c.static.loc[prior, attr + "_opt"]

        # freeze all prior-period assets by default; the optimizer cannot add more
        # capacity through assets that have already been built
        c.static.loc[prior, attr + "_extendable"] = False

        # "existing" vintage assets carry p_nom_min=0 already (set by the split in
        # add_extra_components.py), so flipping them back to extendable lets the
        # optimizer retire them by shrinking p_nom toward zero; p_nom_max is capped
        # at the locked-in capacity so no new capacity can be added through this asset
        c.static.loc[retirable, attr + "_extendable"] = True
        c.static.loc[retirable, attr + "_max"] = c.static.loc[retirable, attr]


def solve_network(n, config, solving, opts="", **kwargs):
    set_of_options = solving["solver"]["options"]
    cf_solving = solving["options"]

    foresight = snakemake.params.foresight
    kwargs["multi_investment_periods"] = True

    kwargs["solver_options"] = dict(solving["solver_options"][set_of_options]) if set_of_options else {}
    kwargs["solver_name"] = solving["solver"]["name"]
    # Gurobi's presolve substitutes the capacity copies back (x_k = x); without aggregation
    # they stay and the barrier factor is about a quarter as large
    if (
        cf_solving.get("capacity_copies", True)
        and representative_periods_metadata(n)
        and kwargs["solver_name"] == "gurobi"
        and not any(k.lower() == "aggregate" for k in kwargs["solver_options"])
    ):
        kwargs["solver_options"]["Aggregate"] = 0
        logger.info("Capacity copies: Gurobi presolve aggregation off (Aggregate=0).")
    kwargs["extra_functionality"] = extra_functionality
    kwargs["transmission_losses"] = cf_solving.get("transmission_losses", False)
    kwargs["linearized_unit_commitment"] = cf_solving.get(
        "linearized_unit_commitment",
        False,
    )
    kwargs["assign_all_duals"] = cf_solving.get("assign_all_duals", False)
    # the cost of existing capacity stays out of the LP (n.objective_constant): as a
    # fixed variable it puts a bound of ~1e11 into the model
    kwargs["include_objective_constant"] = False

    sns_portion = cf_solving.get("snapshot_portion", None)
    if sns_portion:
        logger.info(f"Optimizing over snapshots from {sns_portion['start']} to {sns_portion['end']}")
        sns_portion = pd.date_range(start=sns_portion["start"], end=sns_portion["end"], freq="h")
        sns = n.snapshots
        sns_portion = sns[sns.get_level_values(1).isin(sns_portion)]
        sns_portion.name = "snapshot"
        kwargs["snapshots"] = sns_portion

    rolling_horizon = cf_solving.pop("rolling_horizon", False)
    skip_iterations = cf_solving.pop("skip_iterations", False)
    if not n.lines.s_nom_extendable.any():
        skip_iterations = True
        logger.info("No expandable lines found. Skipping iterative solving.")

    # add to network for additional_constraints
    n.config = config
    n.opts = opts

    # pypsa-bill: AC lines and AC/DC links get one capacity per investment period in a
    # perfect-foresight solve over several periods
    mark_staged_transmission(n)

    match foresight:
        case "perfect":
            run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **kwargs)
            store_period_transmission_capacity(n, n.investment_periods)
            store_period_sssc_capacity(n, n.investment_periods)
            store_line_upgrades(n)
        case "myopic":
            _stash_original_nominal(n)
            for i, planning_horizon in enumerate(n.investment_periods):
                sns_horizon = n.snapshots[n.snapshots.get_level_values(0) == planning_horizon]
                kwargs["snapshots"] = sns_horizon

                if "TCT" in opts:
                    apply_forced_retirements(n, planning_horizon, config)

                run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **kwargs)
                store_period_transmission_capacity(n, [planning_horizon])
                # the next horizon starts from the reconductoring, DLR and new build so far
                store_line_upgrades(n)
                store_myopic_period_columns(n, planning_horizon)
                # lines, SSSCs and transmission links are not frozen between horizons; keep
                # what is built, so that their capacity does not decrease
                carry_transmission_forward(n)

                logger.info(f"Preparing brownfield from {planning_horizon}")
                freeze_prior_periods(n, planning_horizon)
            # Restore the pre-solve p_nom/e_nom baseline so downstream statistics
            # and plots can compute (p_nom_opt - p_nom) = what was actually built
            # across the myopic horizons. Without this, the inter-period freeze
            # leaves p_nom == p_nom_opt and the "new capacity" signal is zero.
            _restore_original_nominal(n)
        case _:
            raise ValueError(f"Invalid foresight option: '{foresight}'. Must be 'perfect' or 'myopic'.")

    return n


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "solve_network",
            interconnect="eastern",
            simpl="120",
            clusters="6m",
            ll="v1.0",
            opts="1h-TCT",
            sector="E-G",
            planning_horizons="2030",
        )
    configure_logging(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    opts = snakemake.wildcards.opts
    opts = [o for o in opts.split("-") if o != ""]
    solve_opts = snakemake.params.solving["options"]

    # sector specific co2 options
    if snakemake.wildcards.sector != "E":
        opts.append("sector")

    np.random.seed(solve_opts.get("seed", 123))

    n = pypsa.Network(snakemake.input.network)
    schema_entry = log_network_schema(n, stage="entry")
    representative_meta = representative_periods_metadata(n)

    n = prepare_network(
        n,
        solve_opts,
    )

    # measured from today's s_nom, so attach before any solve changes it
    if snakemake.input.get("line_upgrade_classes"):
        lines_cfg = snakemake.config["lines"]
        attach_line_upgrades(
            n,
            classes=pd.read_csv(snakemake.input.line_upgrade_classes, index_col=[0, 1]),
            per_line=pd.read_csv(snakemake.input.line_upgrade_lines, index_col=0),
            hourly=pd.read_parquet(snakemake.input.line_upgrade_hourly),
            reconductor=bool(lines_cfg.get("reconductoring", {}).get("enable", False)),
            dlr=bool(lines_cfg.get("dlr", {}).get("enable", False)),
        )

    n = solve_network(
        n,
        config=snakemake.config,
        solving=snakemake.params.solving,
        opts=opts,
        log_fn=snakemake.log.solver,
    )

    if "ERM" in opts:
        store_ERM_duals(n)

    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    if representative_meta:
        n.meta[REPRESENTATIVE_PERIODS_META_KEY] = representative_meta
    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output[0])
    with open(snakemake.output.config, "w") as file:
        yaml.dump(
            n.meta,
            file,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )
