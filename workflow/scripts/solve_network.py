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

import functools
import logging
import re
import time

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
    CARRY_TOLERANCE,
    add_line_upgrade_constraints,
    attach_line_upgrades,
    correct_iterated_objective,
    reconductoring_cost_per_mw,
    store_line_upgrades,
)
from opts.merge_fixed import merge_fixed_assets, split_merged_assets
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
from opts.small_limits import drop_small_dispatch_limits
from opts.sssc import add_period_sssc_constraints, store_period_sssc_capacity
from opts.state_rec import STATE_REC_META_KEY, store_state_rec_results
from opts.transmission import (
    add_period_transmission_limits,
    impedance_fixed_lines,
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

    # Limits of small carried plants in snapshots of low availability: no tiny right-hand sides
    drop_small_dispatch_limits(n)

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
    options = config["solving"]["options"]
    if options.get("capacity_copies", True) and representative_periods_metadata(n):
        add_capacity_copies(
            n,
            snapshots,
            storage=options.get("capacity_copies_storage", True),
            bounded=options.get("capacity_copies_bounded", True),
        )


# seconds between two attempts to reach the Gurobi token server, and in total before giving up
LICENSE_RETRY_INTERVAL = 60
LICENSE_RETRY_LIMIT = 3600


def retry_gurobi_license() -> None:
    """
    Make linopy wait for a Gurobi token server that cannot be reached.

    Every solve opens a new Gurobi environment, so without this a short outage of the
    server ends a run of many solves. Only the failed connection is retried, with the
    written model kept; any other error (an expired license, no tokens left) is raised.
    """
    import gurobipy
    from linopy.solvers import Gurobi

    resolve_env = Gurobi._resolve_env
    if hasattr(resolve_env, "__wrapped__"):  # already done
        return

    @functools.wraps(resolve_env)
    def resolve_env_with_retry(self, *args, **kwargs):
        start = time.monotonic()
        while True:
            try:
                return resolve_env(self, *args, **kwargs)
            except gurobipy.GurobiError as error:
                waited = time.monotonic() - start
                if "failed to connect to token server" not in str(error).lower() or waited >= LICENSE_RETRY_LIMIT:
                    raise
                logger.warning(
                    f"{error} Trying again in {LICENSE_RETRY_INTERVAL} s "
                    f"({waited:.0f} s of at most {LICENSE_RETRY_LIMIT} s waited).",
                )
            time.sleep(LICENSE_RETRY_INTERVAL)

    Gurobi._resolve_env = resolve_env_with_retry


# optional `solving.options` passed on to optimize_transmission_expansion_iteratively
# when set; pypsa-bill's defaults apply otherwise
ITERATION_OPTIONS = (
    "msq_threshold",
    "cost_threshold",
    "proximal_weight",
    "proximal_adaptive",
    "proximal_ceiling",
    "proximal_form",
    "sensitivity_tolerance",
    "capacity_tolerance",
    "final_capacity_box",
)


def run_optimize(n, rolling_horizon, skip_iterations, cf_solving, warm_start=False, **kwargs):
    """
    Initiate the correct type of pypsa.optimize function.

    ``warm_start`` starts the iterative transmission expansion from the impedances and SSSC
    ratings its previous run left on the lines (the next horizon of a myopic solve).
    """
    if rolling_horizon:
        kwargs["horizon"] = cf_solving.get("horizon", 365)
        kwargs["overlap"] = cf_solving.get("overlap", 0)
        n.optimize.optimize_with_rolling_horizon(**kwargs)
        status, condition = "", ""
    elif skip_iterations:
        status, condition = n.optimize(**kwargs)
    else:
        # pypsa-bill: `iteration_method` is `fp` (fixed point) or `slp` (sequential
        # LP with an adaptive proximal term, see `proximal_form`); the iteration
        # stops once both `msq_threshold` and `cost_threshold` are met
        kwargs["method"] = cf_solving.get("iteration_method", "slp")
        kwargs["track_iterations"] = cf_solving.get("track_iterations", False)
        kwargs["max_iterations"] = cf_solving.get("max_iterations", 6)
        for key in ITERATION_OPTIONS:
            if key in cf_solving:
                kwargs[key] = cf_solving[key]
        if warm_start:
            kwargs["warm_start"] = True
        # in periods without new circuits the impedance cannot change: the slp iterations
        # neither linearise it nor damp it, and iterate only the line ratings (SSSC terms)
        fixed = impedance_fixed_lines(n, kwargs.get("snapshots", n.snapshots))
        if not fixed.empty:
            kwargs["fixed_impedance"] = fixed
        # the rating of a reconductorable line rises at its reconductoring cost: the
        # proximal term on the ratings weights its steps with that, not the capital cost
        rating_cost = reconductoring_cost_per_mw(n)
        if not rating_cost.empty:
            kwargs["rating_cost"] = rating_cost
            ratio = rating_cost / n.lines.capital_cost.reindex(rating_cost.index)
            ratio = ratio[ratio.notna() & np.isfinite(ratio)]
            logger.info(
                "Proximal term on the ratings of %d lines at their reconductoring cost per MW "
                "of uprate: %s of the capital cost (10/50/90 %%).",
                len(rating_cost),
                ", ".join(f"{q:.3g}" for q in ratio.quantile([0.1, 0.5, 0.9])) if len(ratio) else "n/a",
            )
        try:
            status, condition = n.optimize.optimize_transmission_expansion_iteratively(
                **kwargs,
            )
        except RuntimeError:
            # an infeasible iteration raises before the infeasible model reaches the
            # branch below
            diagnose_infeasibility(n)
            raise
        # the final solve's lines were charged at capital_cost, their uprate included;
        # charge the uprate at its reconductoring cost. A boxed final solve (final_capacity_box)
        # keeps the lines extendable and charges them as the iterations do.
        if getattr(n, "final_solve", "fixed") != "boxed":
            correct_iterated_objective(n, kwargs.get("snapshots"))

    if status != "ok" and not rolling_horizon:
        logger.warning(
            f"Solving status '{status}' with termination condition '{condition}'",
        )
    if "infeasible" in condition:
        diagnose_infeasibility(n)
        raise RuntimeError("Solving status 'infeasible'")
    return status, condition


# seconds Gurobi may spend on the irreducible infeasible subsystem of an infeasible model
IIS_TIME_LIMIT = 1800


def diagnose_infeasibility(n: pypsa.Network, ilp_path: str | None = None) -> None:
    """
    Log an irreducible infeasible subsystem (IIS) of the infeasible model on ``n``.

    Gurobi only, within IIS_TIME_LIMIT. Logs the constraints and the variable bounds of the
    IIS by their linopy names and writes the whole IIS to ``ilp_path`` (Gurobi's .ilp
    format; by default next to the solver log). Never raises: the caller raises the
    original error after it.
    """
    model = getattr(n, "model", None)
    solver_model = getattr(model, "solver_model", None)
    try:
        import gurobipy
    except ImportError:
        return
    if not isinstance(solver_model, gurobipy.Model):
        logger.error("Infeasible model; no Gurobi model to compute an IIS on.")
        return
    try:
        solver_model.Params.TimeLimit = IIS_TIME_LIMIT
        logger.error(f"Infeasible model: computing an IIS (at most {IIS_TIME_LIMIT} s).")
        solver_model.computeIIS()
        if ilp_path is None:
            log = solver_model.Params.LogFile
            ilp_path = (log.rsplit(".", 1)[0] if log else "infeasible") + "_iis.ilp"
        solver_model.write(ilp_path)
        constraints = [c for c in solver_model.getConstrs() if c.IISConstr]
        bounds = [v for v in solver_model.getVars() if v.IISLB or v.IISUB]
        logger.error(
            f"IIS: {len(constraints)} constraints and {len(bounds)} variable bounds, written to {ilp_path}",
        )

        def label(name):
            """Linopy names Gurobi's variables x<label> and constraints c<label>."""
            return int(name[1:]) if name[1:].isdigit() else None

        found = [x for x in (label(c.ConstrName) for c in constraints[:300]) if x is not None]
        if found:
            logger.error("IIS constraints:\n" + model.constraints.format_labels(found))
        for var in bounds[:300]:
            x = label(var.VarName)
            where = var.VarName if x is None else model.variables.format_labels([x]).strip()
            kind = " and ".join(k for k, on in (("lower", var.IISLB), ("upper", var.IISUB)) if on)
            logger.error(f"IIS {kind} bound: {where}  [lb {var.LB:g}, ub {var.UB:g}]")
    except Exception as err:  # diagnostics must not hide the infeasibility
        logger.error(f"Could not compute an IIS: {err!r}")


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
    lines.loc[ext, "s_nom_min"] = _raised_floor(lines.loc[ext, "s_nom_min"], lines.loc[ext, "s_nom_opt"])
    if "sssc_nom_extendable" in lines and "sssc_nom_opt" in lines:
        sssc = lines.sssc_nom_extendable.fillna(False).astype(bool)
        built = lines.loc[sssc, "sssc_nom_opt"].astype(float).fillna(0.0)
        floor = _raised_floor(lines.loc[sssc, "sssc_nom_min"], built)
        # at most the SSSC's share of the line's own floor: a line that grew less than
        # CARRY_TOLERANCE keeps its floor while its SSSC, built at that share, is carried;
        # the next final solve fixes the line at its floor and could not hold the SSSC
        if "sssc_nom_max_pu" in lines:
            line_floor = lines.loc[sssc, "s_nom_min"].where(ext[sssc], lines.loc[sssc, "s_nom"]).astype(float)
            cap = lines.loc[sssc, "sssc_nom_max_pu"].astype(float) * line_floor
            floor = floor.where(~(floor > cap), cap)
        lines.loc[sssc, "sssc_nom_min"] = floor
    links = _carried_links(n)
    links = links[n.links.loc[links, "p_nom_extendable"].astype(bool).to_numpy()]
    n.links.loc[links, "p_nom_min"] = _raised_floor(n.links.loc[links, "p_nom_min"], n.links.loc[links, "p_nom_opt"])


def _raised_floor(floor: pd.Series, built: pd.Series) -> pd.Series:
    """
    ``floor`` raised to ``built`` where that is at least CARRY_TOLERANCE more.

    What a barrier solve without crossover leaves above the floor of a capacity it does not
    expand (~1e-6 MW) is not carried: as a floor of the next horizon it would be a bound of
    that size, and a floor a little above what the next final solve fixes the capacity at.
    """
    floor = floor.astype(float)
    built = built.astype(float).fillna(0.0)
    return floor.where(built - floor < CARRY_TOLERANCE, built)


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


# columns pypsa-bill's track_iterations writes per iteration: branch capacities
# (``s_nom_opt_<i>``, ``p_nom_<period>_opt_<i>``) and global constraint duals (``mu_<i>``)
_ITERATION_BRANCH_COLUMN = re.compile(r"^((?:s_nom|p_nom)(?:_\d{4})?_opt)_(\d+)$")
_ITERATION_MU_COLUMN = re.compile(r"^(mu)_(\d+)$")


def tag_iteration_columns(n: pypsa.Network, horizon: int) -> None:
    """
    Add the myopic horizon to the per-iteration columns of ``track_iterations``.

    Each horizon's iterative solve writes the same names (``s_nom_opt_1``, ``mu_1``, ...):
    the next horizon would overwrite the branch columns and, renaming ``mu`` to an existing
    ``mu_<i>``, duplicate the global constraint columns. Renamed to ``<col>_iter<i>_h<horizon>``.
    """
    for c, pattern in (
        *((name, _ITERATION_BRANCH_COLUMN) for name in n.branch_components),
        ("GlobalConstraint", _ITERATION_MU_COLUMN),
    ):
        static = n.components[c].static
        renames = {
            col: f"{m.group(1)}_iter{m.group(2)}_h{horizon}" for col in static.columns if (m := pattern.match(col))
        }
        if renames:
            n.components[c].static = static.rename(columns=renames)


def economically_retirable(n: pypsa.Network, c) -> pd.Series:
    """
    Assets of ``c`` that freeze_prior_periods leaves extendable once built, so that they can retire.

    Only assets explicitly tagged "existing" in their name (split out by
    split_retirement_gens in add_extra_components.py) AND not on a renewable carrier are
    eligible for economic retirement, and only with `retirement: economic`. Renewables,
    and every asset under technical retirement, attrite via lifetime, not economics.
    Transmission links keep expanding like lines (carry_transmission_forward).
    """
    static = c.static
    renewable_carriers = set(n.config["electricity"].get("renewable_carriers", []))
    economic = n.config["electricity"].get("retirement", "technical") == "economic"
    existing = static.index.str.contains("existing", case=False, na=False)
    not_renewable = ~static["carrier"].isin(renewable_carriers)
    return pd.Series(existing & not_renewable & economic & ~static.index.isin(_carried_links(n)), index=static.index)


def freeze_prior_periods(n: pypsa.Network, prior_period: int):
    carried = _carried_links(n)
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        # empty components carry an int64 index under pypsa v1, which breaks .str
        if c.static.empty:
            continue
        attr = "e_nom" if c.name == "Store" else "p_nom"

        # transmission links keep expanding like lines (carry_transmission_forward)
        prior = (c.static.build_year <= prior_period) & ~c.static.index.isin(carried)
        retirable = prior & economically_retirable(n, c)

        # lock in the optimized capacity from the prior period as the starting point
        # for the next period 鈥?without this, p_nom still holds the pre-solve value
        # (e.g. 0 for a new-build), so the next period's dispatch constraints would
        # see the wrong installed capacity. A capacity below CARRY_TOLERANCE is what a
        # barrier solve without crossover leaves on an asset it does not build (~1e-6 MW),
        # and it is dropped: carried, every such asset would keep its dispatch columns in
        # every snapshot of the next horizon. On the myopic 3072-county quick test, carrying
        # every capacity left the 2040 solves with 1.9M columns after presolve instead of
        # 1.3M (dropping below 0.1 MW), 15% more nonzeros and 8% more barrier work, at the
        # same iteration counts, all optimal: the tiny bounds did not stall the barrier.
        # Most of those columns are the ~1e-6 MW leftovers; dropping below 0.1 MW instead of
        # CARRY_TOLERANCE removed only ~26k more (thinly spread new storage)
        built = c.static.loc[prior, attr + "_opt"].astype(float)
        c.static.loc[prior, attr] = built.where(built >= CARRY_TOLERANCE, 0.0)

        # freeze all prior-period assets by default; the optimizer cannot add more
        # capacity through assets that have already been built
        c.static.loc[prior, attr + "_extendable"] = False

        # "existing" vintage assets carry p_nom_min=0 already (set by the split in
        # add_extra_components.py), so flipping them back to extendable lets the
        # optimizer retire them by shrinking p_nom toward zero; p_nom_max is capped
        # at the locked-in capacity so no new capacity can be added through this asset
        c.static.loc[retirable, attr + "_extendable"] = True
        c.static.loc[retirable, attr + "_max"] = c.static.loc[retirable, attr]


def export_failed_horizon(n: pypsa.Network, period: int) -> None:
    """Export ``n`` next to the solved network as ``<name>_failed_<period>.nc``; never raises."""
    output = getattr(globals().get("snakemake"), "output", None)
    path = getattr(output, "network", None) if output is not None else None
    if not isinstance(path, str):
        return
    target = path.rsplit(".", 1)[0] + f"_failed_{period}.nc"
    try:
        n.export_to_netcdf(target)
        logger.error(f"Horizon {period} failed; the network it failed with is in {target}.")
    except Exception as err:
        logger.error(f"Could not export the failed horizon {period}: {err!r}")


# n.meta key of the per-horizon record of a myopic solve (objectives, status, iteration log)
MYOPIC_META_KEY = "myopic_horizons"


def _pre_solve(static: pd.DataFrame, attr: str) -> pd.Series:
    """Capacity before the optimisation: ``<attr>_initial`` where the myopic loop stashed it."""
    col = f"{attr}_initial" if f"{attr}_initial" in static else attr
    return static[col].astype(float)


def objective_to_cost_table(n: pypsa.Network, period: int, lines_fixed: bool) -> float:
    """
    What summary.system_costs counts in ``period`` beyond the objective of its myopic horizon, discounted.

    The cost table charges in every period an asset is active the capacity built above the
    capacity before the optimisation, the fixed O&M of the existing plants
    economically_retirable leaves extendable, and all line upgrades and SSSCs. A horizon's
    model differs: it leaves out what earlier horizons built (frozen assets, lines and DC links
    above their carried minimum, fixed SSSCs), and charges the branches and existing plants
    it keeps extendable on all their capacity (``include_objective_constant: false``).
    Reconductoring, DLR and extendable SSSCs are charged on all their capacity in both.

    Called after the horizon's solve, before store_line_upgrades, carry_transmission_forward and
    freeze_prior_periods. ``lines_fixed``: the final solve of the iterative expansion fixed
    the lines and DC links and charged them above their minimum.
    """
    weight = float(n.investment_period_weightings.objective[period])
    total = 0.0
    for name in ("Generator", "StorageUnit", "Store", "Link"):
        c = n.components[name]
        static = c.static
        if static.empty:
            continue
        attr = "e_nom" if name == "Store" else "p_nom"
        active = c.get_active_assets(investment_period=period).reindex(static.index, fill_value=False)
        cost = static.capital_cost.astype(float)
        capacity = static[f"{attr}_opt"].astype(float)
        ext = static[f"{attr}_extendable"].astype(bool)
        existing = pd.Series(static.index.str.contains(" existing", regex=False), index=static.index)
        table = (capacity - _pre_solve(static, attr)).clip(lower=0.0)
        table += capacity.where(existing & economically_retirable(n, c), 0.0)
        model = capacity.where(ext, 0.0)
        if name == "Link" and lines_fixed:
            dc = ext & (static.carrier == "DC")
            model[dc] = capacity[dc] - static.loc[dc, "p_nom_min"].astype(float)
        total += float(((table - model) * cost * active).sum())

    lines = n.lines
    if not lines.empty:
        active = n.components["Line"].get_active_assets(investment_period=period).reindex(lines.index, fill_value=False)
        cost = lines.capital_cost.astype(float)
        capacity = lines.s_nom_opt.astype(float)
        if "s_nom_upgrade_base" in lines:
            base = lines.s_nom_upgrade_base.astype(float)
        else:
            base = _pre_solve(lines, "s_nom_min")
        uprate = lines.get("s_nom_uprate_opt", pd.Series(0.0, index=lines.index)).astype(float).fillna(0.0)
        table = (capacity - base - uprate).clip(lower=0.0)
        ext = lines.s_nom_extendable.astype(bool)
        if lines_fixed:
            # pypsa-bill charges above s_nom_min, correct_iterated_objective takes off the
            # uprate added since the last horizon
            state = getattr(n, "line_upgrade_state", None) or {}
            built = state.get("uprate", pd.Series(0.0, index=lines.index)).reindex(lines.index).fillna(0.0)
            model = capacity - lines.s_nom_min.astype(float) - (uprate - built).clip(lower=0.0)
        else:
            # PyPSA charges s_nom, opts.line_upgrades takes off the uprate
            model = capacity - uprate
        model = model.where(ext, 0.0)
        line_costs = (table - model) * cost
        if "sssc_nom_opt" in lines and "capital_cost_sssc" in lines:
            fixed = ~lines.get("sssc_nom_extendable", pd.Series(False, index=lines.index)).fillna(False).astype(bool)
            sssc = lines.sssc_nom_opt.astype(float).fillna(0.0).where(fixed, 0.0)
            line_costs += sssc * lines.capital_cost_sssc.astype(float).fillna(0.0)
        total += float((line_costs * active).sum())
    return weight * total


def _plain(value):
    """``value`` as JSON for n.meta (NaN as None)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return str(value)


def record_myopic_horizon(n: pypsa.Network, status: str, condition: str, adjustment: float) -> dict:
    """
    The record of a solved myopic horizon, kept in ``n.meta`` (exported with the network).

    ``objective`` is that of the horizon's model, ``cost_table_adjustment`` what
    objective_to_cost_table adds to it, ``total`` their sum, the horizon's discounted cost as
    the cost table counts it; ``iterations`` the iteration log of the transmission expansion.
    """
    objective = float(n.objective)
    log = getattr(n, "iteration_log", None)
    iterations = []
    if isinstance(log, pd.DataFrame) and not log.empty:
        iterations = [{"iteration": _plain(i), **{k: _plain(v) for k, v in row.items()}} for i, row in log.iterrows()]
    return {
        "status": str(status),
        "condition": str(condition),
        "objective": objective,
        "objective_constant": float(n.objective_constant),
        "cost_table_adjustment": float(adjustment),
        "total": objective + float(adjustment),
        "iterations": iterations,
    }


def finish_myopic_records(n: pypsa.Network, records: dict, logs: dict) -> None:
    """
    Store the per-horizon records and set the objective of the whole myopic solve.

    ``n.objective`` becomes the sum of the horizons' totals, which the ``in_objective``
    rows of summary.system_costs sum to as for a perfect-foresight solve; the adjustments
    move to ``n.objective_constant``. ``n.iteration_log`` gets the logs of all horizons,
    with the period as first index level.
    """
    if not records:
        return
    n.meta[MYOPIC_META_KEY] = {str(period): record for period, record in records.items()}
    n._objective = sum(r["total"] for r in records.values())
    n._objective_constant = sum(r["objective_constant"] - r["cost_table_adjustment"] for r in records.values())
    logs = {p: log for p, log in logs.items() if isinstance(log, pd.DataFrame) and not log.empty}
    if logs:
        n.iteration_log = pd.concat(logs, names=["period"])
    summary = pd.DataFrame(records).T[["status", "objective", "cost_table_adjustment", "total"]]
    logger.info(f"Myopic horizons (discounted objectives):\n{summary.to_string()}")


# seconds pypsa-bill's search for short KVL cycles may take per sub-network
# (`solving: options: cycle_basis_time_budget`; pypsa-bill's own default is 300)
CYCLE_BASIS_TIME_BUDGET = 100.0


def configure_cycle_basis(n: pypsa.Network, cf_solving: dict, cache_dir: str | None = None) -> None:
    """
    Set the time budget and the disk cache of pypsa-bill's cycle basis search for ``n``.

    The search shortens the cycles of the voltage law, which keeps the barrier factor
    sparse; on the 3072-county network the Eastern Interconnection takes ~270 s of the
    default 300 s. A smaller budget returns the best basis found so far, and so does a
    search that runs out of time: then the basis depends on the speed of the machine, and
    two runs (or two cases) get different, equivalent voltage law rows, which changes the
    barrier's path (up to ~10% of its work on the 3072-county quick test) and the
    degenerate parts of the solution. With ``cache_dir`` the first search on a topology
    is written there and every later run on it reads that basis back, without searching.
    Stock PyPSA has no such search, and the settings are ignored.
    """
    try:
        from pypsa.cycle_basis import CycleBasisConfig, configure_network
    except ImportError:
        return
    budget = float(cf_solving.get("cycle_basis_time_budget", CYCLE_BASIS_TIME_BUDGET))
    try:
        config = CycleBasisConfig(time_budget=budget, cache_dir=cache_dir)
    except TypeError:  # a pypsa-bill without the disk cache
        config = CycleBasisConfig(time_budget=budget)
    configure_network(n, config)
    logger.info(f"Cycle basis search: at most {budget:g} s per sub-network; cache {cache_dir}.")


def solve_network(n, config, solving, opts="", **kwargs):
    set_of_options = solving["solver"]["options"]
    cf_solving = solving["options"]

    foresight = snakemake.params.foresight
    kwargs["multi_investment_periods"] = True

    kwargs["solver_options"] = dict(solving["solver_options"][set_of_options]) if set_of_options else {}
    kwargs["solver_name"] = solving["solver"]["name"]
    if kwargs["solver_name"] == "gurobi":
        retry_gurobi_license()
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

    # identical fixed assets of one bus solved as one in each myopic horizon (opts.merge_fixed);
    # a rolling horizon links each window to the dispatch of the one before by asset
    merge_fixed = bool(cf_solving.get("merge_fixed_assets", True))
    if merge_fixed and foresight == "myopic" and rolling_horizon:
        logger.info("merge_fixed_assets does not act with a rolling horizon.")
    merge_fixed = merge_fixed and foresight == "myopic" and not rolling_horizon

    # add to network for additional_constraints
    n.config = config
    n.opts = opts

    # only a path from the rule: tests that mock snakemake would get a mock attribute here
    cache_dir = getattr(getattr(globals().get("snakemake"), "params", None), "cycle_basis_cache", None)
    configure_cycle_basis(n, cf_solving, cache_dir=cache_dir if isinstance(cache_dir, str) else None)

    # pypsa-bill: AC lines and AC/DC links get one capacity per investment period in a
    # perfect-foresight solve over several periods
    mark_staged_transmission(n)

    match foresight:
        case "perfect":
            run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **kwargs)
            if "ERM" in opts:
                store_ERM_duals(n, kwargs.get("snapshots"))
            store_state_rec_results(n)
            store_period_transmission_capacity(n, n.investment_periods)
            store_period_sssc_capacity(n, n.investment_periods)
            store_line_upgrades(n)
        case "myopic":
            _stash_original_nominal(n)
            records, logs = {}, {}
            for i, planning_horizon in enumerate(n.investment_periods):
                sns_horizon = n.snapshots[n.snapshots.get_level_values(0) == planning_horizon]
                kwargs["snapshots"] = sns_horizon

                if "TCT" in opts:
                    apply_forced_retirements(n, planning_horizon, config)

                # after the forced retirements, which the members keep when they are put back
                merged = merge_fixed_assets(n, planning_horizon, sns_horizon, config, opts) if merge_fixed else None

                # a later horizon's transmission expansion starts from the impedances and
                # SSSC ratings of the last one, whose build its lines keep (s_nom_min)
                if hasattr(n, "iteration_log"):
                    del n.iteration_log
                try:
                    status, condition = run_optimize(
                        n,
                        rolling_horizon,
                        skip_iterations,
                        cf_solving,
                        warm_start=i > 0,
                        **kwargs,
                    )
                except RuntimeError:
                    # keep the state the horizon failed in (what earlier horizons built,
                    # the carried minima) for analysis without solving them again
                    split_merged_assets(n, merged, solved=False)
                    export_failed_horizon(n, planning_horizon)
                    raise
                # the members back with their share of the merged dispatch, before anything
                # reads the components (the duals stored below come from the model)
                split_merged_assets(n, merged)
                # n.model is replaced by the next horizon's, so store this horizon's duals now
                if "ERM" in opts:
                    store_ERM_duals(n, sns_horizon)
                store_state_rec_results(n)
                if cf_solving.get("track_iterations", False):
                    tag_iteration_columns(n, planning_horizon)
                adjustment = objective_to_cost_table(
                    n,
                    planning_horizon,
                    lines_fixed=not (
                        rolling_horizon or skip_iterations or getattr(n, "final_solve", "fixed") == "boxed"
                    ),
                )
                records[planning_horizon] = record_myopic_horizon(n, status, condition, adjustment)
                if merged is not None and merged.merged:
                    records[planning_horizon]["merged_assets"] = merged.summary()
                logs[planning_horizon] = getattr(n, "iteration_log", None)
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
            # the objective of the whole run (the sum over the horizons) and their records
            finish_myopic_records(n, records, logs)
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

    # results the solve wrote to n.meta survive replacing it by the run's config
    solve_meta = {key: n.meta[key] for key in (MYOPIC_META_KEY, STATE_REC_META_KEY) if key in n.meta}
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)), **solve_meta)
    if representative_meta:
        n.meta[REPRESENTATIVE_PERIODS_META_KEY] = representative_meta
    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output[0])
    with open(snakemake.output.config, "w") as file:
        yaml.dump(
            # the REC tables are results, not configuration
            {key: value for key, value in n.meta.items() if key != STATE_REC_META_KEY},
            file,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )
