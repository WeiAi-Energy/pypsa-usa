"""Reconductoring and DLR investment (opts.line_upgrades); needs pypsa-bill."""

import os
import sys

import numpy as np
import pandas as pd
import pypsa
import pytest
import xarray as xr

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from opts.line_upgrades import (
    CARRY_TOLERANCE,
    PREFIX,
    add_line_upgrade_constraints,
    attach_line_upgrades,
    correct_iterated_objective,
    hourly_to_snapshots,
    reconductoring_cost_per_mw,
    store_line_upgrades,
)

pytestmark = pytest.mark.skipif(
    "s_nom_uprate_max" not in pypsa.Network().lines.columns,
    reason="needs pypsa-bill (Line attribute s_nom_uprate_max)",
)

SOLVER = {"solver_name": "highs", "solver_options": {"output_flag": False}}
N1 = 0.7
GAP = 0.3
WEATHER_YEAR = 2012


def triangle(periods=(2030,), loads=None) -> pypsa.Network:
    """a-b-c cycle; only a-c is extendable; demand at c, cheap generation at a."""
    loads = loads or {2030: 120.0}
    n = pypsa.Network()
    hours = pd.date_range(f"{periods[0]}-01-01", periods=2, freq="h")
    n.set_snapshots(pd.MultiIndex.from_product([list(periods), hours], names=["period", "timestep"]))
    n.investment_periods = list(periods)
    n.add("Bus", ["a", "b", "c"], v_nom=230.0, carrier="AC")
    for name, bus0, bus1 in [("ab", "a", "b"), ("bc", "b", "c"), ("ac", "a", "c")]:
        n.add("Line", name, bus0=bus0, bus1=bus1, x=10.0, r=1.0, s_nom=100.0, length=10.0, s_max_pu=N1)
    n.lines.loc["ac", ["s_nom_extendable", "s_nom_min", "capital_cost"]] = [True, 100.0, 50.0]
    n.add("Generator", "cheap", bus="a", p_nom=1000.0, marginal_cost=10.0)
    n.add("Generator", "dear", bus="c", p_nom=1000.0, marginal_cost=500.0)
    p_set = pd.Series([loads[p] for p in n.snapshots.get_level_values(0)], index=n.snapshots)
    n.add("Load", "load", bus="c", p_set=p_set)
    n.config = {"lines": {"N1_derate": N1}}
    return n


def upgrade_data(
    n, reconductor_cost=10.0, dlr_cost=1.0, dlr_new_cost=1e6, kappa=1.0, uprate=100.0, reconductorable=None
):
    classes = pd.DataFrame(
        {
            "line": ["ac"],
            "v_nom": [230.0],
            "omega": [1.0],
            "s_nom_class": [100.0],
            "miles": [6.2],
            "uprate": [uprate],
            "reconductor_cost": [reconductor_cost],
            "dlr_cost": [dlr_cost],
        },
    ).set_index(["line", "v_nom"])
    if reconductorable is not None:
        classes["reconductorable"] = reconductorable
    per_line = pd.DataFrame({"v_new": [500.0], "kappa": [kappa], "dlr_new_cost": [dlr_new_cost]}, index=["ac"])
    hours = pd.date_range(f"{WEATHER_YEAR}-01-01", periods=48, freq="h", name="timestep")
    hourly = pd.DataFrame({"slr|ac|230": 1.0, "gap|ac|230": GAP}, index=hours)
    return classes, per_line, hourly


def solve(n, **upgrades):
    classes, per_line, hourly = upgrade_data(n, **upgrades.pop("data", {}))
    attach_line_upgrades(n, classes, per_line, hourly, **upgrades)
    n.optimize(multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER)
    store_line_upgrades(n)
    return n


def volume_limit(n):
    n.add(
        "GlobalConstraint",
        "lv",
        type="transmission_volume_expansion_limit",
        carrier_attribute="AC",
        sense="<=",
        constant=float(n.lines.at["ac", "length"] * n.lines.at["ac", "s_nom"]),
    )


def test_hourly_to_snapshots_averages_the_hours_of_each_snapshot():
    n = triangle()
    n.snapshot_weightings.loc[:, "stores"] = [1.0, 3.0]
    hours = pd.date_range(f"{WEATHER_YEAR}-01-01", periods=6, freq="h")
    hourly = pd.DataFrame({"x": np.arange(6.0)}, index=hours)
    out = hourly_to_snapshots(hourly, n)
    assert out["x"].tolist() == [0.0, 2.0]  # hour 0, mean of hours 1-3


def test_reconductoring_takes_the_uprate_outside_the_volume_limit():
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    solve(n, reconductor=True, dlr=False)
    lines = n.lines
    added = lines.at["ac", "s_nom_opt"] - 100.0
    assert added > 1.0
    assert lines.at["ac", "s_nom_uprate_opt"] == pytest.approx(added, abs=1e-6)
    assert lines.at["ac", "reconductored_opt"] == pytest.approx(added, abs=1e-6)
    # the uprate costs its reconductoring, not capital_cost
    # the share variables are in MW of the class (S0 = 100 MW, W = 100 MW)
    rho = float(n.model[f"{PREFIX}-rho"].solution.sum())
    assert rho == pytest.approx(added, abs=1e-6)
    # annualized reconductoring cost: 10 per class (S0 = 100 MW) times the share
    assert lines.at["ac", "reconductor_cost_opt"] == pytest.approx(10.0 * added / 100.0, abs=1e-6)


def test_share_variables_in_mw_of_the_class():
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    solve(n, reconductor=True, dlr=False, data={"uprate": 50.0})  # alpha = 1.5
    added = n.lines.at["ac", "s_nom_opt"] - 100.0
    assert 1.0 < added <= 50.0 + 1e-6
    assert n.lines.at["ac", "reconductored_opt"] == pytest.approx(added, abs=1e-6)
    # rho is the reconductored share times S0 = 100 MW
    rho = float(n.model[f"{PREFIX}-rho"].solution.sum())
    assert rho == pytest.approx(added / 50.0 * 100.0, abs=1e-6)


def test_dlr_widens_the_flow_limit():
    n = triangle(loads={2030: 120.0})
    n.lines.loc["ac", "s_nom_extendable"] = False  # only DLR can help
    solve(n, reconductor=False, dlr=True)
    flow = n.lines_t.p0["ac"].abs().max()
    assert flow > N1 * 100.0 + 1e-3
    d_o = float(n.model[f"{PREFIX}-d_o"].solution.sel(name="ac").max())
    assert flow <= N1 * (100.0 + GAP * d_o) + 1e-6
    assert n.lines.at["ac", "dlr_capacity_opt"] == pytest.approx(d_o, abs=1e-6)
    assert n.lines.at["ac", "dlr_cost_opt"] == pytest.approx(1.0 * d_o / 100.0, abs=1e-6)


def test_dear_dlr_is_not_built():
    n = triangle(loads={2030: 120.0})
    n.lines.loc["ac", "s_nom_extendable"] = False
    solve(n, reconductor=False, dlr=True, data={"dlr_cost": 1e9})
    assert float(n.model[f"{PREFIX}-d_o"].solution.sum()) == pytest.approx(0.0, abs=1e-6)


def test_dlr_on_reconductored_lines_needs_reconductoring():
    n = triangle(loads={2030: 160.0})
    volume_limit(n)
    solve(n, reconductor=True, dlr=True, data={"reconductor_cost": 1.0, "dlr_cost": 1.0})
    sol = {k: float(n.model[f"{PREFIX}-{k}"].solution.sum()) for k in ("rho", "d_o", "d_r")}
    assert sol["d_r"] <= sol["rho"] + 1e-9
    assert sol["rho"] + sol["d_o"] <= 100.0 + 1e-9  # S0 = 100 MW


def test_iterative_final_solve_holds_the_uprate():
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    classes, per_line, hourly = upgrade_data(n, dlr_cost=1e9)  # reconductoring is cheaper here
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    n.optimize.optimize_transmission_expansion_iteratively(
        max_iterations=2, multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER
    )
    uprate = n.lines.at["ac", "s_nom_uprate_opt"]
    assert uprate > 1.0
    # the final solve spread the held uprate over the classes
    rho = float(n.model[f"{PREFIX}-rho"].solution.sum())
    assert rho == pytest.approx(uprate, abs=1e-6)  # W / S0 = 1
    before = n.objective
    correction = correct_iterated_objective(n)
    assert correction == pytest.approx(-50.0 * uprate, rel=1e-6)
    assert n.objective == pytest.approx(before + correction)
    # reconductoring keeps the impedance
    assert n.lines.at["ac", "x"] == pytest.approx(10.0)


def _no_expansion(n, period):
    from opts.transmission import NO_EXPANSION_TYPE

    n.add(
        "GlobalConstraint",
        f"no_expansion_{period}",
        type=NO_EXPANSION_TYPE,
        investment_period=period,
        carrier_attribute="AC, DC",
        sense="<=",
        constant=0.0,
    )


def test_no_dlr_on_new_build_in_a_period_without_new_circuits():
    """Without new circuits (the first myopic horizon) e_p <= N_p = 0: e is not created at all."""
    n = triangle()
    _no_expansion(n, 2030)
    classes, per_line, hourly = upgrade_data(n)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    n.optimize.create_model(multi_investment_periods=True)
    add_line_upgrade_constraints(n, n.snapshots)
    assert f"{PREFIX}-e" not in n.model.variables
    assert f"{PREFIX}-d_o" in n.model.variables


def test_dlr_on_new_build_only_in_periods_with_new_circuits():
    """e exists in the period that may build circuits, not in the one before; the model solves."""
    n = triangle(periods=(2030, 2040), loads={2030: 120.0, 2040: 160.0})
    _no_expansion(n, 2030)
    classes, per_line, hourly = upgrade_data(n)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    status, _ = n.optimize(multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER)
    assert status == "ok"
    labels = n.model[f"{PREFIX}-e"].labels.sel(name="ac")
    assert int(labels.sel(upgrade_period=2030)) == -1
    assert int(labels.sel(upgrade_period=2040)) >= 0
    store_line_upgrades(n)


def test_shares_do_not_decrease_over_periods():
    n = triangle(periods=(2030, 2040), loads={2030: 120.0, 2040: 80.0})
    volume_limit(n)
    solve(n, reconductor=True, dlr=True)
    rho = n.model[f"{PREFIX}-rho"].solution.sel(name="ac").sum("slot").to_pandas()
    assert rho.iloc[1] >= rho.iloc[0] - 1e-9
    assert n.lines.at["ac", "reconductored_2030_opt"] <= n.lines.at["ac", "reconductored_opt"] + 1e-6


def test_reconductored_capacity_is_rated_at_its_class_static_rating():
    # two classes of 50 MW, static ratings 0.8 and 1.2 (line: their mean, 1.0, so s_max_pu = N1);
    # only the 0.8 class is cheap to reconductor
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    classes = pd.DataFrame(
        {
            "line": ["ac", "ac"],
            "v_nom": [230.0, 345.0],
            "omega": [0.5, 0.5],
            "s_nom_class": [50.0, 50.0],
            "miles": [6.2, 6.2],
            "uprate": [50.0, 50.0],
            "reconductor_cost": [10.0, 1e4],
            "dlr_cost": [1.0, 1.0],
        },
    ).set_index(["line", "v_nom"])
    per_line = pd.DataFrame({"v_new": [500.0], "kappa": [1.0], "dlr_new_cost": [1e6]}, index=["ac"])
    hours = pd.date_range(f"{WEATHER_YEAR}-01-01", periods=48, freq="h", name="timestep")
    hourly = pd.DataFrame(
        {"slr|ac|230": 0.8, "slr|ac|345": 1.2, "gap|ac|230": 0.0, "gap|ac|345": 0.0},
        index=hours,
    )
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=False)
    n.optimize(multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER)
    store_line_upgrades(n)
    # a-c carries 2/3 of the 120 MW (x of a-c is half that of a-b-c), 80 MW over its 70 MW limit;
    # each MW reconductored in the 0.8 class rates N1 * 0.8, not the line's N1 * 1.0
    reconductored = n.lines.at["ac", "reconductored_opt"]
    assert reconductored == pytest.approx(10.0 / (N1 * 0.8), rel=1e-4)
    assert float(n.lines_t.p0["ac"].abs().max()) == pytest.approx(80.0, rel=1e-4)


def test_s_nom_max_caps_new_build_not_the_uprate():
    """s_nom_max bounds s0 + N = S - R; the uprate of reconductoring comes on top of it."""
    n = triangle(loads={2030: 160.0})
    n.lines.loc["ac", "s_nom_max"] = 110.0  # 10 MW of new build
    solve(n, reconductor=True, dlr=False, data={"reconductor_cost": 1e4})  # 100/MW, new build 50/MW
    lines = n.lines
    assert lines.at["ac", "s_nom_max"] == pytest.approx(210.0)
    added = lines.at["ac", "s_nom_opt"] - 100.0
    uprate = lines.at["ac", "s_nom_uprate_opt"]
    assert added - uprate == pytest.approx(10.0, abs=1e-6)  # new build at its cap
    assert uprate > 1.0  # the dearer reconductoring adds what new build cannot


def test_new_build_priced_at_v_new_and_cost_limits_rescaled():
    n = triangle()
    n.add("GlobalConstraint", "lc", type="transmission_expansion_cost_limit", sense="<=", constant=1.1 * 100.0 * 50.0)
    classes, per_line, hourly = upgrade_data(n)
    per_line["new_build_cost_factor"] = 0.5
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=False)
    assert n.lines.at["ac", "capital_cost"] == pytest.approx(25.0)
    assert n.lines.at["ac", "capital_cost_voltage_mix"] == pytest.approx(50.0)
    # c1.1 of today's network, now valued at the new-build cost
    assert n.global_constraints.at["lc", "constant"] == pytest.approx(1.1 * 100.0 * 25.0)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=False)  # applied once
    assert n.lines.at["ac", "capital_cost"] == pytest.approx(25.0)


def test_long_lines_are_not_reconductored():
    """Half of the class is in lines above max_length: reconductoring adds at most (alpha - 1) * 50 MW."""
    n = triangle(loads={2030: 160.0})  # wants ~52 MW more on ac
    volume_limit(n)
    # alpha = 2 on the reconductorable half: W = 50 MW at cost 5 (as 10 for all 100 MW)
    solve(n, reconductor=True, dlr=False, data={"uprate": 50.0, "reconductor_cost": 5.0, "reconductorable": 0.5})
    lines = n.lines
    assert lines.at["ac", "s_nom_uprate_max"] == pytest.approx(50.0)
    assert lines.at["ac", "reconductored_opt"] == pytest.approx(50.0, abs=1e-6)
    rho = float(n.model[f"{PREFIX}-rho"].solution.sum())
    assert rho == pytest.approx(50.0, abs=1e-6)  # the whole reconductorable share, phi * S0
    assert lines.at["ac", "reconductor_cost_opt"] == pytest.approx(5.0, abs=1e-6)


def test_upgrades_off_still_set_new_build_impedance_and_cost():
    """The switches change the upgrades only: new build keeps its v_new impedance and cost."""
    n = triangle()
    classes, per_line, hourly = upgrade_data(n, kappa=0.8)
    per_line["new_build_cost_factor"] = 0.5
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=False, dlr=False)
    assert n.lines.at["ac", "impedance_factor"] == pytest.approx(0.8)
    assert n.lines.at["ac", "capital_cost"] == pytest.approx(25.0)
    assert getattr(n, "line_upgrades", None) is None
    assert n.lines.s_nom_uprate_max.fillna(0.0).eq(0.0).all()


def test_next_myopic_horizon_keeps_the_new_build():
    """A later horizon cannot turn new circuits already built into (credited) reconductoring."""
    n = triangle(loads={2030: 160.0})
    # reconductoring dearer than new build (100 vs 50 per MW): the first horizon builds new circuits
    solve(n, reconductor=True, dlr=False, data={"reconductor_cost": 1e4})
    lines = n.lines
    built = lines.at["ac", "s_nom_opt"] - 100.0 - lines.at["ac", "s_nom_uprate_opt"]
    assert built > 10.0
    assert n.line_upgrade_state["new_build"]["ac"] == pytest.approx(built)

    def next_horizon(network):
        network.lines.loc["ac", "s_nom_min"] = network.lines.at["ac", "s_nom_opt"]
        data = network.line_upgrades
        data.reconductor_cost = xr.full_like(data.reconductor_cost, 1.0)  # reconductoring now far cheaper
        network.optimize(multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER)
        return network.lines.at["ac", "s_nom_opt"] - 100.0 - network.lines.at["ac", "s_nom_uprate_opt"]

    n.model.solver_model = None
    unguarded = n.copy()
    unguarded.line_upgrades, unguarded.config = n.line_upgrades, n.config
    unguarded.line_upgrade_state = {k: v for k, v in n.line_upgrade_state.items() if k != "new_build"}
    assert next_horizon(unguarded) < built - 10.0  # what the bound prevents
    assert next_horizon(n) == pytest.approx(built - CARRY_TOLERANCE, abs=1e-6)  # held at its floor
    assert f"{PREFIX}-new_build-previous_horizon" in n.model.constraints


@pytest.mark.parametrize("left", [5e-4, 5e-3, 1.05e-2, 1.95e-2])
def test_leftover_share_of_the_last_horizon_is_not_carried(left):
    """
    A share the last horizon's barrier left on a class it did not reconductor is not a floor.

    Below CARRY_TOLERANCE it would only force an uprate of that size; below twice that, its
    floor (CARRY_TOLERANCE lower) would put right-hand sides down to ~1e-6 into the model.
    Unattractive reconductoring is not built at all.
    """
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    classes, per_line, hourly = upgrade_data(n, reconductor_cost=1e9, dlr_cost=1e9)  # not worth it
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    n.line_upgrade_state = {"rho": xr.DataArray([[left]], coords={"name": ["ac"], "slot": [0]}, dims=("name", "slot"))}
    status, condition = n.optimize.optimize_transmission_expansion_iteratively(
        max_iterations=2, multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER
    )
    assert (status, condition) == ("ok", "optimal")
    assert n.lines.at["ac", "s_nom_uprate_opt"] == pytest.approx(0.0, abs=1e-9)


def test_carried_share_leaves_room_for_the_final_solve():
    """A share above CARRY_TOLERANCE stays a floor, less CARRY_TOLERANCE."""
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    classes, per_line, hourly = upgrade_data(n, reconductor_cost=1e9, dlr_cost=1e9)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    n.line_upgrade_state = {"rho": xr.DataArray([[5.0]], coords={"name": ["ac"], "slot": [0]}, dims=("name", "slot"))}
    n.optimize(multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER)
    rho = float(n.model[f"{PREFIX}-rho"].solution.sum())
    assert rho == pytest.approx(5.0 - CARRY_TOLERANCE, abs=1e-6)


def test_final_solve_caps_the_carried_dlr_on_new_build():
    """The e floor of a fixed line is at most its new build S - s0 - R; extendable lines keep it."""
    from opts.line_upgrades import BASE_COLUMN, _cap_at_fixed_new_build

    n = triangle()
    n.lines[BASE_COLUMN] = 100.0
    n.lines["s_nom_uprate_opt"] = 0.0
    n.lines.loc[["ab", "bc"], "s_nom_extendable"] = [False, True]
    n.lines.loc[["ab", "bc"], "s_nom"] = 150.0
    n.lines.loc["ab", "s_nom_uprate_opt"] = 0.0105
    floor = xr.DataArray([49.99, 49.99], coords={"name": ["ab", "bc"]}, dims="name")
    capped = _cap_at_fixed_new_build(n, floor)
    assert float(capped.sel(name="ab")) == pytest.approx(50.0 - 0.0105)
    assert float(capped.sel(name="bc")) == pytest.approx(49.99)
    assert float(floor.sel(name="ab")) == pytest.approx(49.99)  # not modified in place


def test_objective_correction_of_a_later_horizon_skips_earlier_uprate():
    n = triangle(loads={2030: 120.0})
    volume_limit(n)
    classes, per_line, hourly = upgrade_data(n, dlr_cost=1e9)
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=True)
    n.optimize.optimize_transmission_expansion_iteratively(
        max_iterations=2, multi_investment_periods=True, extra_functionality=add_line_upgrade_constraints, **SOLVER
    )
    uprate = n.lines.at["ac", "s_nom_uprate_opt"]
    assert uprate > 5.0
    # s_nom_min of a later horizon holds 5 MW of uprate built before; pypsa-bill did not charge it
    n.line_upgrade_state = {"uprate": pd.Series({"ac": 5.0})}
    assert correct_iterated_objective(n) == pytest.approx(-50.0 * (uprate - 5.0), rel=1e-6)


def test_line_gap_of_new_build_takes_the_gap_tolerance():
    """Class gaps of opposite sign that cancel in the line's mean leave no tiny coefficient."""
    from opts.line_upgrades import GAP_TOLERANCE, LineUpgrades

    classes = pd.DataFrame(
        {
            "line": ["ac", "ac"],
            "v_nom": [230.0, 500.0],
            "omega": [0.3, 0.7],
            "s_nom_class": [30.0, 70.0],
            "uprate": [0.0, 0.0],
            "reconductor_cost": [0.0, 0.0],
            "dlr_cost": [1.0, 1.0],
        },
    ).set_index(["line", "v_nom"])
    per_line = pd.DataFrame({"kappa": [1.0], "dlr_new_cost": [1.0]}, index=["ac"])
    sns = pd.Index([0, 1], name="snapshot")
    # snapshot 0 cancels to 0.3 * 0.07 - 0.7 * 0.03 = 0; snapshot 1 keeps a real gain
    gap = pd.DataFrame({"ac|230": [0.07, 0.2], "ac|500": [-0.03 + 2e-6, 0.1]}, index=sns)
    data = LineUpgrades(classes, per_line, gap, reconductor=False, dlr=True)
    line_gap = data.line_gap.sel(name="ac").to_numpy()
    assert line_gap[0] == 0.0
    assert line_gap[1] == pytest.approx(0.3 * 0.2 + 0.7 * 0.1)
    assert (abs(data.line_gap) >= GAP_TOLERANCE).sum() == 1


def test_reconductoring_cost_per_mw_of_uprate():
    """The cost of reconductoring every usable class over the uprate it adds."""
    n = triangle()
    classes = pd.DataFrame(
        {
            "line": ["ac", "ac", "ac"],
            "v_nom": [230.0, 345.0, 500.0],
            "omega": [0.4, 0.4, 0.2],
            "s_nom_class": [40.0, 40.0, 20.0],
            "miles": [6.2, 6.2, 6.2],
            "uprate": [50.0, 50.0, 30.0],
            "reconductor_cost": [10.0, 30.0, 1e4],
            "dlr_cost": [1.0, 1.0, 1.0],
            # the 500 kV class is too long to reconductor
            "reconductorable": [1.0, 1.0, 0.0],
        },
    ).set_index(["line", "v_nom"])
    per_line = pd.DataFrame({"v_new": [500.0], "kappa": [1.0], "dlr_new_cost": [1e6]}, index=["ac"])
    hours = pd.date_range(f"{WEATHER_YEAR}-01-01", periods=48, freq="h", name="timestep")
    hourly = pd.DataFrame(
        {f"{k}|ac|{v}": x for v in (230, 345, 500) for k, x in (("slr", 1.0), ("gap", GAP))}, index=hours
    )
    attach_line_upgrades(n, classes, per_line, hourly, reconductor=True, dlr=False)
    cost = reconductoring_cost_per_mw(n)
    assert list(cost.index) == ["ac"]
    assert cost["ac"] == pytest.approx((10.0 + 30.0) / (50.0 + 50.0))
    m = triangle()
    attach_line_upgrades(m, classes, per_line, hourly, reconductor=False, dlr=True)
    assert reconductoring_cost_per_mw(m).empty
