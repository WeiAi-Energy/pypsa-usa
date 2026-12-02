"""State RPS/CES with ReEDS-style REC trading (opts.state_rec) and the portfolio-standard fixes."""

import sys
from pathlib import Path

import pandas as pd
import pypsa
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _helpers import get_multiindex_snapshots
from opts.state_rec import (
    INPUT_KEYS,
    REC_UNIT,
    STATE_REC_META_KEY,
    RecInputs,
    add_state_rec_constraints,
    read_rec_inputs,
    rec_links,
    requirement_shares,
    state_rec_results,
    store_state_rec_results,
    unbundled_limit,
)

REEDS_DIR = Path(__file__).parents[2] / "repo_data" / "config" / "policy_constraints" / "reeds"
SHIPPED = {
    "rps": "rps_fraction.csv",
    "ces": "ces_fraction.csv",
    "rectable": "rectable.csv",
    "hydrofrac": "hydrofrac_policy.csv",
    "oosfrac": "oosfrac.csv",
    "recstyle": "recstyle.csv",
    "unbundled_rps": "unbundled_limit_rps.csv",
    "unbundled_ces": "unbundled_limit_ces.csv",
    "banned_rps": "techs_banned_rps.csv",
    "banned_ces": "techs_banned_ces.csv",
    "banned_imports_rps": "techs_banned_imports_rps.csv",
}


def _fractions(rps: dict, ces: dict, year=2030):
    def series(d):
        idx = pd.MultiIndex.from_tuples([(year, st) for st in d], names=["planning_horizon", "region"])
        return pd.Series(list(d.values()), index=idx, dtype=float)

    return series(rps), series(ces)


def _inputs(rps, ces=None, rectable=None, **kwargs):
    rps_s, ces_s = _fractions(rps, ces or {})
    inputs = RecInputs(rps=rps_s, ces=ces_s, **kwargs)
    if rectable is not None:
        inputs.rectable = pd.DataFrame(rectable).fillna(0).astype(int).T  # {buyer: {seller: v}} -> rows buyer
    return inputs


@pytest.mark.fast
def test_shipped_rec_tables_read():
    """The shipped ReEDS tables parse into the expected eligibility, limits and bans."""
    inputs = read_rec_inputs({key: REEDS_DIR / fn for key, fn in SHIPPED.items()})

    assert set(SHIPPED) == set(INPUT_KEYS)
    assert inputs.hydrofrac.loc["CA", "rps"] == pytest.approx(0.097959)
    assert inputs.hydrofrac.loc["CA", "ces"] == pytest.approx(0.984461)
    assert inputs.rectable.loc["CA", "WY"] == 2 and inputs.rectable.loc["CA", "ID"] == 1
    assert inputs.oosfrac["NY"] == 0
    assert inputs.recstyle[("RI", "rps")] == 1
    assert unbundled_limit(inputs, "rps", "CA", 2030) == pytest.approx(0.1)
    assert unbundled_limit(inputs, "rps", "MI", 2040) == 0.0  # listed state, limit ended
    assert unbundled_limit(inputs, "rps", "NY", 2030) is None
    assert unbundled_limit(inputs, "ces", "WA", 2030) == pytest.approx(0.2)
    assert {("geothermal", "IL"), ("EGS", "NY"), ("biomass", "VT")} <= inputs.banned["rps"]
    assert ("hydro", "IL") not in inputs.banned["rps"]  # IL bans new hydro classes, not the existing fleet
    assert {("hydro", "MA"), ("coal-95CCS", "MI"), ("coal-99CCS", "MI")} <= inputs.banned["ces"]
    assert {("hydro", "NJ"), ("solar", "MD"), ("offwind", "NJ"), ("biomass-95CCS", "VA")} <= inputs.banned[
        "imports_rps"
    ]


@pytest.mark.fast
def test_ces_share_is_at_least_the_rps_share():
    """As in ReEDS, a state's CES share is max(CES, RPS), so an RPS-only state also gets a CES."""
    shares = requirement_shares(_inputs({"MD": 0.55, "CA": 0.6}, {"CA": 0.5, "WA": 0.9}), 2030)

    assert shares.loc["MD"].tolist() == [0.55, 0.55]
    assert shares.loc["CA"].tolist() == [0.6, 0.6]
    assert shares.loc["WA"].tolist() == [0.0, 0.9]


@pytest.mark.fast
def test_rec_links_follow_rectable_bans_and_hydro_share():
    """Home, unbundled and bundled links as ReEDS RecMap; bans and hydro shares apply."""
    inputs = _inputs(
        {"AA": 0.5},
        rectable={"AA": {"BB": 1, "CC": 2}},  # AA buys unbundled from BB, bundled from CC; DD may not sell
        hydrofrac=pd.DataFrame({"rps": {"AA": 0.5, "BB": 0.0}, "ces": {"AA": 1.0, "BB": 1.0}}),
        banned={"rps": {("biomass", "AA")}, "imports_rps": {("solar", "AA")}},
    )
    supply = pd.MultiIndex.from_tuples(
        [
            ("onwind", "AA"),
            ("hydro", "AA"),
            ("biomass", "AA"),
            ("onwind", "BB"),
            ("solar", "BB"),
            ("hydro", "BB"),
            ("onwind", "CC"),
            ("onwind", "DD"),
            ("nuclear", "BB"),
        ],
    )
    links, _ = rec_links(inputs, 2030, supply)
    rps = links[links.category == "rps"].set_index(["carrier", "st"])

    assert rps.loc[("onwind", "AA"), "kind"] == "home"
    assert rps.loc[("hydro", "AA"), "mult"] == 0.5
    assert ("biomass", "AA") not in rps.index  # banned for the RPS in AA
    assert rps.loc[("onwind", "BB"), "kind"] == "unbundled"
    assert ("solar", "BB") not in rps.index  # AA bans solar imports
    assert ("hydro", "BB") not in rps.index  # BB's hydro earns no RPS credit
    assert rps.loc[("onwind", "CC"), "kind"] == "bundled"
    assert ("onwind", "DD") not in rps.index  # no rectable entry
    assert ("nuclear", "BB") not in rps.index  # not renewable
    ces = links[links.category == "ces"].set_index(["carrier", "st"])
    assert ces.loc[("nuclear", "BB"), "kind"] == "unbundled"
    assert ces.loc[("hydro", "BB"), "mult"] == 1.0


def _two_state_network(line=True):
    """AA: load 100 MW, cheap gas and costly solar; BB: wind. One snapshot hour each."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 03:00", "inclusive": "both"},
        invest_periods=[2030],
    )
    n.set_investment_periods(periods=[2030])
    n.add("Bus", ["a", "b"], carrier="AC", x=[0, 1], y=[0, 0])
    n.buses["reeds_state"] = ["AA", "BB"]
    for carrier in ["gas", "solar", "onwind"]:
        n.add("Carrier", carrier)
    if line:
        n.add("Line", "ab", bus0="a", bus1="b", x=0.1, r=0.01, s_nom=1000)
    n.add("Load", "load_a", bus="a", p_set=100.0)
    n.add("Generator", "gas", bus="a", carrier="gas", p_nom=200, marginal_cost=10)
    n.add("Generator", "solar", bus="a", carrier="solar", p_nom=200, marginal_cost=80)
    n.add("Generator", "wind", bus="b", carrier="onwind", p_nom=200, marginal_cost=50)
    return n


def _solve(n, inputs, distribution_loss=0.0):
    n.optimize(
        solver_name="highs",
        multi_investment_periods=True,
        extra_functionality=lambda n, _: add_state_rec_constraints(n, inputs, distribution_loss),
    )
    return n.generators_t.p.sum()


def test_unbundled_credits_meet_the_requirement():
    """AA's RPS (0.5 x 400 MWh x (1 - loss)) is met with the cheaper unbundled wind credits of BB."""
    n = _two_state_network()
    energy = _solve(n, _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}}), distribution_loss=0.05)

    assert energy["wind"] == pytest.approx(0.5 * 400 * 0.95)
    assert energy["solar"] == pytest.approx(0)
    con = n.model.constraints["GlobalConstraint-AA_2030_rps_limit"]
    assert float(con.rhs) * REC_UNIT == pytest.approx(190)  # MWh; the model counts RECs in GWh


def test_one_period_of_several_as_in_a_myopic_horizon():
    """The requirements are built only for the periods of the model, not every network period."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 03:00", "inclusive": "both"},
        invest_periods=[2030, 2040],
    )
    n.set_investment_periods(periods=[2030, 2040])
    reference = _two_state_network()
    for c in ("Bus", "Carrier", "Line", "Load", "Generator"):
        static = reference.components[c].static
        n.add(c, static.index, **static.drop(columns=static.columns.difference(n.components[c].static.columns)))
    n.buses["reeds_state"] = reference.buses.reeds_state
    sns = n.snapshots[n.snapshots.get_level_values(0) == 2030]
    inputs = _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}})
    n.optimize(
        sns,
        solver_name="highs",
        multi_investment_periods=True,
        extra_functionality=lambda n, _: add_state_rec_constraints(n, inputs),
    )
    assert "GlobalConstraint-AA_2030_rps_limit" in n.model.constraints
    assert n.generators_t.p.loc[2030, "wind"].sum() == pytest.approx(0.5 * 400)


def test_out_of_state_limit_caps_imports():
    """With oosfrac 0.25 only a quarter of the requirement may come from BB; the rest is home solar."""
    n = _two_state_network()
    inputs = _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}}, oosfrac=pd.Series({"AA": 0.25}))
    energy = _solve(n, inputs)

    assert energy["wind"] == pytest.approx(50)
    assert energy["solar"] == pytest.approx(150)


def test_unbundled_limit_caps_unbundled_imports():
    """An unbundled limit of 0.1 lets 10 % of the requirement come unbundled from BB."""
    n = _two_state_network()
    inputs = _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}})
    inputs.unbundled["rps"] = pd.DataFrame({2030: {"AA": 0.1}})
    energy = _solve(n, inputs)

    assert energy["wind"] == pytest.approx(20)
    assert energy["solar"] == pytest.approx(180)


def test_rec_trades_and_prices_are_stored_and_survive_netcdf(tmp_path):
    """With oosfrac 0.25, 50 MWh of BB wind credits go to AA and 150 MWh of AA solar stay home.

    The marginal credit is home solar displacing gas, so AA's REC price is 80 - 10 = 70 $/MWh.
    """
    n = _two_state_network()
    _solve(n, _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}}, oosfrac=pd.Series({"AA": 0.25})))
    store_state_rec_results(n)

    path = tmp_path / "solved.nc"
    n.export_to_netcdf(path)
    trades, prices = state_rec_results(pypsa.Network(path))

    used = trades[trades.category == "rps"].set_index(["carrier", "seller", "buyer", "kind"]).mwh
    assert used.to_dict() == pytest.approx(
        {
            ("onwind", "BB", "AA", "unbundled"): 50,
            ("solar", "AA", "AA", "home"): 150,
        }
    )
    assert (trades.period == 2030).all()
    price = prices.set_index(["category", "state"]).price
    assert price[("rps", "AA")] == pytest.approx(70)


def test_requirement_mu_in_global_constraints_is_per_mwh():
    """assign_all_duals copies the requirement's dual (per GWh of credits) to global_constraints.mu.

    Storing the results puts it per MWh, as the stored price before the period weight, and a
    second store leaves it so.
    """
    n = _two_state_network()
    # as in the workflow's networks, which have global constraints (an empty table makes
    # pypsa's placeholder row for a custom constraint float-typed, which rejects bus = "")
    n.add("GlobalConstraint", "unbinding", sense="<=", constant=float("inf"))
    inputs = _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}}, oosfrac=pd.Series({"AA": 0.25}))
    n.optimize(
        solver_name="highs",
        multi_investment_periods=True,
        assign_all_duals=True,
        extra_functionality=lambda n, _: add_state_rec_constraints(n, inputs),
    )
    row = "AA_2030_rps_limit"
    raw = float(n.global_constraints.at[row, "mu"])
    store_state_rec_results(n)
    store_state_rec_results(n)

    _, prices = state_rec_results(n)
    price = prices.set_index(["category", "state"]).price[("rps", "AA")]
    weight = float(n.investment_period_weightings.objective[2030])
    assert float(n.global_constraints.at[row, "mu"]) == pytest.approx(raw / REC_UNIT)
    assert float(n.global_constraints.at[row, "mu"]) == pytest.approx(price * weight)


def test_rescaled_mu_keeps_an_object_column_exportable(tmp_path):
    """In the workflow's networks mu is an object column of the 0-d DataArrays pypsa writes.

    A float among them made netCDF export fail ("mixed native types: float, DataArray"),
    on the iteration columns (mu_iter<i>_h<horizon>) the next horizon copies it into.
    """
    n = _two_state_network()
    n.add("GlobalConstraint", "unbinding", sense="<=", constant=float("inf"))
    inputs = _inputs({"AA": 0.5}, rectable={"AA": {"BB": 1}}, oosfrac=pd.Series({"AA": 0.25}))
    n.optimize(
        solver_name="highs",
        multi_investment_periods=True,
        assign_all_duals=True,
        extra_functionality=lambda n, _: add_state_rec_constraints(n, inputs),
    )
    glcs = n.global_constraints
    # as the workflow's networks hold it: every value the DataArray pypsa assigned
    glcs["mu"] = pd.Series([xr.DataArray(float(v)) for v in glcs.mu], index=glcs.index, dtype=object)
    store_state_rec_results(n)

    assert {type(v) for v in n.global_constraints.mu} == {xr.DataArray}
    n.export_to_netcdf(tmp_path / "solved.nc")


def test_myopic_horizons_keep_earlier_rec_results():
    """Storing a later horizon keeps the earlier one; prices are divided by the period weight."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 03:00", "inclusive": "both"},
        invest_periods=[2030, 2040],
    )
    n.set_investment_periods(periods=[2030, 2040])
    n.investment_period_weightings.loc[2040, "objective"] = 7.0
    reference = _two_state_network()
    for c in ("Bus", "Carrier", "Line", "Load", "Generator"):
        static = reference.components[c].static
        n.add(c, static.index, **static.drop(columns=static.columns.difference(n.components[c].static.columns)))
    n.buses["reeds_state"] = reference.buses.reeds_state

    idx = pd.MultiIndex.from_tuples([(2030, "AA"), (2040, "AA")], names=["planning_horizon", "region"])
    rps = pd.Series([0.5, 0.75], index=idx)
    inputs = RecInputs(rps=rps, ces=_fractions({}, {})[1], oosfrac=pd.Series({"AA": 0.25}))
    inputs.rectable = pd.DataFrame({"AA": {"BB": 1}}).T
    for period in (2030, 2040):
        n.optimize(
            n.snapshots[n.snapshots.get_level_values(0) == period],
            solver_name="highs",
            multi_investment_periods=True,
            extra_functionality=lambda n, _: add_state_rec_constraints(n, inputs),
        )
        store_state_rec_results(n)

    trades, prices = state_rec_results(n)
    home = trades[(trades.category == "rps") & (trades.kind == "home")].set_index("period").mwh
    assert home.to_dict() == pytest.approx({2030: 150, 2040: 225})
    rps_price = prices[prices.category == "rps"].set_index("period").price
    assert rps_price.to_dict() == pytest.approx({2030: 70, 2040: 70})
    assert set(n.meta[STATE_REC_META_KEY]) == {"trades", "prices"}


def test_bundled_credits_need_an_interface():
    """Bundled-only trade is bounded by the net flow BB -> AA; without a line no credit can travel."""
    inputs = _inputs({"AA": 0.5}, rectable={"AA": {"BB": 2}})

    energy = _solve(_two_state_network(line=True), inputs)
    assert energy["wind"] == pytest.approx(200)  # the wind flows to AA's load, so its credits are bundled

    n = _two_state_network(line=False)
    n.add("Load", "load_b", bus="b", p_set=100.0)
    energy = _solve(n, inputs)
    assert energy["solar"] == pytest.approx(200)
    assert not any("_bundled" in c for c in n.model.constraints)


@pytest.mark.fast
def test_add_demand_grosses_end_use_up_to_the_busbar():
    """add_demand divides end-use demand by (1 - distribution_loss)."""
    from add_demand import to_busbar

    df = pd.DataFrame({"a": [95.0, 190.0]})
    assert to_busbar(df, 0.05)["a"].tolist() == pytest.approx([100.0, 200.0])
    assert to_busbar(df, 0.0).equals(df)
    with pytest.raises(ValueError):
        to_busbar(df, 1.0)


@pytest.mark.fast
def test_collapse_portfolio_standards_gives_every_row_its_own_label():
    """Rows of the inputs share index labels; collapsed rows must not (rps_rhs is written by label)."""
    from opts.policy import _collapse_portfolio_standards

    n = pypsa.Network()
    n.add("Bus", ["a", "b"])
    n.buses["reeds_state"] = ["CA", "CO"]
    n.buses["rec_trading_zone"] = ["WREGIS", "WREGIS"]
    rps = pd.DataFrame({"region": ["CA"], "planning_horizon": [2030], "carrier": ["solar"], "pct": [0.58]})
    ces = pd.DataFrame({"region": ["CO"], "planning_horizon": [2030], "carrier": ["solar"], "pct": [0.64]})

    ps = _collapse_portfolio_standards(n, [2030], rps.assign(policy="rps"), ces.assign(policy="ces"))

    assert ps.index.is_unique
    assert ps.set_index("policy").pct.to_dict() == {"rps": 0.58, "ces": 0.64}
