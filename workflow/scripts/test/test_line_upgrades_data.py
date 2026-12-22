"""Per voltage class reconductoring and DLR data of the model lines (build_line_upgrades)."""

import os
import sys

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from build_line_upgrades import KM_PER_MILE, annual_factor, build_line_upgrades, new_build_cost_factors
from constants import HOURS_PER_YEAR
from regional_cost import TransmissionCostModel

YEAR = 2013
LINE_TYPES = {230.0: "Al/St 240/40 2-bundle 220.0", 500.0: "Al/St 560/50 4-bundle 750.0"}
RECONDUCTORING = {"capacity_multiplier": {138: 2.0, 345: 1.5}, "cost_ratio": {138: 0.25, 345: 0.5}}
DLR = {"capex": 80000.0, "lifetime": 20, "wacc_real": 0.036, "fom_fraction": 0.015}


@pytest.fixture
def setup(tmp_path):
    base = pypsa.Network()
    base.add("Bus", ["a", "b"], v_nom=230.0)
    # two parallel base lines of different classes join a and b
    base.add(
        "Line",
        ["0", "1"],
        bus0="a",
        bus1="b",
        s_nom=[100.0, 300.0],
        x=0.1,
        length=[16.09344, 32.18688],  # 10 and 20 miles
        v_nom=[138.0, 345.0],
    )
    model = pypsa.Network()
    model.add("Bus", ["a", "b"], v_nom=230.0)
    model.add("Line", "ab", bus0="a", bus1="b", s_nom=800.0, x=2.0, length=30.0)

    busmaps = []
    for name in ["busmap_b", "busmap_s", "busmap_c"]:
        fn = tmp_path / f"{name}.csv"
        pd.Series(["a", "b"], index=pd.Index(["a", "b"], name="Bus"), name="busmap").to_csv(fn)
        busmaps.append(str(fn))

    hours = pd.date_range(f"{YEAR}-01-01", periods=HOURS_PER_YEAR, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    slr = pd.DataFrame({"0": rng.uniform(0.9, 1.1, HOURS_PER_YEAR), "1": rng.uniform(0.9, 1.1, HOURS_PER_YEAR)})
    dlr = pd.DataFrame({"1": rng.uniform(0.8, 1.6, HOURS_PER_YEAR), "0": rng.uniform(0.8, 1.6, HOURS_PER_YEAR)})
    slr_fn, dlr_fn = tmp_path / f"slr_{YEAR}.csv", tmp_path / f"dlr_{YEAR}.csv"
    slr.round(3).to_csv(slr_fn)  # rows numbered 0 ... 8759
    dlr.round(3).set_axis(pd.Index(hours.astype(str), name="hour")).to_csv(dlr_fn)
    costs = pd.DataFrame(
        {"capex_per_mw_km": [1000.0], "cost_recovery_period_years": [1.0], "wacc_real": [0.0], "fom_fraction": [0.0]},
        index=["HVAC overhead"],
    )
    return base, busmaps, model, str(slr_fn), str(dlr_fn), costs, slr.round(3), dlr.round(3)


def build(setup, **kwargs):
    base, busmaps, model, slr_fn, dlr_fn, costs, _, _ = setup
    return build_line_upgrades(
        base_network=base,
        busmap_files=busmaps,
        network=model,
        slr_file=slr_fn,
        dlr_file=dlr_fn,
        costs=costs,
        reconductoring=kwargs.pop("reconductoring", RECONDUCTORING),
        dlr=DLR,
        line_types=LINE_TYPES,
        year=YEAR,
        **kwargs,
    )


def test_classes_of_parallel_lines(setup):
    table, per_line, _ = build(setup)
    assert list(table.index) == [("ab", 138.0), ("ab", 345.0)]
    low, high = table.loc[("ab", 138.0)], table.loc[("ab", 345.0)]
    # base capacity shares, scaled to the model line's 800 MW
    assert low.omega == pytest.approx(0.25)
    assert low.s_nom_class == pytest.approx(200.0)
    assert high.s_nom_class == pytest.approx(600.0)
    assert low.uprate == pytest.approx(200.0)  # x2
    assert high.uprate == pytest.approx(300.0)  # x1.5
    # cost of building the line new at 1000 per MW-km, one-year recovery: per line
    assert low.reconductor_cost == pytest.approx(0.25 * 1000.0 * 16.09344 * 200.0)
    assert high.reconductor_cost == pytest.approx(0.5 * 1000.0 * 32.18688 * 600.0)
    a = annual_factor(20, 0.036, 0.015)
    assert low.dlr_cost == pytest.approx(a * 80000.0 * 10.0)
    assert high.dlr_cost == pytest.approx(a * 80000.0 * 20.0)
    assert per_line.at["ab", "v_new"] == 500.0
    assert per_line.at["ab", "dlr_new_cost"] > 0


def test_hourly_ratings_per_class(setup):
    _, _, _, _, _, _, slr, dlr = setup
    _, _, hourly = build(setup)
    np.testing.assert_allclose(hourly["slr|ab|138"], slr["0"], atol=6e-5)
    gap = np.minimum(dlr["1"].to_numpy(np.float32), 1.3) - slr["1"].to_numpy(np.float32)
    np.testing.assert_allclose(hourly["gap|ab|345"], gap, atol=1e-4)
    assert (hourly.filter(like="gap|").to_numpy() + hourly.filter(like="slr|").to_numpy()).max() <= 1.3 + 1e-4


def test_new_build_voltage_and_impedance_factor(setup):
    _, per_line, _ = build(setup, voltage_factor=True)
    assert per_line.at["ab", "v_new"] == 345.0  # highest class; line type of 230 kV, the nearest configured
    catalogue = pypsa.Network().line_types.loc[LINE_TYPES[230.0]]
    rating = np.sqrt(3) * 345.0 * catalogue.i_nom
    x_new = catalogue.x_per_length * 30.0 / 345.0**2
    expected = (2.0 / 230.0**2 * 800.0) / (x_new * rating)
    assert per_line.at["ab", "kappa"] == pytest.approx(expected)
    assert per_line.at["ab", "dlr_new_cost"] == pytest.approx(
        annual_factor(20, 0.036, 0.015) * 80000.0 * 30.0 / KM_PER_MILE / rating
    )


@pytest.mark.parametrize("voltage_factor", [True, False])
def test_reconductoring_priced_at_the_lines_own_voltage(setup, voltage_factor):
    """lines.voltage_factor sets the voltage of new circuits, not the price of reconductoring existing lines."""
    base = setup[0]
    base.buses["county"] = ["p01001", "p01003"]
    route, exponent, length_factor = 100.0, -0.82, 1.25  # USD/MW per great-circle km at 500 kV
    pairs = pd.MultiIndex.from_tuples([("p01001", "p01003"), ("p01003", "p01001")])
    cost_model = TransmissionCostModel(
        pair_costs=pd.Series(route, index=pairs),
        field=pd.Series(route, index=["p01001", "p01003"]),
        voltage_exponent=exponent,
        dc_ratio=0.4,
        to_dollar_year=1.0,
        voltage_factor=voltage_factor,
    )
    table, per_line, _ = build(
        setup,
        voltage_factor=voltage_factor,
        cost_model=cost_model,
        length_factor=length_factor,
    )
    assert per_line.at["ab", "v_new"] == (345.0 if voltage_factor else 500.0)
    for v, ratio, km, capacity in [(138.0, 0.25, 16.09344, 200.0), (345.0, 0.5, 32.18688, 600.0)]:
        new_at_v = route * (v / 500.0) ** exponent * km / length_factor
        assert table.at[("ab", v), "reconductor_cost"] == pytest.approx(ratio * new_at_v * capacity)


def test_unlisted_voltage_class_is_refused(setup):
    base = setup[0]
    base.lines.loc["0", "v_nom"] = 69.0
    with pytest.raises(ValueError, match="69"):
        build(setup)


def test_new_build_cost_factor_prices_new_circuits_at_v_new():
    """capital_cost holds sum w_i u_i r(v_i); new circuits along the same routes cost sum w_i u_i r(v_new)."""
    members = pd.DataFrame(
        {"base": ["0", "1", "2"], "line": ["ab", "ab", "cd"], "v": [138.0, 345.0, 230.0], "share": [0.25, 0.75, 1.0]},
    )
    route = pd.Series({"0": 100.0, "1": 200.0, "2": 50.0})
    exponent = -1.0  # r(v) = 500 / v

    def r(v):
        return (v / 500.0) ** exponent

    unit = route * pd.Series({"0": r(138.0), "1": r(345.0), "2": r(230.0)})
    v_new = pd.Series({"ab": 345.0, "cd": 230.0, "ef": 500.0})
    factor = new_build_cost_factors(members, unit, v_new, exponent)
    mix = 0.25 * 100.0 * r(138.0) + 0.75 * 200.0 * r(345.0)
    assert factor["ab"] == pytest.approx((0.25 * 100.0 + 0.75 * 200.0) * r(345.0) / mix)
    assert factor["ab"] < 1.0  # the 138 kV share made the mix dearer than 345 kV circuits
    assert factor["cd"] == pytest.approx(1.0)  # one voltage, built at it
    assert factor["ef"] == 1.0  # no priced base line


def test_lines_above_max_length_are_not_reconductored(setup):
    table, _, _ = build(setup, reconductoring={**RECONDUCTORING, "max_length": 20.0})  # line 1 is 32 km
    low, high = table.loc[("ab", 138.0)], table.loc[("ab", 345.0)]
    assert low.reconductorable == pytest.approx(1.0)
    assert low.uprate == pytest.approx(200.0)
    assert high.reconductorable == pytest.approx(0.0)
    assert high.uprate == pytest.approx(0.0)
    assert high.reconductor_cost == pytest.approx(0.0)
    assert high.dlr_cost > 0  # DLR is still possible on long lines
