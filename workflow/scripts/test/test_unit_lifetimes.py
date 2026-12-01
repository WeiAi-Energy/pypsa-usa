"""Lifetimes of existing EIA units as ReEDS retires them (add_electricity.unit_lifetimes)."""

import os
import sys

import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from add_electricity import unit_lifetimes

COSTS = pd.DataFrame(
    {"lifetime": {"CCGT": 55.0, "OCGT": 55.0, "nuclear": 80.0, "hydro": 300.0, "4hr_battery_storage": 30.0}},
)
NO_ANNOUNCEMENT = pd.Timestamp("2100-01-01")


@pytest.mark.fast
def test_unit_lifetimes_follow_the_reeds_retirement_rule():
    units = pd.DataFrame(
        {
            "carrier": ["CCGT", "OCGT", "OCGT", "nuclear", "CCGT", "hydro", "battery", "other"],
            "prime_mover_code": ["CA", "GT", "GT", "ST", "CA", "PS", "BA", "OT"],
            "build_year": [2000, 1960, 1971, 1987, 1990, 1970, 2022, 1990],
            "generator_retirement_date": [NO_ANNOUNCEMENT] * 4 + [pd.Timestamp("2035-06-01")] + [NO_ANNOUNCEMENT] * 3,
        },
        index=["cc", "ct_old", "ct_at_limit", "nuke", "cc_announced", "phs", "bess", "unknown"],
    )

    lifetime = unit_lifetimes(units, COSTS, data_year=2026)

    retire = units.build_year + lifetime
    assert retire["cc"] == 2055  # build year + lifetime
    assert retire["ct_old"] == 1960 + 55 + 30  # past its age: 10-year steps to >= 2036
    assert retire["ct_at_limit"] == 2026 + 10  # 1971 + 55 = 2026 counts as past its age
    assert retire["nuke"] == 1987 + 80
    assert retire["cc_announced"] == 2035  # the announced year wins
    assert retire["phs"] == 1970 + 100  # pumped storage: 100 years, not the hydro 300
    assert retire["bess"] == 2022 + 30  # existing batteries take the 4 h battery lifetime
    assert retire["unknown"] == 1990 + 100  # the ReEDS default without a lifetime
