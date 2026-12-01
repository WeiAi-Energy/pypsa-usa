"""The EIA hydro fleet with Breakthrough profiles (add_electricity.attach_hydro)."""

import os
import sys

import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from _helpers import get_multiindex_snapshots
from add_electricity import attach_hydro, hydro_profile_shapes

HOURS = pd.date_range("2016-01-01 00:00", periods=24, freq="h")


def _profiles(levels: dict) -> pd.DataFrame:
    """Constant MW output per Breakthrough unit."""
    return pd.DataFrame({unit: [mw] * len(HOURS) for unit, mw in levels.items()}, index=HOURS)


# EIA plants: 1 has Breakthrough units on site, 2 has none within reach, 9 is pumped storage
HY_PLANTS = pd.DataFrame({"lat": [45.0, 46.0], "lon": [-120.0, -118.0]}, index=[1, 2])
PS_PLANTS = pd.DataFrame({"lat": [40.0], "lon": [-110.0]}, index=[9])
# BE units: a and b at plant 1, c at the pumped-storage site, d 33 km from plant 2
BE_UNITS = pd.DataFrame(
    {"lat": [45.0, 45.005, 40.0, 46.3], "lon": [-120.001, -120.0, -110.0005, -118.0], "Pmax": [100, 300, 1000, 50]},
    index=[101, 102, 103, 104],
)
BE_OUTPUT = {101: 50.0, 102: 300.0, 103: 135.0, 104: 10.0}


@pytest.mark.fast
def test_profile_shapes_drop_pumped_storage_and_fall_back():
    shapes, fallback = hydro_profile_shapes(HY_PLANTS, BE_UNITS, _profiles(BE_OUTPUT), PS_PLANTS)

    # plant 1: the Pmax-weighted shape of a (0.5) and b (1.0)
    assert shapes[1].tolist() == pytest.approx([(0.5 * 100 + 1.0 * 300) / 400] * 24)
    # plant 2 falls back to the nearest units; the pumped-storage unit c is not among them
    assert fallback.tolist() == [2]
    assert shapes[2].tolist() == pytest.approx([(50 + 300 + 10) / 450] * 24)


@pytest.mark.fast
def test_attach_hydro_builds_the_fleet_from_eia(tmp_path):
    """One generator per EIA plant with its capacity-weighted vintage; pumped storage is not hydro."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 23:00", "inclusive": "both"},
        invest_periods=[2030],
    )
    n.set_investment_periods(periods=[2030])
    n.add("Bus", ["b1", "b2"], carrier="AC")

    plants = pd.DataFrame(
        {
            "prime_mover_code": ["HY", "HY", "PS"],
            "bus_assignment": ["b1", "b1", "b2"],
            "p_nom": [60.0, 40.0, 1000.0],
            "build_year": [1950, 2015, 1975],
            "plant_id_eia": [1, 1, 9],
            "latitude": [45.0, 45.0, 40.0],
            "longitude": [-120.0, -120.0, -110.0],
            "lifetime": [300.0, 30.0, 100.0],  # unit 1b retires in 2045, e.g. announced
        },
        index=["unit 1a", "unit 1b", "unit 9"],
    )
    pd.DataFrame(
        {"bus_id": [11, 12, 13, 14], "type": "hydro", "Pmax": BE_UNITS.Pmax.to_numpy()},
        index=pd.Index(BE_UNITS.index, name="plant_id"),
    ).to_csv(tmp_path / "plant.csv")
    pd.DataFrame({"sub_id": [21, 22, 23, 24]}, index=pd.Index([11, 12, 13, 14], name="bus_id")).to_csv(
        tmp_path / "bus2sub.csv",
    )
    pd.DataFrame(
        {"lat": BE_UNITS.lat.to_numpy(), "lon": BE_UNITS.lon.to_numpy()},
        index=pd.Index([21, 22, 23, 24], name="sub_id"),
    ).to_csv(tmp_path / "sub.csv")
    _profiles(BE_OUTPUT).rename_axis("UTC").to_csv(tmp_path / "hydro.csv")

    attach_hydro(
        n,
        plants,
        plants,
        be_plant_fn=tmp_path / "plant.csv",
        be_bus2sub_fn=tmp_path / "bus2sub.csv",
        be_sub_fn=tmp_path / "sub.csv",
        be_profile_fn=tmp_path / "hydro.csv",
    )

    hydro = n.generators[n.generators.carrier == "hydro"]
    assert hydro.index.tolist() == ["hydro 1 b1"]
    gen = hydro.loc["hydro 1 b1"]
    assert gen.p_nom == pytest.approx(100.0)
    assert gen.build_year == round(0.6 * 1950 + 0.4 * 2015)
    # the plant retires in the capacity-weighted retirement year of its units
    assert gen.build_year + gen.lifetime == pytest.approx(0.6 * 2250 + 0.4 * 2045)
    assert not gen.p_nom_extendable
    assert n.generators_t.p_max_pu["hydro 1 b1"].tolist() == pytest.approx([0.875] * 24)
