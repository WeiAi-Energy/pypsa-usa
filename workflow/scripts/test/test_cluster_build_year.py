"""Clustering keeps the averaged build_year of generators and storage units (cluster_network.clustering_for_n_clusters)."""

import os
import sys

import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from cluster_network import clustering_for_n_clusters


@pytest.mark.fast
def test_clustering_rounds_the_averaged_build_year(base_network):
    """Averaging two 2030 units gives 2029.9999999999998, which a cast to int truncated to 2029."""
    n = base_network
    gas = ["gas1", "gas2"]
    n.generators.loc[gas, "bus"] = ["z2", "z3"]
    n.generators.loc[gas, "p_nom"] = [1.0, 41.0]
    n.generators.loc[gas, "p_nom_extendable"] = False
    n.generators.loc[gas, "build_year"] = 2030

    clustered = clustering_for_n_clusters(
        n,
        2,
        custom_busmap=pd.Series({"z1": "z1", "z2": "X", "z3": "X"}),
        aggregate_carriers=["gas"],
        aggregation_strategies={"generators": {"build_year": "capacity_weighted_average"}},
    ).n

    assert clustered.generators.at["X gas", "build_year"] == 2030
    assert "build_year_float" not in clustered.generators
    assert "build_year_float" not in n.generators

    n.generators.loc[gas, "build_year"] = [1950, 1961]
    n.generators.loc[gas, "p_nom"] = [1.0, 2.0]
    clustered = clustering_for_n_clusters(
        n,
        2,
        custom_busmap=pd.Series({"z1": "z1", "z2": "X", "z3": "X"}),
        aggregate_carriers=["gas"],
        aggregation_strategies={"generators": {"build_year": "capacity_weighted_average"}},
    ).n
    assert clustered.generators.at["X gas", "build_year"] == round((1950 + 2 * 1961) / 3)


@pytest.mark.fast
def test_clustering_keeps_the_vintage_and_lifetime_of_storage(base_network):
    """Storage units take their capacity-weighted build_year and lifetime, not pypsa's 0 and inf."""
    n = base_network
    n.add(
        "StorageUnit",
        ["bess2", "bess3"],
        bus=["z2", "z3"],
        carrier="battery",
        p_nom=[100.0, 300.0],
        max_hours=4,
        build_year=[2022, 2026],
        lifetime=20,
    )

    storage = clustering_for_n_clusters(
        n,
        2,
        custom_busmap=pd.Series({"z1": "z1", "z2": "X", "z3": "X"}),
        aggregate_carriers=[],
    ).n.storage_units

    assert storage.at["X battery", "build_year"] == round(0.25 * 2022 + 0.75 * 2026)
    assert storage.at["X battery", "lifetime"] == pytest.approx(20)
    assert storage.at["z1 battery", "build_year"] == 2030
    assert "build_year_float" not in storage
    assert "build_year_float" not in n.storage_units
