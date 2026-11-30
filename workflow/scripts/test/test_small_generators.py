"""electricity.min_unit_capacity: prepare_network removes small generators."""

import numpy as np
import pandas as pd
import pypsa
from prepare_network import drop_small_generators


def test_drop_small_generators():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=2, freq="h"))
    n.add("Bus", "a")
    n.add("Generator", "small_fixed", bus="a", carrier="oil", p_nom=5)
    n.add("Generator", "large_fixed", bus="a", carrier="oil", p_nom=50)
    # a site whose whole potential, its existing capacity included, is below the threshold
    n.add("Generator", "small_site", bus="a", carrier="solar", p_nom_extendable=True, p_nom_min=2, p_nom_max=8)
    n.add("Generator", "large_site", bus="a", carrier="solar", p_nom_extendable=True, p_nom_min=2, p_nom_max=80)
    n.add("Generator", "candidate", bus="a", carrier="CCGT", p_nom_extendable=True, p_nom_max=np.inf)
    n.generators_t.p_max_pu["small_site"] = [0.2, 0.3]

    assert drop_small_generators(n, 0).empty
    removed = drop_small_generators(n, 10)

    assert sorted(removed) == ["small_fixed", "small_site"]
    assert sorted(n.generators.index) == ["candidate", "large_fixed", "large_site"]
    assert "small_site" not in n.generators_t.p_max_pu
