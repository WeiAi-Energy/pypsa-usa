"""Planned transmission (model_topology.planned_transmission): OGF preprocessing and the planned-capacity column."""

import pandas as pd
import pypsa
import pytest
from build_base_network import add_branches_from_file, add_dclines_from_file
from constants import PLANNED_LINE_COL, PLANNED_LINK_COL
from prepare_ogf_planned_transmission import record_branches
from pypsa.clustering.spatial import get_clustering_from_busmap
from regional_cost import LINE_CAPEX_STRATEGIES
from shapely.geometry import LineString, MultiLineString, Point

TOL = 200.0  # m, SITE_RADIUS_KM


def ends(branches):
    """Unordered end pairs of the branches, rounded to 0.1 km."""
    return sorted(
        tuple(sorted((round(x / 100), round(y / 100)) for x, y in (b.coords[0], b.coords[-1]))) for b, _ in branches
    )


def test_t_junction_splits_into_three_lines():
    main = LineString([(0, 0), (100_000, 0)])
    branch = LineString([(50_000, 50), (50_000, 40_000)])  # ends on main's interior
    branches, notes = record_branches(MultiLineString([main, branch]), [], False, TOL)
    assert len(branches) == 3
    assert ends(branches) == sorted([((0, 0), (500, 0)), ((500, 0), (1000, 0)), ((500, 0), (500, 400))])
    assert any("T-junction" in s for s in notes)


def test_route_options_keep_the_shortest_path():
    north = LineString([(0, 0), (50_000, 30_000), (100_000, 0)])
    south = LineString([(0, 0), (50_000, -10_000), (100_000, 0)])
    branches, _ = record_branches(MultiLineString([north, south]), [], True, TOL)
    assert len(branches) == 1
    assert ends(branches) == [((0, 0), (1000, 0))]
    assert branches[0][1] == pytest.approx(south.length)


def test_short_dead_end_is_dropped_but_a_long_branch_is_kept():
    main = LineString([(0, 0), (100_000, 0)])
    stub = LineString([(40_000, 0), (40_000, 1_000)])  # 1 km remnant
    branch = LineString([(60_000, 0), (60_000, 30_000)])  # 30 km real branch
    branches, notes = record_branches(MultiLineString([main, stub, branch]), [], False, TOL)
    assert ends(branches) == sorted([((0, 0), (600, 0)), ((600, 0), (1000, 0)), ((600, 0), (600, 300))])
    assert any("dead end" in s for s in notes)


def test_unconnected_pieces_are_joined_into_one_line():
    a = LineString([(0, 0), (40_000, 0)])
    b = LineString([(45_000, 0), (100_000, 0)])  # 5 km gap
    branches, notes = record_branches(MultiLineString([a, b]), [], False, TOL)
    assert ends(branches) == [((0, 0), (1000, 0))]
    assert any("joined" in s for s in notes)


def test_intermediate_substation_splits_the_line():
    line = LineString([(0, 0), (100_000, 0)])
    branches, _ = record_branches(line, [Point(30_000, 100)], False, TOL)
    assert ends(branches) == sorted([((0, 0), (300, 0)), ((300, 0), (1000, 0))])


def test_duplicated_part_is_kept_once():
    a = LineString([(0, 0), (100_000, 0)])
    branches, _ = record_branches(MultiLineString([a, LineString(a.coords[::-1])]), [], False, TOL)
    assert len(branches) == 1


@pytest.fixture
def three_buses():
    n = pypsa.Network()
    n.add("Bus", ["1", "2", "3"], v_nom=345.0, x=[0.0, 0.1, 1.0], y=0.0, carrier="AC")
    return n


def test_planned_flag_becomes_planned_capacity(tmp_path, three_buses):
    branch = pd.DataFrame(
        {
            "from_bus_id": ["1", "2", "1"],
            "to_bus_id": ["3", "3", "2"],
            "r": 0.01,
            "x": 0.1,
            "b": 0.0,
            "rateA": [400.0, 400.0, 500.0],
            "branch_device_type": ["Line", "Line", "Transformer"],
            "interconnect": "Western",
            "planned": [0, 1, 0],
        },
        index=pd.Index([0, 1, 2], name="branch_id"),
    )
    branch.to_csv(tmp_path / "branch.csv")
    n = add_branches_from_file(three_buses, tmp_path / "branch.csv")
    assert n.lines[PLANNED_LINE_COL].to_dict() == {"0": 0.0, "1": 400.0}

    dcline = pd.DataFrame(
        {"from_bus_id": ["1", "2"], "to_bus_id": ["3", "3"], "Pt": [190.0, 1000.0], "planned": [0, 1]},
        index=pd.Index([0, "OGF-R-1"], name="dcline_id"),
    )
    dcline.to_csv(tmp_path / "dcline.csv")
    n = add_dclines_from_file(n, tmp_path / "dcline.csv")
    assert n.links[PLANNED_LINK_COL].to_dict() == {
        "0_fwd": 0.0,
        "OGF-R-1_fwd": 1000.0,
        "0_rev": 0.0,
        "OGF-R-1_rev": 1000.0,
    }


def test_planned_capacity_is_summed_when_lines_merge(three_buses):
    """Clustering merges a planned and an existing line without the consense strategy raising."""
    n = three_buses
    n.add("Line", ["a", "b"], bus0=["1", "2"], bus1=["3", "3"], x=0.1, r=0.01, s_nom=[400.0, 300.0], length=100.0)
    n.lines[PLANNED_LINE_COL] = [0.0, 300.0]
    busmap = pd.Series({"1": "west", "2": "west", "3": "east"})
    clustered = get_clustering_from_busmap(n, busmap, line_strategies=LINE_CAPEX_STRATEGIES).n
    assert len(clustered.lines) == 1
    assert clustered.lines[PLANNED_LINE_COL].iat[0] == pytest.approx(300.0)
    assert clustered.lines.s_nom.iat[0] == pytest.approx(700.0)


def test_planned_flag_comes_from_the_table(tmp_path):
    """Lines built since the HIFLD data keep planned 0 (today's grid); every OGF line is marked ogf."""
    from build_hifld_grid import read_planned_lines

    table = pd.DataFrame(
        {
            "id": [900_000_000, 900_000_001, 900_000_002],
            "kv": [345, 500, 345],
            "dc": 0,
            "lon1": 0.0,
            "lat1": 0.0,
            "lon2": 1.0,
            "lat2": 1.0,
            "route_km": 100.0,
            "planned": [0, 1, 1],
            "tier": ["existing", "2030", "2030"],
            "record_id": ["R-1", "R-2", "R-3"],
        },
    )
    table.to_csv(tmp_path / "ac.csv", index=False)
    lines = read_planned_lines(tmp_path / "ac.csv")
    assert lines.planned.tolist() == [0, 1, 1]
    assert lines.ogf.tolist() == [1, 1, 1]


def test_route_options_from_a_shared_substation_span_the_whole_route():
    """Two options leave the far substation together: the ends are the two farthest nodes, not dead ends."""
    # both options start at (0, 0) and end at (100 km, 0) and (100 km, 3 km): (0, 0) has degree 2
    a = LineString([(0, 0), (50_000, 20_000), (100_000, 0)])
    b = LineString([(0, 0), (50_000, -20_000), (100_000, 3_000)])
    branches, _ = record_branches(MultiLineString([a, b]), [], True, TOL)
    assert len(branches) == 1
    (x0, _), (x1, _) = branches[0][0].coords[0], branches[0][0].coords[-1]
    assert abs(x1 - x0) == pytest.approx(100_000)


def test_planned_end_does_not_move_an_hifld_site():
    """A planned line joining an HIFLD site within 0.2 km leaves the site where the HIFLD endpoints are."""
    from build_hifld_grid import build_sites

    ac = pd.DataFrame(
        {
            "id": [1, 900_000_000],
            "kv": [345.0, 345.0],
            "dc": 0,
            "lon1": [-100.0, -100.001],  # ~85 m apart: one site
            "lat1": [40.0, 40.0],
            "lon2": [-99.0, -98.0],
            "lat2": [40.0, 40.0],
            "route_km": [85.0, 170.0],
            "ogf": [0, 1],
        },
    )
    ac, bus0, bus1, site_xy = build_sites(ac)
    assert bus0[0] == bus0[1]
    assert site_xy.loc[bus0[0], "lon"] == pytest.approx(-100.0)
    # a site of planned ends only takes their mean
    assert site_xy.loc[bus1[1], "lon"] == pytest.approx(-98.0)
