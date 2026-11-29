"""
Turn the Our Grid Future planned-transmission database into line and DC-link tables for the HIFLD grid.

Run by hand (not a workflow rule); it writes two CSVs next to the OGF data, which
``build_hifld_grid`` reads when ``model_topology.planned_transmission.enable`` is set::

    python workflow/scripts/prepare_ogf_planned_transmission.py \
        workflow/repo_data/OurGridFuture_PlannedTransmissionProjects_Oct2026

Selection (one row per OGF record)
----------------------------------
Estimated in-service year 2025-2030; status Construction, Under Construction, Permitting,
In Permitting / Siting, Permitted / Approved, Complete or In Service / Energized; change
type a new circuit and nothing else (records that also rebuild, upgrade or reconductor an
existing line are left out). Then removed: cross-border projects, Ocean Wind's offshore
export cables (project cancelled 2023), and projects that only connect a new substation
(loop-ins of an existing line and radial taps to a new substation; :data:`NEW_SUBSTATION_ONLY`).

Status tiers (:data:`STATUS_TIER`)
----------------------------------
* ``existing`` (Complete, In Service / Energized): built since the HIFLD data (Sep 2024);
  added at full capacity as part of today's grid (``planned`` 0).
* ``2030`` (Construction, Under Construction, Permitted / Approved): built by 2030
  whatever the policy; added at full capacity, flagged ``planned`` 1. The first
  investment period is not optimised for transmission, so these are the grid of 2030.
* ``candidate`` (Permitting, In Permitting / Siting): DC links are added with zero
  capacity, to be built by the optimisation after 2030 (no upper limit); AC lines are
  left out (a zero-capacity AC line cannot grow under the iterative impedance update).

AC lines (``OGF_planned_ac_lines.csv``)
---------------------------------------
Columns of ``build_hifld_grid.reduce_lines`` (``id, kv, dc, lon1, lat1, lon2, lat2,
route_km``) plus ``planned`` and the OGF record. A record's geometry is turned into a
graph and every branch of it becomes a line:

* part ends closer than ``SITE_RADIUS_KM`` (0.2 km, as ``build_hifld_grid``) are one node,
  and a part end that lies on another part's interior splits that part there (a T);
* an OGF substation of the project that lies on the route splits it there too;
* records drawn as route options keep only the shortest path between their two ends,
  duplicated parts are kept once, and parts that do not touch are joined across their
  nearest ends (the drawn pieces are one project);
* each chain between nodes that are not simple pass-throughs is one line.

Only the ends matter downstream: ``build_hifld_grid`` sizes and parameterises a line by
voltage class and great-circle length between its sites.

DC links (``OGF_planned_dclines.csv``)
--------------------------------------
The columns of Breakthrough Energy's ``dcline.csv`` (so the two concatenate), with
``from_bus_id``/``to_bus_id`` -1 and the end coordinates in ``from_lat`` ... ``to_lon``;
``build_hifld_grid`` puts each end on the nearest bus of the grid. Candidates have a
zero rating (``Pt``); ``project_capacity_mw`` keeps the project's own rating, from OGF
where it gives one, otherwise noted in ``capacity_source``.
"""

import argparse
import logging
from itertools import combinations, pairwise

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import substring

logger = logging.getLogger(__name__)

XLSX = "OurGridFuture_PlannedTransmissionProjects_Oct2026.xlsx"
SHP = "Shapefile/OurGridFuture_PlannedTransmissionProjects_Oct2026.shp"
OUT_AC = "OGF_planned_ac_lines.csv"
OUT_DC = "OGF_planned_dclines.csv"

SITE_RADIUS_KM = 0.2  # build_hifld_grid.SITE_RADIUS_KM
CRS_M = "EPSG:5070"
ID_OFFSET = 900_000_000  # clear of every HIFLD line ID

YEARS = (2025, 2030)
#: OGF status -> tier (see the module docstring).
STATUS_TIER = {
    "Complete": "existing",
    "In Service / Energized": "existing",
    "Construction": "2030",
    "Under Construction": "2030",
    "Permitted / Approved": "2030",
    "Permitting": "candidate",
    "In Permitting / Siting": "candidate",
}
STATUSES = tuple(STATUS_TIER)

#: Projects left out by record, with the reason.
EXCLUDE = {
    # cross-border (Hydro-Quebec imports; the HIFLD grid has nothing behind the border)
    "R-0017": "cross-border: Appalaches-Maine Interconnection (Quebec section of NECEC)",
    "R-0209": "cross-border: Hertel-New York Interconnection (Quebec section of CHPE)",
    "R-0095": "cross-border: Champlain Hudson Power Express (HVDC from the Canadian border)",
    "R-0096": "cross-border: Champlain Hudson Power Express (HVDC from the Canadian border)",
    "R-0097": "cross-border: Champlain Hudson Power Express (AC tie of the HVDC converter)",
    "R-0325": "cross-border: New England Clean Energy Connection (HVDC from the Canadian border)",
    # offshore wind export cables, project cancelled by Orsted in 2023
    "R-0361": "offshore wind export cables (Ocean Wind 1, cancelled 2023)",
    # the same project drawn twice as alternative routes: keep one (R-0009)
    "R-0010": "alternative route: Alma - Blair Southern Route Option (Northern R-0009 kept; check which was approved)",
}

#: Projects that only connect a new substation: a loop-in of an existing line, or a
#: radial tap to a new (load or storage) substation.
NEW_SUBSTATION_ONLY = {
    "R-0579": "loop-in: Cricket Valley - Dover (0.2 mi)",
    "R-0006": "loop-in: Alberhill (new 500 kV substation on an existing line)",
    "R-0642": "loop-in: Heard County - Tenaska",
    "R-0008": "loop-in: Alexandria - Big Oaks (Cassie's Crossing), line interconnection only",
    "R-0149": "loop-in: Daves Store 230 kV",
    "R-0330": "loop-in: Nimbus 230 kV Line Loop",
    "R-0289": "new substation: Manning 500/230 kV Substation Project",
    "R-0163": "radial to new substation: Edsall 230 kV",
    "R-0657": "radial to new substation: Centreport 230 kV",
    "R-0076": "radial to new substation: Carmel Church 230 kV",
    "R-0489": "radial to new substation: Ruther Glen 230 kV",
    "R-0299": "radial to new substation: Meadowville 230 kV",
    "R-0542": "radial to new substation: Tributary 230 kV",
    "R-0224": "radial to new substation: Jeffress 230 kV",
    "R-0068": "radial to new substation: Butler Farm 230 kV",
    "R-0035": "radial to new substation: BECO - DTC 230 kV",
    "R-0529": "radial to new substation: Swan Lake energy storage interconnection",
}

#: HVDC records: (model capacity MW, source, interconnection, note).
HVDC = {
    "R-0079": (1100, "OGF", "Western", "Cascade Renewable Transmission, Big Eddy - Harborton, submarine"),
    "R-0194": (
        5000,
        "OGF",
        "Eastern",
        "Grain Belt Express, Ford Co. KS - Indiana; the Missouri converter is not modelled",
    ),
    "R-0513": (2000, "OGF", "Eastern", "SOO Green, Mason City IA - Plano IL, underground"),
    "R-0528": (3000, "OGF", "Western", "SunZia, SunZia East NM - Pinal Central AZ"),
    "R-0541": (
        3000,
        "TransWest Express (OGF 4500 MW is the project total incl. the AC segment)",
        "Western",
        "TransWest Express DC segment, Wyoming Terminal - Intermountain",
    ),
    "R-0378": (1000, "LS Power fact sheet (May 2026)", "Western", "Power Santa Clara Valley, Grove - Skyline"),
    "R-0380": (
        1000,
        "CPUC Notice of Preparation, CEQAnet 2024071095 (Megawatts 1000)",
        "Western",
        "Power the South Bay, Albrae (Newark) - Baylands (NRS)",
    ),
}

#: Records whose name or segment says options are drawn as alternative routes: keep the
#: shortest path end to end.
ROUTE_OPTIONS_PATTERN = r"option"

#: A dead-end branch shorter than this (km) that ends at none of the project's substations
#: is a digitising remnant and is dropped.
SPUR_KM = 2.0


def _norm(s) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def load_selection(folder: str) -> pd.DataFrame:
    p = pd.read_excel(f"{folder}/{XLSX}", sheet_name="Planned Transmission Projects")
    for c in p.columns[p.dtypes.eq(object)]:
        p[c] = p[c].astype("string").str.strip().replace("", pd.NA)
    year = pd.to_numeric(p["Estimated in service year"], errors="coerce")
    ct = p["Change type"].fillna("")
    keep = (
        year.between(*YEARS)
        & p["Status"].isin(STATUSES)
        & ct.str.contains("New circuit")
        & ~ct.str.contains("Rebuild|Upgrade|Reconductor")
    )
    sel = p[keep].copy()
    sel["year"] = year[keep].astype(int)
    logger.info("Selected %d OGF records (%d mi).", len(sel), sel["Length (mi)"].sum())
    return sel


def _parts_m(geom) -> list[LineString]:
    parts = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
    return [LineString(np.asarray(p.coords)[:, :2]) for p in parts if len(p.coords) >= 2 and p.length > 0]


def record_branches(geom_m, project_subs_m, route_options: bool, tol_m: float) -> tuple[list[LineString], list[str]]:
    """Branches of one record (EPSG:5070 metres) and a note per operation applied."""
    notes = []
    parts = _parts_m(geom_m)

    # --- split at T-junctions (a part end on another part's interior) and at project substations
    cut_points = {i: [] for i in range(len(parts))}
    ends = [(i, Point(p.coords[k])) for i, p in enumerate(parts) for k in (0, -1)]
    for i, pt in ends:
        for j, q in enumerate(parts):
            if j == i or q.distance(pt) > tol_m:
                continue
            s = q.project(pt)
            if tol_m < s < q.length - tol_m:
                cut_points[j].append(s)
    n_t = sum(len(v) for v in cut_points.values())
    if n_t:
        notes.append(f"{n_t} T-junction(s)")
    n_sub = 0
    for sub in project_subs_m:
        for j, q in enumerate(parts):
            if q.distance(sub) <= tol_m:
                s = q.project(sub)
                if tol_m < s < q.length - tol_m:
                    cut_points[j].append(s)
                    n_sub += 1
    if n_sub:
        notes.append(f"{n_sub} intermediate substation(s)")
    pieces = []
    for j, q in enumerate(parts):
        cuts = sorted(set([0.0, *cut_points[j], q.length]))
        pieces += [substring(q, a, b) for a, b in pairwise(cuts) if b - a > 1.0]

    # --- graph: piece ends within tol are one node
    pts = np.array([c for p in pieces for c in (p.coords[0][:2], p.coords[-1][:2])])
    node = np.arange(len(pts))

    def find(a):
        while node[a] != a:
            node[a] = node[node[a]]
            a = node[a]
        return a

    for a, b in combinations(range(len(pts)), 2):
        if np.hypot(*(pts[a] - pts[b])) <= tol_m:
            ra, rb = find(a), find(b)
            if ra != rb:
                node[max(ra, rb)] = min(ra, rb)
    label = np.array([find(a) for a in range(len(pts))])
    xy = {k: pts[label == k].mean(axis=0) for k in np.unique(label)}
    graph = nx.MultiGraph()
    for k, p in enumerate(pieces):
        u, v = label[2 * k], label[2 * k + 1]
        if u != v:
            graph.add_edge(u, v, geom=p, length=p.length)

    # --- join components across their nearest nodes
    comps = [list(c) for c in nx.connected_components(graph)]
    if len(comps) > 1:
        notes.append(f"{len(comps)} unconnected pieces joined")
    while len(comps) > 1:
        best = None
        for a, b in combinations(range(len(comps)), 2):
            for u in comps[a]:
                for v in comps[b]:
                    d = np.hypot(*(xy[u] - xy[v]))
                    if best is None or d < best[0]:
                        best = (d, u, v)
        d, u, v = best
        graph.add_edge(u, v, geom=LineString([xy[u], xy[v]]), length=d, bridge=True)
        comps = [list(c) for c in nx.connected_components(graph)]

    # --- route options: shortest path between the two farthest nodes. Not the farthest
    # dead ends: where several options leave the same substation it is no dead end
    # (MN Energy Connection), and its options' far ends can lie next to each other.
    if route_options:
        a, b = max(combinations(graph.nodes, 2), key=lambda uv: np.hypot(*(xy[uv[0]] - xy[uv[1]])))
        path = nx.shortest_path(nx.Graph(graph), a, b, weight="length")
        path_graph = nx.MultiGraph()
        for u, v in pairwise(path):
            e = min(graph.get_edge_data(u, v).values(), key=lambda d: d["length"])
            path_graph.add_edge(u, v, **e)
        notes.append("route options: shortest end-to-end path")
        graph = path_graph

    # --- duplicated parts: one edge per node pair
    simple = nx.Graph()
    dup = 0
    for u, v, d in graph.edges(data=True):
        if simple.has_edge(u, v):
            dup += 1
            if d["length"] < simple[u][v]["length"]:
                simple[u][v].update(d)
        else:
            simple.add_edge(u, v, **d)
    if dup:
        notes.append(f"{dup} duplicated part(s) dropped")

    # --- chains between key nodes become branches: nodes that are not a simple
    # pass-through (degree != 2) and nodes at one of the project's substations
    at_sub = {k for k in simple.nodes if any(np.hypot(*(xy[k] - (p.x, p.y))) <= tol_m for p in project_subs_m)}

    def chains(simple):
        key = {k for k in simple.nodes if simple.degree(k) != 2} | (at_sub & set(simple.nodes))
        if not key:  # a ring: break it at its farthest node pair
            key = set(max(combinations(simple.nodes, 2), key=lambda uv: np.hypot(*(xy[uv[0]] - xy[uv[1]]))))
        out, seen = [], set()
        for k in key:
            for nb in simple.neighbors(k):
                if (k, nb) in seen:
                    continue
                chain = [k, nb]
                while chain[-1] not in key:
                    chain.append(next(w for w in simple.neighbors(chain[-1]) if w != chain[-2]))
                for u, v in pairwise(chain):
                    seen |= {(u, v), (v, u)}
                out.append(chain)
        return out

    # drop short dead-end remnants (repeat: removing one can expose another)
    pruned = 0
    while True:
        spurs = [
            c
            for c in chains(simple)
            if len(simple) > 2
            and (simple.degree(c[0]) == 1) != (simple.degree(c[-1]) == 1)  # exactly one dead end
            and sum(simple[u][v]["length"] for u, v in pairwise(c)) < SPUR_KM * 1000
            and (c[0] if simple.degree(c[0]) == 1 else c[-1]) not in at_sub
        ]
        if not spurs:
            break
        for c in spurs:
            simple.remove_nodes_from(
                [k for k in c if simple.degree(k) <= 2 and k != (c[-1] if simple.degree(c[0]) == 1 else c[0])]
            )
            pruned += 1
        simple.remove_nodes_from([k for k in list(simple.nodes) if simple.degree(k) == 0])
    if pruned:
        notes.append(f"{pruned} short dead end(s) dropped")

    branches = []
    for c in chains(simple):
        length = sum(simple[u][v]["length"] for u, v in pairwise(c))
        branches.append((LineString([xy[c[0]], xy[c[-1]]]), length))
    if len(branches) > 1:
        notes.append(f"split into {len(branches)} lines")
    return branches, notes


def build_ac(sel: pd.DataFrame, geoms: gpd.GeoSeries, subs: gpd.GeoDataFrame) -> pd.DataFrame:
    def to_ll(xs, ys):
        return gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=CRS_M).to_crs(4326)

    rows = []
    for _, r in sel.iterrows():
        geom = geoms.loc[r["Record ID"]]
        name = _norm(r["Project name"])
        mine = subs[subs["proj_key"].apply(lambda keys: any(name in k or k in name for k in keys if k))]
        route_options = bool(
            pd.Series([r["Project name"], r["Segment"]])
            .fillna("")
            .str.lower()
            .str.contains(ROUTE_OPTIONS_PATTERN)
            .any()
        )
        branches, notes = record_branches(geom, list(mine.geometry), route_options, SITE_RADIUS_KM * 1000)
        for k, (seg, length) in enumerate(branches):
            (x0, y0), (x1, y1) = seg.coords[0], seg.coords[-1]
            rows.append(
                (
                    r["Record ID"],
                    k,
                    r["Project name"],
                    r["Segment"],
                    r["Maximum voltage (kV)"],
                    r["year"],
                    r["Status"],
                    x0,
                    y0,
                    x1,
                    y1,
                    length / 1000,
                    "; ".join(notes),
                )
            )
    ac = pd.DataFrame(
        rows,
        columns=[
            "record_id",
            "branch",
            "project",
            "segment",
            "kv",
            "est_year",
            "status",
            "x0",
            "y0",
            "x1",
            "y1",
            "route_km",
            "processing",
        ],
    )
    p0, p1 = to_ll(ac.x0, ac.y0), to_ll(ac.x1, ac.y1)
    ac["lon1"], ac["lat1"], ac["lon2"], ac["lat2"] = p0.x, p0.y, p1.x, p1.y
    ac["id"] = ID_OFFSET + np.arange(len(ac))
    ac["dc"] = 0
    ac["tier"] = ac.status.map(STATUS_TIER)
    ac["planned"] = (ac.tier == "2030").astype(int)
    cols = [
        "id",
        "kv",
        "dc",
        "lon1",
        "lat1",
        "lon2",
        "lat2",
        "route_km",
        "planned",
        "tier",
        "record_id",
        "branch",
        "project",
        "segment",
        "est_year",
        "status",
        "processing",
    ]
    return ac[cols].round({"lon1": 6, "lat1": 6, "lon2": 6, "lat2": 6, "route_km": 3})


def record_ends(geom) -> tuple[float, float, float, float]:
    """Route termini (lon/lat): the farthest pair of part ends not joined to another part."""
    parts = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
    pts = [(i, p.coords[k][:2]) for i, p in enumerate(parts) for k in (0, -1)]
    if len(parts) > 1:
        g = gpd.GeoSeries([Point(xy) for _, xy in pts], crs=4326).to_crs(CRS_M)
        free = [
            pts[a][1]
            for a in range(len(pts))
            if min(g.iloc[a].distance(g.iloc[b]) for b in range(len(pts)) if pts[b][0] != pts[a][0])
            > SITE_RADIUS_KM * 1000
        ]
        cand = free if len(free) >= 2 else [xy for _, xy in pts]
    else:
        cand = [xy for _, xy in pts]
    gc = gpd.GeoSeries([Point(xy) for xy in cand], crs=4326).to_crs(CRS_M)
    a, b = max(combinations(range(len(cand)), 2), key=lambda ab: gc.iloc[ab[0]].distance(gc.iloc[ab[1]]))
    return (*cand[a], *cand[b])


def build_dc(sel: pd.DataFrame, geoms_ll: gpd.GeoSeries) -> pd.DataFrame:
    rows = []
    for rid, (mw, source, ic, note) in HVDC.items():
        r = sel.set_index("Record ID").loc[rid]
        lon0, lat0, lon1, lat1 = record_ends(geoms_ll.loc[rid])
        tier = STATUS_TIER[r["Status"]]
        rating = 0.0 if tier == "candidate" else float(mw)  # a candidate is built by the optimisation
        rows.append(
            {
                "dcline_id": f"OGF-{rid}",
                "from_bus_id": -1,
                "to_bus_id": -1,
                "status": 1,
                "Pf": rating,
                "Pt": rating,
                "Qf": 0,
                "Qt": 0,
                "Vf": 1,
                "Vt": 1,
                "Pmin": -rating,
                "Pmax": rating,
                "QminF": 0,
                "QmaxF": 0,
                "QminT": 0,
                "QmaxT": 0,
                "loss0": 0,
                "loss1": 0,
                "muPmin": 0,
                "muPmax": 0,
                "muQminF": 0,
                "muQmaxF": 0,
                "muQminT": 0,
                "muQmaxT": 0,
                "from_interconnect": ic,
                "to_interconnect": ic,
                "from_lat": round(lat0, 6),
                "from_lon": round(lon0, 6),
                "to_lat": round(lat1, 6),
                "to_lon": round(lon1, 6),
                "planned": int(tier == "2030"),
                "tier": tier,
                "project_capacity_mw": float(mw),
                "record_id": rid,
                "project": r["Project name"],
                "est_year": int(r["year"]),
                "status_ogf": r["Status"],
                "ogf_capacity_mw": r["Capacity (MW)"],
                "capacity_source": source,
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def main(folder: str):
    sel = load_selection(folder)
    excluded = {**EXCLUDE, **NEW_SUBSTATION_ONLY}
    gone = sel["Record ID"].isin(excluded)
    for rid in sel.loc[gone, "Record ID"]:
        logger.info("Excluded %s: %s", rid, excluded[rid])
    sel = sel[~gone]

    shp = gpd.read_file(f"{folder}/{SHP}").set_index("RecordID")
    geoms_ll = shp.geometry
    geoms_m = geoms_ll.to_crs(CRS_M)

    s = pd.read_excel(f"{folder}/{XLSX}", sheet_name="Substations in Planned Projects")
    subs = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s["Longitude"], s["Latitude"]), crs=4326).to_crs(CRS_M)
    subs["proj_key"] = (
        s["Planned project"].fillna("").astype(str).str.split(r"[;,]").apply(lambda xs: [_norm(x) for x in xs])
    )

    is_dc = sel["Record ID"].isin(HVDC)
    ac_candidates = ~is_dc & (sel["Status"].map(STATUS_TIER) == "candidate")
    logger.info(
        "Left out %d AC record(s) (%.0f mi) still in permitting: AC candidates are not modelled.",
        int(ac_candidates.sum()),
        sel.loc[ac_candidates, "Length (mi)"].sum(),
    )
    ac = build_ac(sel[~is_dc & ~ac_candidates], geoms_m, subs)
    dc = build_dc(sel[is_dc], geoms_ll)
    ac.to_csv(f"{folder}/{OUT_AC}", index=False)
    dc.to_csv(f"{folder}/{OUT_DC}", index=False)
    logger.info("Wrote %d AC line(s) from %d record(s) and %d DC link(s).", len(ac), ac.record_id.nunique(), len(dc))
    logger.info(
        "AC lines by tier: %s; DC links by tier: %s", ac.tier.value_counts().to_dict(), dc.tier.value_counts().to_dict()
    )
    split = ac.groupby("record_id").filter(lambda g: len(g) > 1 or g.processing.iat[0] != "")
    if not split.empty:
        logger.info(
            "Records reshaped:\n%s",
            split.groupby("record_id")
            .agg(project=("project", "first"), lines=("id", "size"), processing=("processing", "first"))
            .to_string(),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("folder", help="the OurGridFuture_PlannedTransmissionProjects_Oct2026 folder")
    main(parser.parse_args().folder)
