(data-planned-transmission)=
# Planned Transmission

`model_topology: planned_transmission` adds the high-voltage transmission projects that are being
built or are close to being built to the HIFLD nodal network (`transmission_network: hifld`). This
page describes every step from the source database to the model network, and every assumption made
along the way.

## Why

The HIFLD network represents the existing transmission as of 2024. Projects completed since then
and projects that will be in service by 2030 are missing. Their construction is far advanced and
their lead time long, so no policy in the model can still change them before 2030. The model takes
them as given and optimises transmission only after 2030.

## Source data

[Our Grid Future Planned Transmission Projects National Database](https://ourgridfuture.org),
Horizon Climate Group, October 2026 (data last updated 1 October 2026):

> Abramson, E., Ramsay, E., McFarlane, D., Prorok, M., Gastelum, D., Chilcote, M., *Our Grid Future
> Planned Transmission Projects National Database*, Horizon Climate Group, October 2026.

The database lists 230 kV and higher projects. Records by status, as spelled in the database:

| Status | Records | Projects | Miles | Records in service 2025-2030 | Tier (see below) |
| --- | ---: | ---: | ---: | ---: | --- |
| Planning | 218 | 209 | 16,242 | 94 | not selected |
| Engineering, design, and routing | 150 | 140 | 6,898 | 109 | not selected |
| Construction | 98 | 86 | 4,906 | 82 | `2030` |
| (missing) | 84 | 83 | 2,717 | 57 | not selected |
| Permitting | 84 | 66 | 6,646 | 70 | `candidate` |
| Complete | 50 | 45 | 2,377 | 14 | `existing` |
| In Permitting / Siting | 26 | 26 | 1,959 | 22 | `candidate` |
| Permitted / Approved | 9 | 7 | 1,294 | 9 | `2030` |
| On hold | 6 | 4 | 330 | 2 | not selected |
| In Service / Energized | 3 | 3 | 283 | 2 | `existing` |
| On Hold | 2 | 2 | 258 | 2 | not selected |
| Hold | 1 | 1 | 25 | 1 | not selected |
| Proposed | 1 | 1 | 131 | 0 | not selected |
| Terminated | 1 | 1 | 176 | 1 | not selected |
| Under Construction | 1 | 1 | 281 | 1 | `2030` |
| **Total** | **734** | **667** | **44,524** | **466** | |

Projects are counted per status; 7 projects have segments of different statuses, so the project
column sums to more than 667. Miles are OGF's `Length (mi)`.

## Selection

| Step | Records | Miles |
|---|---:|---:|
| All records | 734 | 44,524 |
| Estimated in-service year 2025-2030 | 466 | 24,820 |
| Status Complete, In Service / Energized, Construction, Under Construction, Permitted / Approved, Permitting or In Permitting / Siting | 200 | 13,484 |
| Change type a new circuit (greenfield or existing right-of-way) | 132 | 11,711 |
| Without records that also rebuild, upgrade or reconductor an existing line | 130 | 11,347 |

Planning, engineering, on-hold and terminated projects and records without a year are not selected.
Upgrades, rebuilds and reconductoring of existing lines are not added: the lines they work on are
already in HIFLD, and the uprate they bring is not given in the database. Two records that combine a
new circuit with an upgrade or rebuild (Central Illinois Grid Transformation R-0088, Tonkawa - Ranger
Camp R-0538) are left out with them.

Then excluded (25 records):

- **Cross-border projects** (6 records): Champlain Hudson Power Express (R-0095, R-0096 and its AC tie
  R-0097), New England Clean Energy Connection (R-0325), and their Quebec sections Hertel - New York
  (R-0209) and Appalaches - Maine (R-0017). They bring Hydro-Quebec imports; the HIFLD network has no
  bus beyond the border.
- **Ocean Wind BL England - Oyster Creek** (R-0361): the export cables of the Ocean Wind 1 offshore
  wind farm, which Orsted cancelled in 2023
  ([UPI](https://www.upi.com/Top_News/US/2023/11/01/danish-energy-company-orsted-cancels-new-jersey-wind-projects/3411698854948/));
  the database still lists it as under construction. Offshore wind connections are modelled
  separately in any case.
- **Projects that only connect a new substation** (17 records): loop-ins of an existing line into a new
  substation (Cricket Valley - Dover, Alberhill, Heard County - Tenaska, Alexandria - Big Oaks, Daves
  Store, Nimbus Line Loop, Manning 500/230 kV) and radial taps to a new load or storage substation
  (Edsall, Centreport, Carmel Church, Ruther Glen, Meadowville, Tributary, Jeffress, Butler Farm,
  BECO - DTC, Swan Lake energy storage). They add no transfer path between existing network nodes;
  at county resolution a radial tap would even create a spurious one.
- **A duplicated alternative**: Alma - Blair is listed twice, as a Northern (R-0009) and a Southern
  (R-0010) route option with the same ends. The Northern option is kept; which route was approved
  has not been checked.

Projects that lie entirely within one county are kept. At county resolution their lines disappear in
the clustering, but they can link other planned lines (e.g. the ERCOT 765 kV and 345 kV chains) and
are needed for the network to stay connected before it is clustered.

## Status tiers

| Tier | OGF status | Treatment |
|---|---|---|
| `existing` | Complete, In Service / Energized | Built since the HIFLD data; added at full capacity as part of today's grid |
| `2030` | Construction, Under Construction, Permitted / Approved | Built by 2030 whatever the policy; added at full capacity as the grid of 2030 (`planned` = 1) |
| `candidate` | Permitting, In Permitting / Siting | HVDC: added with zero capacity, built by the optimisation after 2030. AC: left out (54 records, 3,633 mi) |

AC candidates are left out because a zero-capacity AC line cannot be built in this model. Line
impedance follows capacity in the iterative solve (pypsa-bill): with the fixed-point method a line
started at (near) zero keeps an impedance so high that expanding it brings no benefit, and with the
sequential LP the proximal term is divided by the previous capacity, which pins the line near zero.
Most of these projects would open corridors with no existing line at county resolution, so they
cannot be represented as an expansion of an existing line either. HVDC links are controllable, have
no impedance, and can start from zero.

Result:

| | Records | Model branches | Great-circle km | Share of today's MW-km* |
|---|---:|---:|---:|---:|
| AC `existing` | 7 | 9 lines | 661 | 0.18 % |
| AC `2030` | 37 | 53 lines | 4,978 | 2.39 % |
| HVDC `existing` (SunZia) | 1 | 1 link | 563 | 0.46 % |
| HVDC `2030` (TransWest Express DC) | 1 | 1 link | 521 | 0.43 % |
| HVDC `candidate` | 5 | 5 links at 0 MW | 1,682 | (1.76 % at project size) |

\* Capacity x great-circle length x `lines.length_factor` (1.25), against about 459 TW-km of the HIFLD
base network, with the voltage-class ratings below. An estimate on the unclustered network.

Built, under construction and permitted projects together add about 3.5 % to the MW-km of the 2024
grid by 2030, about 0.58 % a year, close to the 0.7 % a year average expansion of the past 15 years.

## From routes to lines

`workflow/scripts/prepare_ogf_planned_transmission.py` turns every selected AC record into one or more
lines between two points. Only the ends of a line matter downstream: `build_hifld_grid` sizes and
parameterises a line by its voltage class and the great-circle distance between its sites, and
`build_base_network` sets `Line.length` to that distance times `lines.length_factor`, as for HIFLD
lines. The surveyed route length (and OGF's `Length (mi)`) is not used.

The route of a record is turned into a graph (in EPSG:5070 metres):

1. **Joints.** Part ends closer than 0.2 km are one node. This is `SITE_RADIUS_KM` of
   `build_hifld_grid`, the radius HIFLD endpoints are clustered with.
2. **T-junctions.** A part end that lies within 0.2 km of the interior of another part splits that part
   there.
3. **Intermediate substations.** A substation listed for the project in the substation table that lies
   within 0.2 km of the route splits it there, so the line connects at that substation.
4. **Unconnected pieces.** Pieces that do not touch are joined across their nearest ends: a record is
   one project, and the gaps are typically sections that reuse existing structures.
5. **Route options.** Records whose name or segment says "option" are drawn with alternative routes;
   only the shortest path between the two farthest nodes of the graph is kept. (The farthest nodes,
   not the farthest dead ends: where several options leave the same substation it is not a dead end.)
6. **Duplicated parts.** Parallel edges between the same two nodes are kept once. A double-circuit line
   is not inferred from the geometry (the database has no circuit count).
7. **Remnants.** A dead-end branch shorter than 2 km that ends at none of the project's substations
   is a digitising remnant and is dropped.
8. **Lines.** Every chain between nodes that are not a simple pass-through (degree other than 2, or at
   a project substation) becomes a line.

The ends of a single-part route are its first and last point. For multi-part routes the first point
of the first part and the last point of the last part can lie mid-route (the parts are not ordered;
e.g. 270 km off for SunZia), which is why the graph is used.

Records split this way include Northern Missouri Grid Transformation (Denny - Zachary - Maywood with
a branch to Thomas Hill), Colorado's Power Pathway (Tundra - Sandstone - May Valley - Goose Creek -
Canal Crossing - Fort St Vrain and Sandstone - Harvest Mile), Bearkat - North McCamey - Sand Lake,
Crossroads - Hobbs - Roadrunner, Northland Reliability, Sweatt - Whidden and the TransWest Express AC
segment (Intermountain - Crystal - Eldorado). The `processing` column of the output records what was
done to each record. 62 lines come from 44 records.

## HVDC links

| Project | Tier | Rating (MW) | Source of the rating |
|---|---|---:|---|
| SunZia, SunZia East NM - Pinal Central AZ | existing | 3,000 | OGF |
| TransWest Express DC segment, Wyoming Terminal - Intermountain | 2030 | 3,000 | OGF's 4,500 MW is the project total including the 500 kV AC segment |
| Grain Belt Express, Ford Co. KS - Indiana | candidate | (5,000) | OGF |
| SOO Green, Mason City IA - Plano IL | candidate | (2,000) | OGF |
| Cascade Renewable Transmission, Big Eddy - Harborton | candidate | (1,100) | OGF |
| Power Santa Clara Valley, Grove - Skyline | candidate | (1,000) | [LS Power fact sheet, May 2026](https://www.lspowergrid.com/wp-content/uploads/Power-Santa-Clara-Valley-2-Pager_May26.pdf) |
| Power the South Bay, Albrae (Newark) - Baylands (NRS) | candidate | (1,000) | CPUC Notice of Preparation, [CEQAnet 2024071095](https://ceqanet.lci.ca.gov/2024071095) ("Megawatts 1000") |

Candidates enter at 0 MW; the project rating in brackets is kept for reference
(`project_capacity_mw`) and does not bound the optimisation. Greenlink North and West are 525 kV but
AC and are treated as AC lines. The ends are the route termini (farthest pair of unjoined part
ends). Grain Belt Express is one link from Kansas to Indiana: its Missouri converter is not modelled.
All seven links lie within one interconnection.

`OGF_planned_dclines.csv` has the columns of Breakthrough Energy's `dcline.csv` plus the end
coordinates, so the two tables concatenate. `build_hifld_grid` appends it to BE's DC links and puts
each end of a planned link on the nearest bus of its own county and interconnection, so that a
county-resolution model connects the link in the county where it ends (the converter station is
often not on the existing grid: SunZia East lies 29 km from the nearest bus, which is in the
neighbouring county). If the county has no bus, the end goes on the nearest bus of the
interconnection within 75 km, as BE's links do. Links get the cost of `update_transmission_costs`
(HVDC overhead line plus a converter pair).

## Into the HIFLD network

With `model_topology.planned_transmission.enable`, `build_hifld_grid` appends the planned AC lines to
the HIFLD records before the endpoints are clustered, so they get exactly the HIFLD treatment:

- **Sites.** An end within 0.2 km of an HIFLD endpoint shares its site; any other end becomes a site of
  its own (a new bus). A site keeps the position of its HIFLD endpoints, so a planned line that joins
  it leaves the HIFLD lines there unchanged. An end that lies within 0.2 km of two HIFLD sites joins
  them into one, as an HIFLD endpoint would; in the October 2026 build this happens once (Osprey -
  Kathleen, R-0369), and a 0.26 km HIFLD line between the two sites becomes a self-loop. An end that
  taps an HIFLD line mid-span becomes a new bus rather than splitting that line. Ends are not snapped further: at county resolution only the county
  an end falls in matters, because `simpl: county` joins every bus of a county.
- **Self-loops.** A line whose two ends land on one site is dropped.
- **Borders and seams.** Lines with an end outside the United States are dropped, and lines whose ends
  lie in different interconnections are cut, as for HIFLD. The log names the planned records each step
  removes. In the October 2026 build no planned line is a self-loop or leaves the country, and one
  crosses the seam: Ready Wyoming (R-0388, 230 kV, 398 km of route), which is cut. The ERCOT 765 kV
  lines at Martin Lake stay in Texas.
- **Fragments.** A grid fragment not connected to the main network of its interconnection is kept if
  it holds a planned line (a planned line need not touch the main grid at the substation level), and
  dropped otherwise, as without planned transmission. The county clustering joins the kept fragments
  to their counties;
  `cluster_network` logs the AC islands of each interconnection after clustering and warns if there
  is more than one. Only `simpl: county` runs are meant for this.
- **Electrical parameters.** As for HIFLD lines: per-km r, x, b and the per-circuit rating of the
  voltage class (median of Breakthrough Energy's lines; 69/138/230/345/500/765 kV classes with 61, 188,
  542, 1,198, 2,571 and 4,121 MVA). OGF ratings and circuit counts are not used for AC lines. A site
  with several voltage classes gets transformers between them.

`branch.csv` and `dcline.csv` carry a `planned` flag (1 for the `2030` tier). `build_base_network`
writes it as `Line.s_nom_planned` and `Link.p_nom_planned` (MW), which the clustering sums. They mark
the capacity added for 2030 and are not used in the optimisation.

Result of the October 2026 build (usa, `simpl: county`, `clusters: all`):

- All 62 planned AC lines enter the network except Ready Wyoming (R-0388, 230 kV), which crosses the
  interconnection seam and is cut. Three fragments with 6 planned lines (167 km) are kept. The base
  network has 52 `2030` lines with 61,398 MW and 63 new buses; the HIFLD lines keep their ratings and
  impedances.
- After clustering there are 3,072 county buses, and each interconnection is one AC island (Eastern
  2,472, Western 396, Texas 204 buses).
- 35 county-to-county lines carry planned (`2030`) capacity, 44,195 MW in all, 2.3 % of the MW-km of
  the clustered lines. The other 17,203 MW lie within a county and vanish in the clustering, like
  every intra-county line.
- A county bus sits at the mean position of its buses, so new buses move 38 county buses, by up to
  22 km in counties with few buses (Jim Hogg County, TX, has two). The MW-km of the existing lines
  changes by less than 0.01 %.
- Six of the seven HVDC links remain: SunZia (3,000 MW, existing), TransWest Express DC (3,000 MW,
  `2030`), and Cascade, Grain Belt Express, SOO Green and Power the South Bay at 0 MW. Power Santa
  Clara Valley has both ends in Santa Clara County and vanishes.

## Transmission expansion

- **2030 is not optimised.** The `ll` wildcard starts after 2030 (default `{2040: v1.07}`). An investment
  period before the first `ll` entry builds no new lines, so 2030 (and 2035 in a three-period run)
  runs on the grid of 2030: HIFLD, plus the `existing` and `2030` tiers. Candidate HVDC links stay at
  zero there.
- **The `ll` reference is the grid of 2030.** The factor applies to the MW-km (or cost) of all lines and
  links in the network, the `2030` tier included and the zero-capacity candidates contributing
  nothing.
- **After 2030** lines and links expand freely under the `ll` limit, including the candidate HVDC links,
  without an upper bound of their own.
- **Grid-enhancing technologies are not frozen in 2030.** Reconductoring, dynamic line ratings and
  SSSCs keep their own switches (`lines.reconductoring`, `lines.dlr`, `lines.sssc`). Their lead times
  are short and they need no new right-of-way: DLR about 3 months on average
  ([WRI](https://www.wri.org/insights/advanced-transmission-technologies-us-power-grid)), permanent
  SSSC installations 12-18 months ([Smart Wires](https://www.smartwires.com/smartvalve/)), and
  reconductoring with advanced conductors 18-36 months
  ([EESI](https://www.eesi.org/articles/view/reconductoring-the-path-of-least-resistance-to-fixing-the-u.s-energy-grid)),
  against 10-15 years for a new line. Reconductoring uprates do not count against the `ll` limits.

## Configuration and files

```yaml
model_topology:
  transmission_network: hifld
  planned_transmission:
    enable: true            # default
    ac_lines: repo_data/OurGridFuture_PlannedTransmissionProjects_Oct2026/OGF_planned_ac_lines.csv
    dc_lines: repo_data/OurGridFuture_PlannedTransmissionProjects_Oct2026/OGF_planned_dclines.csv
scenario:
  ll: [{2040: v1.07}]       # start after 2030
```

The two tables are produced by hand, not by a workflow rule, so that they can be inspected and edited:

```bash
python workflow/scripts/prepare_ogf_planned_transmission.py \
    workflow/repo_data/OurGridFuture_PlannedTransmissionProjects_Oct2026
```

`OGF_planned_ac_lines.csv` has the columns of `build_hifld_grid.reduce_lines` (`id` from 900,000,000,
`kv`, `dc`, `lon1`, `lat1`, `lon2`, `lat2`, `route_km`) plus `planned`, `tier`, the OGF record
(`record_id`, `branch`, `project`, `segment`, `est_year`, `status`) and `processing`.
`OGF_planned_dclines.csv` has the columns of BE's `dcline.csv` plus `from_lat`, `from_lon`, `to_lat`,
`to_lon`, `planned`, `tier`, `project_capacity_mw` and the OGF record. The selection rules, exclusion
lists and HVDC ratings are constants at the top of the script.

Enabling planned transmission changes the base network, and with it the line and bus ids. The per-line
rating tables (`slr_{year}.csv`, `dlr_{year}.csv`) and anything else keyed by base line or bus must
match the network they are used with.

## Limitations

- AC lines are rated by voltage class; the OGF capacity and double circuits are ignored, as for HIFLD.
- Three planned lines run between the same two substations as an existing HIFLD line and are kept as
  additional circuits, each a second circuit next to an existing one: Cannon Branch - Winters Branch
  (R-0072, new circuit on existing right-of-way); Jackson Road - Cedar Grove (R-0220), a new
  underground 230 kV cable beside the existing circuit
  ([PSE&G](https://reliability.pseg.com/totowa/)); and Coopers Mills - Maine Yankee (R-0135), a new
  345 kV line in the corridor of the existing one, part of the AC upgrades of the New England Clean
  Energy Connect. OGF still lists R-0135 as under construction for 2025, though NECEC was energized in
  January 2026 ([Avangrid](https://www.avangrid.com/w/avangrid-s-new-england-clean-energy-connect-project-is-complete-and-energized)),
  so it falls in the `2030` tier rather than `existing`; the line is in the 2030 grid either way.
- Projects still in permitting are not candidates for AC expansion; after 2030 AC expansion is limited
  to corridors that exist in the clustered network.
- Candidate HVDC links have no upper bound and are priced as generic HVDC, not at the project's cost.
- Grain Belt Express is modelled without its Missouri converter.
- Statuses and years are those of October 2026; some lag behind the projects.
- Upgrades, rebuilds and reconductoring projects of the database are not represented.
- The Alma - Blair route kept (Northern option) has not been checked against the approved route.
