(release-notes)=
# Release Notes

## Unreleased

- **`statistics.csv` and `statistics_dissaggregated.csv` take each period's own capacities.**
  Optimal Capacity, Capacity Factor, Curtailment and Capital Expenditure of generators and
  storage used the last period's `p_nom_opt` in every period, and Curtailment counted assets
  not yet built or already retired (in the disaggregated table it was blank for generators).
  They now read `<attr>_<period>_opt` and the active assets, as lines and links did.
  `bar_regional_capacity.csv` and the capacity-additions figures take the same capacities.

- **`statistics_dissaggregated.csv` charges reconductoring at its own cost.** The correction
  of the line capex was skipped in this table, which charged the uprate as new build; it
  now sums to the line capex of `statistics.csv`.

- **Line capex in the statistics tables is weighted consistently.** PyPSA multiplies capex
  by the objective weight of the investment period, but the reconductoring and DLR
  correction was added as an annual cost. It now has the same weight, which lowers the line
  capex of `statistics.csv`. `transmission_investment.csv` and `system_costs.csv` are
  unaffected.

- **`scenario_comparison.py` discounts the total system costs once.** The "Total System
  Costs" bar multiplied capex and opex by the objective weight of the investment period,
  which PyPSA already applies since 1.2.0. The bar is the discounted total over all
  periods and is labelled so; the axis said "Annualized". The percentage chart is relative
  to the reference scenario; it divided by each scenario's own cost.

- **Capacity figures and maps under myopic foresight.** "Existing" in the capacity-additions
  figures is the capacity before the solve; it read `p_nom_max`, which each horizon lowers
  to what it keeps of a plant. The optimal and new capacity maps take the generator, storage
  and link capacity of each period instead of the last one's.

- **`transmission_investment.csv` counts an HVDC corridor once.** "HVDC new build [MW]"
  summed its `_fwd` and `_rev` links, twice the physical build. The capex row is unchanged.

- **`solving: options: noisy_costs` defaults to `false`.** The noise (~1e-2 $/MWh on
  marginal costs) is below what a barrier solve without crossover resolves, so it does not
  break ties between equivalent solutions.

- **`solver_options: gurobi-default` keeps `ScaleFlag: 1`.** Geometric scaling
  (`ScaleFlag: 2`) took 31-43 % more barrier work per solve on the myopic 3072-county
  quick test (2030 and 2040, with the line iterations).

- **The final solve of the line iteration drops barrier round-off from fixed
  capacities** (`solving: options: capacity_tolerance`, 1e-3 MW): lines and HVDC links
  less than that above their minimum are fixed at it, and smaller uprates are zero,
  instead of putting right-hand sides down to ~1e-7 MW into the model.

- **Existing wind, solar and hydro plants are no longer frozen by a ramp limit of 0.**
  WECC ADS reports no ramp rate for them, which arrived as 0, and PyPSA read it as
  "output may not change": existing solar produced nothing and existing wind and hydro
  ran flat within each day. Ramp limits of 0 now mean no limit, and limits that the
  dispatch bounds already imply (at least `max(p_max_pu) - min(p_min_pu, 0)` per
  snapshot) are dropped for non-committable generators and links, so they add no rows.

- **RPS and CES constraints count energy**: generation and demand are weighted by
  `snapshot_weightings.generators`, so representative periods and segments count with the
  hours they stand for, not as equal snapshots.

- **Ramp limits are rescaled to the snapshot length for every generator**, not only with
  unit commitment: they are given per hour, and PyPSA applies them per snapshot.

- **Storage enters the ERM with its discharge capacity and stored energy**: the shadow
  storage (`ShadowStorage-*`, `n.erm_storage_groups`) is gone. Each storage unit in an ERM
  region gets a credit `ERMStorage-p` per snapshot, at most `p_max_pu * p_nom` and at most
  `efficiency_dispatch * soc / elapsed_hours`, with the state of charge of its actual
  operation at the start of the snapshot (`elapsed_hours` = `snapshot_weightings.stores`).
  Charging no longer counts against the margin.

- **Representative periods follow the regional weather** (`clustering: temporal:
  representative_periods: region`, `nerc_reg` by default). The typical periods are
  clustered and chosen on the wind CF, solar CF and demand of every region of the bus
  attribute, not only on the national series, which could pick days with the national
  average but the wrong regional pattern (on the 3072-county test, onshore wind about
  twice its annual CF in SERC/PJM and half in ERCOT/WECC). `null` keeps the national
  series. The extreme periods still come from the national series.

- **`electricity: retirement_carriers`** lets the existing plants of conventional
  carriers without new builds (default `oil`, `biomass`) retire as `retirement` sets, like
  those of the extendable thermal carriers: under `economic` they pay their fixed O&M and
  may retire early. Oil has no ATB fixed O&M and takes the OCGT value.

- **Reconductoring and DLR investment** (`lines: reconductoring`, `lines: dlr`; needs
  pypsa-bill and the HIFLD line ratings). The new rule `build_line_upgrades` groups the
  base lines of each model line by voltage class. Per class and period the optimisation
  chooses the share reconductored and the shares with DLR, on original and on
  reconductored conductors; it also chooses DLR on new-build capacity. Reconductoring
  adds capacity without changing the impedance, at `cost_ratio` times the cost of
  building each base line new, and does not count against `lv`/`lc`. New build changes
  the impedance as parallel circuits of the 500 kV line type (with `voltage_factor`: the
  line's highest class). `lines: piecewise_expansion_costs` is removed. `lines:
  dynamic_line_rating` is removed: lines run at the static ratings, and `lines: dlr:
  enable` switches DLR investment on top of them. The impedance and cost of new build at
  its new-build voltage apply with both switches off as well, so that they change the
  upgrades only; with DLR off the dynamic ratings are not read.

- **System cost table** (`statistics/system_costs.csv` of `export_statistics`): costs per
  investment period, cost type (`investment` of what the optimisation built, at annualized
  capex plus fixed O&M; `fixed O&M existing` of the plants split off as `existing`;
  `variable` dispatch costs), sector and technology, with transmission split into AC new
  build, reconductoring, DLR, SSSC and HVDC. Computed from the solved network rather than
  PyPSA's statistics, each row gives the annual cost, its undiscounted total over the
  period and its discounted value with the objective's period weighting
  (`social_discount_rate`, discounted to the first period); the `in_objective` rows sum to
  the objective of a perfect-foresight solve. Under myopic foresight the generators and
  storage of each horizon are kept in `p_nom_<period>_opt` / `e_nom_<period>_opt`.

- **Myopic foresight keeps the transmission built in earlier horizons**: SSSCs keep their
  capacity (they restarted from zero), AC/DC transmission links stay extendable from what
  was built instead of freezing after the first horizon, and a later horizon cannot turn
  new circuits already built into reconductoring. Each horizon's reconductoring, DLR and
  SSSCs are written to the `<attr>_<period>_opt` line columns the summary reads, the
  `s_nom_min`/`p_nom_min`/`sssc_nom_min` the loop raises are restored after the last
  horizon (the summary reported no AC or HVDC expansion), and the objective of a later
  horizon no longer credits the reconductoring built before.

- **Temperature-dependent thermal derate replaces the EIA-860 seasonal derate**
  ([#850](https://github.com/PyPSA/pypsa-usa/issues/850)). Thermal units get
  `p_max_pu(t) = 1 - FOR(T_bus(t))`, with forced outage rate vs. temperature per prime
  mover from Murphy et al. (2019), as in ReEDS, and `T_bus` the area-weighted mean air
  temperature of the bus region. The new rule `build_ambient_temperature` reads it from the
  ERA5 cutout of `renewable_weather_years[0]`, so **every run now needs that cutout**
  (`retrieve_cutout` downloads it from Zenodo, also under `renewable.dataset: reeds` and
  `godeeep`). The summer/winter month switch and the `conventional: ambient_derate:
  enable` / `replaces_seasonal_derate` / `source` keys are gone; a config that still sets
  them fails schema validation. Carriers without a curve (geothermal) are no longer derated.
- **New builds take the cost table of their investment period, never the existing fleet.**
  `add_extra_components` adds one candidate per bus, carrier and period for every
  extendable thermal carrier (`"<bus> <carrier>_<year>"`), at every bus whether or not the
  carrier has plants there. Efficiency, VOM, marginal cost, capital cost and lifetime come
  from `costs_{year}.csv`, the regional multiplier from the county of the bus, and the
  ambient derate from the temperature of the bus. Ramp limits, minimum stable level and unit
  commitment keep the PyPSA defaults. Wind and solar vintages (`"<site> <year>"`) keep
  only the resource of their site (profile, potential, land region, ReEDS multiplier and
  interconnection cost). This removes the duplicate nuclear candidate at buses with existing
  nuclear, and the single-period runs now name their renewable new builds with the year too.
  Every new build and battery uses the physical `lifetime`, not the cost recovery period.
  An extendable renewable carrier with no resource site is no longer added at every bus
  with `p_max_pu = 1`.

## v1.0.0 (2026-10-05)

v1.0.0 restructures the workflow around **early spatial
aggregation** ("simplify-early") and modernizes the repository layout. If you are
migrating a workflow or custom configuration from v0.9.0 or an earlier checkout, these
are the changes you will notice:

### Workflow restructuring

- **`simplify_network` was split and the DAG reordered.** The old single rule became
  `aggregate_to_substations` (topology-only reduction to substations) followed by
  `cluster_resources` (kmeans/modularity clustering to `{simpl}` zones). Renewable
  profiles, demand construction, and `add_electricity` now run *after* clustering, at
  `{simpl}` resolution instead of nodal resolution. This cuts peak memory of the
  heavy rules several-fold and speeds up the data pipeline substantially. See
  {doc}`model-workflow`.
- **HAC clustering was removed.** Supported clustering algorithms are `kmeans` and
  `modularity`. The config section `clustering: simplify_network:` keeps its
  historical name but feeds the `cluster_resources` rule.
- **EGS supply curves are remapped through the cluster busmap.** A new
  `aggregate_egs` rule converts substation-keyed NREL EGS supply curves to cluster
  buses (capacity-weighted means for intensive quantities, sums for extensive ones).

### Repository layout

- **`resources/` is organized category-first**: `networks/`, `busmaps/`, `profiles/`,
  `geospatial/`, `costs/`, `prices/`, `demand/`, `powerplants/`, ... — instead of
  per-interconnect flat folders. File names are unchanged.
- Unused config keys and never-read rule parameters were removed. The canonical config
  templates live in `workflow/repo_data/config/` and the workflow loads its whole layered
  base from there; `workflow/config/` is untracked and holds only the per-user files
  (`config.api.yaml`, `config.slurm.yaml`, your own scenario configs) seeded by
  `init_pypsa_usa.sh`.
- **`config.cluster.yaml` was renamed `config.slurm.yaml`.** The old name collided with the
  `{clusters}` wildcard and the `clustering:` section while only ever describing the job
  scheduler. Its dead per-rule `{rule}: {walltime: ...}` blocks are gone; the single
  top-level `walltime:` block is the one the rules actually read. Rename your copy under
  `workflow/config/` to keep your account and partition settings.
- **Scenario configs are overlays, not forks.** `config.default.yaml` is itself a loaded
  layer, so a `--configfile` only needs the keys it changes, and every top-level key is now
  owned by exactly one layered file. A full copy still works — it simply overrides every key
  it repeats. See {doc}`config-configuration`.
- **The merged configuration is validated** against `workflow/schemas/config.schema.yaml` at
  parse time. A misspelled key inside a closed section (`electricity:`, `model_topology:`,
  `clustering:`, `solving:`, ...) now fails immediately instead of silently falling back to a
  default several rules later.
- **The EIA API key can be supplied as `$EIA_API_KEY`**, which takes precedence over
  `config/config.api.yaml` and keeps the key out of your files entirely.
- **`renewable_land_access` now defaults to `reference`.** The shipped templates previously
  paired `renewable.dataset: godeeep` with a null land-access setting, a combination
  `build_renewable_profiles` rejects — no shipped config could build renewable profiles from a
  clean checkout. The default is NREL's central land-access assumption; expect
  `retrieve_nrel_exclusion_artifact` jobs in every godeeep DAG. Null remains valid only with
  `dataset: atlite`.

### Correctness fixes validated by an equivalence harness

The refactor was validated by a pipeline-equivalence harness comparing the
restructured DAG against the pre-refactor baseline on a California test system. The
harness caught and the line fixes four real bugs, all of which also affected the old
pipeline or would have silently shifted results:

- Demand disaggregation conservation error (state totals now conserved exactly).
- Hydro plants dropped during attachment under some clusterings.
- Transmission `length_factor` applied twice in capital costs.
- Empty renewable profiles attached as zero-output generators.

The full engineering change-log, including per-change expected effects on model
results, is maintained in the repository at
[`docs/CHANGELOG-v1-epic.md`](https://github.com/PyPSA/pypsa-usa/blob/develop/docs/CHANGELOG-v1-epic.md).

### California / CPUC SERVM

- **New demand source `electricity: demand: profile: servm`** — CPUC SERVM 2026 IRP hourly
  load for the six California load regions (PGE, SCE, SDGE, IID, LADWP, NCNC), retrieved
  per forecast year from files.cpuc.ca.gov. Nine forecast years are published (2026, 2028,
  2030, 2032, 2035, 2037, 2040, 2042, 2045) and `planning_horizons` is restricted to them.
  `electricity: demand: scenario: servm_weather_years` picks one weather year out of the
  stacked 2000-2024 record. Only `Net Load` is dispatched; the full component split is
  written to a new component-resolved zonal artifact
  (`power_zonal_components_s{simpl}.parquet`), which is now produced for every demand
  profile. See {ref}`servm-demand`.
- **SERVM load-allocation weights** — a new `build_servm_load_weights` rule composes the
  base→substation→cluster busmaps into a fractional `(SERVM region, bus)` table, so a cluster
  that straddles two regions (Los Angeles County holds both LDWP and CISO-SCE buses) receives
  the sum of its share of each.
- **Interface transmission limits are live.** `model_topology: interface_transmission_limits`
  and `electricity: transmission_interface_limits` were previously dead keys. They now apply
  the RESOLVE interface table as a per-snapshot cap on the *aggregate* flow across each
  interface. The constraint scopes to the import/export links, so it is inert when trade is
  disabled; the resulting understatement for `region_2` entries inside the footprint (notably
  `p8` in California-only runs) is documented in {doc}`data-transmission`.
- **New maintained config `config.california.yaml`** — a runnable California-only model on
  SERVM demand with the CAISO interface caps and imports/exports enabled, at REeDS-zone
  resolution (`clusters: 4`) with a commented county-resolution alternative
  (`clusters: 58`, `simpl: county`).
- **Phase-2 hook `conventional: ambient_derate`** — reserved for CPUC SERVM unit-specific
  ambient-temperature derates. It is not implemented; enabling it raises `NotImplementedError`
  in `add_electricity`. When it lands it replaces the EIA-860 seasonal derate rather than
  stacking on it.

### Documentation

- New Model Description section ({doc}`model-workflow`, {doc}`model-components`,
  {doc}`model-constraints`, {doc}`model-network-schema`).
- Configuration-reference pages are regenerated from the live config templates and
  guarded by tests; both workflow DAG diagrams were regenerated from the current
  rule graph.

### Breaking changes since 2026-08-31

- **The GenX-style operational reserve constraint was removed** (`6eacc8cc`).
  `add_operational_reserve_margin` and its `Generator-p` reserve bound are gone from
  `opts/reserves.py`, along with the call in `solve_network`, the
  `electricity: operational_reserve` block in `config.default.yaml`, its schema entry and
  its config-table rows. The formulation was never verified against its implementation. No
  `{opts}` token was involved — it was triggered by
  `electricity: operational_reserve: activate: true` — so **a config that still carries an
  `electricity: operational_reserve:` block now fails schema validation at parse time**
  (`electricity:` is a closed section); delete the block. The energy reserve margin
  (`ERM` token, `add_ERM_constraints`) is unchanged and is the active resource-adequacy
  mechanism.

### Correctness fixes since 2026-08-31

- **Portfolio standards (`RPS`) worked at all only in the unit tests** (`7da43cb1`).
  `add_RPS_constraints` read `snakemake.params.planning_horizons`, which `rule
  solve_network` never declared, so the `RPS` token raised `AttributeError` in the
  workflow; the horizons now come from `n.investment_periods`, which is also correct under
  `foresight: myopic`.
- **ReEDS CES trajectories were silently dropped** (`bc2131d4`). `ces_fraction.csv` is
  wide (`st, 2010, ..., 2050`); after melting, its `planning_horizon` values were strings
  and were filtered out against integer horizons, so 0 of 359 CES rows survived and no
  ReEDS CES target was ever enforced. RPS rows, already long with integer years, were
  unaffected. Expect CES targets to start binding.
- **One empty RPS zone no longer cancels the remaining RPS constraints** (`6b1732ee`). A
  zone with no eligible generators returned from the whole function, dropping every
  remaining (zone, horizon, carrier) constraint; it now logs a warning and continues.
- **Land-use limits subtract existing and frozen capacity from the potential**
  (`46be26d7`, `43096a8a`). `p_nom_max` from `build_renewable_profiles` is a *gross*
  land potential, and nothing was subtracted from it. Under `foresight: myopic`,
  `freeze_prior_periods` makes each horizon's builds non-extendable, so those MW left the
  constraint's left-hand side while the right-hand side kept the full potential and the
  same land could be built on again every horizon. The right-hand side is now the group
  potential net of the non-extendable capacity of the same carrier and land region that is
  active in the period (peak across the modelled periods), clipped at zero, and exhausted
  groups are named in a warning. **This changes results for myopic multi-horizon runs**
  (less renewable headroom in later horizons); perfect-foresight runs whose
  `land_region` generators are all extendable are unchanged. See
  [Land-use limits](model-constraints.md#land-use-limits).
- **Vintaged bidirectional links are now coupled** (`e4305b15`). `add_itls` names
  future-horizon interface links `<interface>_fwd_<year>` / `<interface>_rev_<year>`, but
  the pairing regex was anchored on `_fwd`/`_rev` at the end of the name, so those links
  were made extendable without the equal-expansion constraint and a multi-horizon solve
  could build one direction only, at half the capital cost of a line. Pairing now happens
  within a vintage.
- **Heat-pump cooling links are back in the dispatch constraint** (`b6607b0d`,
  sector studies only). The selection looked for a `-cooling` suffix while
  `build_heat` names the links `<heating link>-cool`, so it matched nothing and the
  dispatch constraint collapsed into PyPSA's own capacity bound — heating and cooling could
  each run at full capacity in the same snapshot although they are one physical unit.
- **`electricity: transmission_interface_limits` is now actually read** (`4754bc5b`).
  `solve_network` and `solve_network_validation` hard-coded the interface-limits CSV path,
  so pointing the key at another file had no effect. The shipped default path is unchanged,
  so existing configs resolve the same file and results are unaffected.

### Trade with external regions

- **Generator-based imports and boundary-metered CPUC contracted resources**
  ([#810](https://github.com/PyPSA/pypsa-usa/pull/810)). A new
  `electricity: imports: representation` key selects how the world outside the footprint is
  represented. `store` (the default) is the previous behaviour: a bottomless `Store` on each
  external bus feeding priced links into the footprint. `generator` instead puts a priced
  import generator (carrier `unspecified_imports`, rated at the zone's inbound interface
  capacity) on the external bus and leaves the links into the footprint unpriced, and it
  attaches California's CPUC-contracted out-of-state units at that external bus — *behind*
  the model boundary — so their deliveries are metered against the import volume and
  interface caps instead of looking like in-state generation. Import CO2 moves onto the
  `unspecified_imports` carrier. The external-region code moved out of
  `add_extra_components.py` into a new `workflow/scripts/external_regions.py`.
  `config.california.yaml` ships `representation: generator` and prices imports at a flat
  `costs: 60` \$/MWh, because the EIA `wholesale` series is retail-priced
  ([#807](https://github.com/PyPSA/pypsa-usa/issues/807)). See {doc}`california-model`.

### Performance, environment and tooling

- **EIA API responses are cached on disk** (`8443b1be`). `DataExtractor._request_eia_data`
  memoises every response under `$EIA_CACHE_DIR` (default `data/eia/cache`, relative to
  `workflow/`, already gitignored), keyed on the API-key-stripped, parameter-sorted URL, so
  the key never lands in a cache file and the directory is shareable. Every EIA consumer
  (fuel costs, demand, trade, emissions, ...) benefits; cache failures are logged and never
  fatal, and non-200 responses are not cached.
- **`build_fuel_prices` only calls the EIA API when dynamic fuel pricing is on**
  (`b8eca6d3`). A default power-only run has
  `conventional: dynamic_fuel_price: enable: false` and never reads the state gas/coal price
  tables, but the script fetched them anyway whenever a key was present. The EIA key is
  therefore no longer needed for a default run; {doc}`about-install` lists the features that
  do need it.
- **The unused `AC_exp` carrier was dropped** (`b68d2502`) along with `add_itls`' ignored
  `expansion` argument and the carrier's colour entries in two validation maps. No link,
  constraint or figure changes.
- **Benchmark directives on every rule, plus Slurm resource tooling**
  ([#809](https://github.com/PyPSA/pypsa-usa/pull/809)). Eleven rules — including
  `cluster_resources` and `add_extra_components` — had no `benchmark:` directive, so
  snakemake recorded no wall time or peak RSS for them. Benchmark paths mirror each rule's
  log path and carry every wildcard. `run_slurm.sh` now takes a list of overlay configs and
  runs each as its own `snakemake --cluster` invocation; `slurm_submit.sh` wraps `sbatch`
  because several rules compute a float `mem_mb`, which `sbatch --mem` rejects;
  `collect_benchmarks.sh` and `report_benchmarks.py` turn the results into per-rule memory
  and walltime recommendations.
- **The conda environment was re-pinned so it solves again**
  ([#802](https://github.com/PyPSA/pypsa-usa/pull/802)). After the PyPSA v1 migration
  bumped pandas to 3.0.5 and geopandas to 1.1.4, `workflow/envs/environment.yaml` no longer
  solved on conda-forge and micromamba died at environment-creation time. pytables, lxml,
  python, rasterio, dask, tsam and others are re-pinned against pyproject; `numpy` stays at
  1.26.0. The uv/`pyproject.toml` path was never affected.

### Documentation since 2026-08-31

- Every custom constraint in {doc}`model-constraints` was rewritten in a uniform
  *let / s.t.* form and corrected against the implementation; the Operational reserves
  section was removed with the constraint. The default technology-capacity targets and the
  REC trading zones are now mapped, and the `{simpl}`/`{clusters}` figures were regenerated.

## Earlier releases

For changes prior to the v1 line, see the
[GitHub releases page](https://github.com/PyPSA/pypsa-usa/releases).
