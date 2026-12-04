"""
Solve identical fixed assets of one bus as one asset in a myopic horizon (``solving.options.merge_fixed_assets``).

Under myopic foresight every asset built in an earlier horizon is fixed in the next ones
(``solve_network.freeze_prior_periods``), so a horizon holds one fixed generator or storage unit
per earlier vintage at each site, next to the fixed plants of the existing fleet. In the LP of
the horizon the dispatch constraints of a fixed asset are linear and homogeneous in its
capacity, and its costs are linear in its dispatch. Two fixed assets of one bus whose dispatch
parameters are all equal are then one asset of their summed capacity: split in proportion to
capacity, a dispatch of the merged asset is a dispatch of the members at the same cost, and the
sum of the members' dispatches is a dispatch of the merged asset. The horizon's optimum is the
same with fewer columns and rows.

:func:`merge_fixed_assets` replaces each group of such assets by one asset before the horizon is
solved; :func:`split_merged_assets` puts the members back afterwards, each with its share of the
merged dispatch (``p``, ``p_dispatch``, ``state_of_charge``, ...) and the duals of the merged
asset (``mu_*``), which are those of every member. The members keep everything else as it was.

Assets of a group are equal in every static column but those this module sums or that no
constraint of the solve reads (:data:`IGNORED`), and in every time-varying input over the
horizon's snapshots. Excluded are assets whose constraints are not homogeneous in capacity:
committable or maintainable generators, piecewise costs, quadratic costs, fixed dispatch
(``p_set`` and the like), energy sums, an initial dispatch (``p_init``), storage with inflow or
with a non-zero initial state of charge that does not cycle.

Two constraints also read when an asset was built, so the merge keeps that apart where they
are configured:

- ``costs: max_growth`` counts a fixed vintage of an earlier period (no ``existing`` in its
  name, ``build_year`` an investment period) in C(p-1) whatever its year, but a fleet unit by
  its ``build_year``: in the growth groups vintages merge with vintages only and fleet units
  with fleet units of the same ``build_year``.
- a technology capacity target (``TCT``) of a period before the horizon counts the assets
  active in that period: their carriers merge only with equal ``build_year`` and ``lifetime``.

Elsewhere a group's ``build_year`` is the latest of its members' and its lifetime ends with the
first of theirs, so that it is active in the horizon like all of them.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pypsa
from constants import GENERATOR_CAPEX_STRATEGIES
from opts.growth import group_carriers, read_growth_limits

logger = logging.getLogger(__name__)

COMPONENTS = ("Generator", "StorageUnit")

# static columns that the merge sums or sets, or that no constraint of the solve reads (checked
# against solve_network.py and opts/); every other column must be equal within a group
IGNORED = {
    "p_nom",
    "p_nom_min",
    "p_nom_max",
    "p_nom_set",
    "p_nom_mod",
    "p_nom_extendable",
    "capital_cost",
    "overnight_cost",
    "discount_rate",
    "fom_cost",
    "build_year",
    "lifetime",
    "state_of_charge_initial",
    # the power flow's bus control and the clustering weight: not read by the optimisation
    "control",
    "weight",
    "vom_cost",
    "fuel_cost",
    "heat_rate",
    "ba_eia",
    *GENERATOR_CAPEX_STRATEGIES,
}
# results of earlier solves (p_nom_2030_opt, duals) and the pre-solve baseline (p_nom_initial)
IGNORED_PATTERN = re.compile(r"^p_nom(_\d{4})?_opt|^mu_|_initial$")

# attributes an asset of a group must hold at their default: summed over the members they
# would not give the members' constraints (or, for the flags, the constraints are not
# homogeneous in capacity)
REQUIRED_DEFAULTS = {
    "Generator": {
        "committable": False,
        "maintainable": False,
        "p_init": np.nan,
        "e_sum_min": -np.inf,
        "e_sum_max": np.inf,
        "p_set": np.nan,
        "marginal_cost_quadratic": 0.0,
    },
    "StorageUnit": {
        "p_set": np.nan,
        "p_dispatch_set": np.nan,
        "p_store_set": np.nan,
        "state_of_charge_set": np.nan,
        "inflow": 0.0,
        "marginal_cost_quadratic": 0.0,
    },
}

# outputs that are not extensive: copied to every member instead of split by capacity
INTENSIVE_OUTPUTS = {"status", "start_up", "shut_down", "maintenance", "maintenance_start"}

# columns of a time series read at once to compute signatures
CHUNK = 500


@dataclass
class MergedGroups:
    """The merged assets of one component and what is needed to put their members back."""

    component: str
    names: pd.Index  # the merged assets
    members: pd.Index  # the assets they replace
    group: np.ndarray  # position in ``names`` of each member's merged asset
    share: np.ndarray  # each member's share of its merged asset's capacity
    static: pd.DataFrame  # the members' rows
    dynamic: dict[str, pd.DataFrame]  # the members' columns of each time series
    order: pd.Index  # the component's index before the merge


@dataclass
class MergeState:
    """What :func:`merge_fixed_assets` replaced in one horizon."""

    period: int
    snapshots: pd.Index
    merged: list[MergedGroups] = field(default_factory=list)

    def summary(self) -> dict:
        """Merged assets and the assets they replace, per component (JSON-serialisable)."""
        return {m.component: {"assets": len(m.members), "merged_into": len(m.names)} for m in self.merged}


def _value_signature(value) -> str:
    """A static value as a string that equals the one of an equal value (NaN included)."""
    if isinstance(value, (bool, np.bool_)):
        return f"c:{bool(value)}"
    try:
        return f"c:{float(value) + 0.0!r}"
    except (TypeError, ValueError):
        return f"c:{value!r}"


def _rows(df: pd.DataFrame, snapshots: pd.Index) -> np.ndarray:
    """Positions of ``snapshots`` in the index of ``df``."""
    rows = df.index.get_indexer(snapshots)
    if (rows < 0).any():
        raise ValueError("A time series does not cover the snapshots of the horizon.")
    return rows


def _series_signatures(dynamic: pd.DataFrame, names: pd.Index, snapshots: pd.Index) -> pd.Series:
    """The values of ``names``' columns over ``snapshots``: a constant as its value, else a hash."""
    rows = _rows(dynamic, snapshots)
    signatures = []
    for start in range(0, len(names), CHUNK):
        chunk = names[start : start + CHUNK]
        block = dynamic.iloc[rows, dynamic.columns.get_indexer(chunk)].to_numpy(dtype=float) + 0.0
        first = block[0]
        constant = ((block == first) | (np.isnan(block) & np.isnan(first))).all(axis=0)
        for j in range(block.shape[1]):
            if constant[j]:
                signatures.append(_value_signature(first[j]))
            else:
                digest = hashlib.blake2b(np.ascontiguousarray(block[:, j]).tobytes(), digest_size=16)
                signatures.append("h:" + digest.hexdigest())
    return pd.Series(signatures, index=names, dtype=object)


def _signatures(c, names: pd.Index, attrs: pd.Index, snapshots: pd.Index) -> pd.DataFrame:
    """Signature of each time-varying input in ``attrs`` of ``names`` over ``snapshots``."""
    out = {}
    for attr in attrs:
        if attr in c.static:
            signature = c.static.loc[names, attr].map(_value_signature).astype(object)
        else:
            signature = pd.Series(_value_signature(c.defaults.at[attr, "default"]), index=names, dtype=object)
        dynamic = c.dynamic.get(attr)
        if dynamic is not None and not dynamic.empty:
            with_series = names.intersection(dynamic.columns)
            if not with_series.empty:
                signature.loc[with_series] = _series_signatures(dynamic, with_series, snapshots)
        out[attr] = signature
    return pd.DataFrame(out, index=names)


def _varying_inputs(c) -> pd.Index:
    defaults = c.defaults
    return defaults.index[defaults.varying.astype(bool) & defaults.status.str.startswith("Input")]


def _candidates(c, period: int, snapshots: pd.Index) -> pd.Index:
    """Fixed assets active in ``period`` whose constraints are homogeneous in their capacity."""
    static = c.static
    active = c.get_active_assets(investment_period=period).reindex(static.index, fill_value=False).astype(bool)
    ok = active & static.active.astype(bool) & ~static.p_nom_extendable.astype(bool)

    piecewise = set()
    for df in c.piecewise.values():
        if not df.empty and "name" in df.columns.names:
            piecewise |= set(df.columns.get_level_values("name"))
    ok &= ~static.index.isin(piecewise)

    varying = set(_varying_inputs(c))
    required = {attr: default for attr, default in REQUIRED_DEFAULTS[c.name].items() if attr in static}
    for attr, default in required.items():
        if attr not in varying:
            ok &= static[attr].map(_value_signature) == _value_signature(default)
    if c.name == "StorageUnit":
        cyclic = static.cyclic_state_of_charge.astype(bool) | static.cyclic_state_of_charge_per_period.astype(bool)
        ok &= cyclic | (static.state_of_charge_initial.astype(float) == 0.0)

    names = static.index[ok.to_numpy()]
    series_required = [attr for attr in required if attr in varying]
    if series_required and not names.empty:
        signatures = _signatures(c, names, pd.Index(series_required), snapshots)
        expected = pd.Series({attr: _value_signature(required[attr]) for attr in series_required})
        names = names[(signatures == expected).all(axis=1).to_numpy()]
    return names


def _sensitive_carriers(n: pypsa.Network, period: int, config: dict, opts) -> tuple[pd.Series, set]:
    """Growth group of each growth-limited carrier, and the carriers of TCT targets before ``period``."""
    growth = pd.Series(dtype=object)
    limits, _ = read_growth_limits((config.get("costs") or {}).get("max_growth"))
    if not limits.empty:
        carriers = pd.Index(
            pd.concat([n.components[c].static.get("carrier", pd.Series(dtype=object)) for c in COMPONENTS]).unique(),
        ).dropna()
        growth = group_carriers(limits.index, carriers.astype(str))

    tct = set()
    path = (config.get("electricity") or {}).get("technology_capacity_targets")
    if "TCT" in opts and path:
        targets = pd.read_csv(path, comment="#")
        # "all" counts every asset whether active or not, the horizon's own targets what is active in it
        horizon = pd.to_numeric(targets.planning_horizon, errors="coerce")
        for carriers in targets.carrier[(horizon < period).to_numpy()]:
            tct |= {carrier.strip() for carrier in str(carriers).split(",")}
    return growth, tct


def _build_class(n: pypsa.Network, static: pd.DataFrame, growth: pd.Series, tct: set) -> pd.Series:
    """What of the build of an asset its group must share (see the module docstring)."""
    periods = set(int(p) for p in n.investment_periods)
    build_year = static.build_year.astype(int)
    vintage = ~static.index.str.contains("existing", case=False, na=False) & build_year.isin(periods)
    out = pd.Series("", index=static.index, dtype=object)
    in_growth = static.carrier.isin(growth.index)
    out[in_growth & vintage] = "vintage"
    fleet = in_growth & ~vintage
    out[fleet] = "fleet " + build_year[fleet].astype(str)
    in_tct = static.carrier.isin(tct)
    out[in_tct] = "build " + build_year[in_tct].astype(str) + " " + static.lifetime[in_tct].astype(str)
    return out


def _group(c, names: pd.Index, build: pd.Series, snapshots: pd.Index) -> pd.Series:
    """Group number of each of ``names``; groups of one asset are left out."""
    static = c.static.loc[names]
    varying = set(_varying_inputs(c))
    outputs = set(c.defaults.index[c.defaults.status == "Output"])
    columns = [
        col
        for col in static.columns
        if col not in IGNORED and col not in varying and col not in outputs and not IGNORED_PATTERN.search(col)
    ]
    keys = static[columns].astype(object).assign(_build=build.loc[names])
    first = keys.groupby(list(keys.columns), dropna=False, sort=False).ngroup()
    several = first.duplicated(keep=False)
    if not several.any():
        return pd.Series(dtype=int)

    names = names[several.to_numpy()]
    keys = keys.loc[names].join(_signatures(c, names, pd.Index(sorted(varying)), snapshots), rsuffix="_series")
    group = keys.groupby(list(keys.columns), dropna=False, sort=False).ngroup()
    return group[group.duplicated(keep=False)]


def _merge_component(n: pypsa.Network, c, group: pd.Series) -> MergedGroups:
    """Replace each group of ``c`` by one asset; returns what puts the members back."""
    static = c.static
    order = static.index.copy()
    members = group.index
    rows = static.loc[members]
    ids = group.to_numpy()

    capacity = rows.p_nom.astype(float)
    total = capacity.groupby(ids).transform("sum")
    share = np.where(total > 0, capacity / total.where(total > 0, 1.0), 0.0)

    by_group = rows.assign(_group=ids).groupby("_group", sort=False)
    first = by_group.head(1)
    labels = pd.Index(first._group.to_numpy())
    names = pd.Index(
        [f"{name} (+{size - 1} merged)" for name, size in zip(first.index, by_group.size().reindex(labels))],
        dtype=static.index.dtype,
        name=static.index.name,
    )
    if names.isin(static.index).any():
        raise ValueError(f"Merged {c.name} names collide with existing ones: {list(names[names.isin(static.index)])}")

    merged = first.drop(columns="_group").copy()
    merged.index = names
    sums = by_group[["p_nom", "p_nom_min", "p_nom_max"]].sum().reindex(labels)
    for col in sums.columns:
        merged[col] = sums[col].to_numpy()
    if "p_nom_opt" in merged:
        merged["p_nom_opt"] = sums["p_nom"].to_numpy()
    if "state_of_charge_initial" in merged:
        merged["state_of_charge_initial"] = by_group.state_of_charge_initial.sum().reindex(labels).to_numpy()
    weight = capacity.where(total > 0, 1.0)
    cost = (rows.capital_cost.astype(float) * weight).groupby(ids).sum() / weight.groupby(ids).sum()
    merged["capital_cost"] = cost.reindex(labels).to_numpy()
    # active in the horizon like every member: built with the last of them, retired with the first
    end = (rows.build_year.astype(float) + rows.lifetime.astype(float)).groupby(ids).min().reindex(labels)
    build_year = rows.build_year.groupby(ids).max().reindex(labels)
    merged["build_year"] = build_year.to_numpy().astype(static.build_year.dtype)
    merged["lifetime"] = (end - build_year.astype(float)).to_numpy()

    position = pd.Series(np.arange(len(labels)), index=labels)
    group_position = position.reindex(ids).to_numpy()

    stashed = {}
    for attr, df in list(c.dynamic.items()):
        columns = df.columns.intersection(members)
        if columns.empty:
            continue
        stashed[attr] = df[columns].copy()
        kept = df.drop(columns=columns)
        # a merged asset takes the series of its first member (equal over the horizon to the others')
        is_input = attr in c.defaults.index and str(c.defaults.at[attr, "status"]).startswith("Input")
        sources = [name for name in first.index if name in columns] if is_input else []
        if sources:
            new = df[sources].copy()
            new.columns = names[position.reindex(first.loc[sources, "_group"]).to_numpy()]
            kept = _join_columns(kept, new, df.columns)
        c.dynamic[attr] = kept

    c.static = pd.concat([static.drop(index=members), merged])
    return MergedGroups(
        component=c.name,
        names=names,
        members=members,
        group=group_position,
        share=np.asarray(share, dtype=float),
        static=rows,
        dynamic=stashed,
        order=order,
    )


def merge_fixed_assets(
    n: pypsa.Network,
    period: int,
    snapshots: pd.Index,
    config: dict | None = None,
    opts=(),
) -> MergeState:
    """
    Replace each group of identical fixed assets of one bus by one asset for the horizon ``period``.

    ``snapshots`` are the snapshots of the horizon, over which time-varying inputs must be
    equal; ``config`` and ``opts`` tell which constraints read the build of an asset (module
    docstring). Returns the state :func:`split_merged_assets` puts the members back from.
    """
    config = config or {}
    state = MergeState(period=int(period), snapshots=snapshots)
    if (n.snapshots.get_indexer(snapshots) < 0).any():
        raise ValueError("The snapshots of the horizon are not all snapshots of the network.")
    growth, tct = _sensitive_carriers(n, int(period), config, opts)

    for name in COMPONENTS:
        c = n.components[name]
        if c.static.empty:
            continue
        candidates = _candidates(c, int(period), snapshots)
        if len(candidates) < 2:
            continue
        build = _build_class(n, c.static.loc[candidates], growth, tct)
        group = _group(c, candidates, build, snapshots)
        if group.empty:
            continue
        merged = _merge_component(n, c, group)
        state.merged.append(merged)
        logger.info(
            f"Horizon {period}: {len(merged.members)} fixed {name}s solved as {len(merged.names)} merged assets "
            f"({len(merged.members) - len(merged.names)} fewer; {len(candidates)} fixed and mergeable in all).",
        )
    return state


def _join_columns(df: pd.DataFrame, part: pd.DataFrame, like: pd.Index) -> pd.DataFrame:
    """``df`` with the columns of ``part`` appended, its column index of the dtype and name of ``like``.

    pandas 3 infers the str dtype for the joined names, where PyPSA keeps object dtype.
    """
    joined = pd.concat([df, part], axis=1)
    joined.columns = pd.Index(joined.columns, dtype=like.dtype, name=like.name)
    return joined


def _restore_dtypes(static: pd.DataFrame, dtypes: pd.Series) -> pd.DataFrame:
    for col, dtype in dtypes.items():
        if col in static and static[col].dtype != dtype:
            try:
                static[col] = static[col].astype(dtype)
            except (TypeError, ValueError):
                pass
    return static


def split_merged_assets(n: pypsa.Network, state: MergeState | None, solved: bool = True) -> None:
    """
    Put back the assets :func:`merge_fixed_assets` merged, with their results of the horizon.

    With ``solved``, each member gets its capacity share of the merged asset's extensive outputs
    over the horizon's snapshots and its duals (``mu_*``), and ``p_nom_opt = p_nom``; without,
    the members come back as they were (a failed solve).
    """
    if state is None:
        return
    rows = n.snapshots.get_indexer(state.snapshots)
    for merged in reversed(state.merged):
        c = n.components[merged.component]
        defaults = c.defaults

        # each output of the merged assets over the horizon, and which merged assets have it
        outputs = {}
        if solved:
            for attr, df in c.dynamic.items():
                if attr not in defaults.index or defaults.at[attr, "status"] != "Output":
                    continue
                present = merged.names.isin(df.columns)
                if not present.any():
                    continue
                values = np.full((len(rows), len(merged.names)), np.nan)
                columns = df.columns.get_indexer(merged.names[present])
                values[:, present] = df.iloc[_rows(df, state.snapshots), columns].to_numpy(dtype=float)
                outputs[attr] = (values, present)

        dtypes = c.static.dtypes
        static = c.static.drop(index=merged.names)
        static = pd.concat([static, merged.static])
        if set(static.index) == set(merged.order):
            static = static.reindex(merged.order)
        static = _restore_dtypes(static, dtypes)
        if solved and "p_nom_opt" in static:
            static.loc[merged.members, "p_nom_opt"] = static.loc[merged.members, "p_nom"].astype(float)
        c.static = static

        for attr in set(c.dynamic.keys()) | set(merged.dynamic) | set(outputs):
            df = c.dynamic[attr] if attr in c.dynamic else pd.DataFrame(index=n.snapshots)
            df = df.drop(columns=df.columns.intersection(merged.names))
            part = merged.dynamic.get(attr)
            if attr in outputs:
                try:
                    default = float(defaults.at[attr, "default"])
                except (KeyError, TypeError, ValueError):
                    default = np.nan
                stashed = part
                part = pd.DataFrame(index=n.snapshots, columns=merged.members) if part is None else part
                # a writable copy (pandas' copy-on-write hands out read-only arrays)
                values = np.array(part.reindex(columns=merged.members).to_numpy(dtype=float, na_value=np.nan))
                if stashed is None:
                    values[:] = default
                else:
                    values[:, ~merged.members.isin(stashed.columns)] = default
                result, present = outputs[attr]
                result = result[:, merged.group]
                if not (attr.startswith("mu_") or attr in INTENSIVE_OUTPUTS):
                    result = result * merged.share
                # members whose merged asset has no result keep what they had
                solved_members = present[merged.group]
                values[np.ix_(rows, solved_members)] = result[:, solved_members]
                part = pd.DataFrame(values, index=n.snapshots, columns=merged.members)
            if part is not None and not part.empty:
                like = df.columns if len(df.columns) else pd.Index([], dtype=c.static.index.dtype)
                df = _join_columns(df, part, like)
                # in the order of the components, as without the merge
                if df.columns.isin(c.static.index).all():
                    df = df[c.static.index.intersection(df.columns, sort=False)]
            c.dynamic[attr] = df
