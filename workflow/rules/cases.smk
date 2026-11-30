# Cases mode: several scenarios in one snakemake run.
#
# A config with a `cases:` mapping (e.g. config/cases.yaml) runs every case at once:
#
#   run:
#     name: bill                 # every case lives under <dir>/bill/<case>/
#   ...                          # anything else here is common to all cases
#   cases:
#     base: {}                   # the common config as is
#     no_sssc:                   # the common config plus these overrides
#       lines: {sssc: {enable: false}}
#
#   snakemake -j8 --configfile config/cases.yaml
#
# Each case is a module instance of this same Snakefile, loaded with the common config
# merged with its overrides (nested mappings merge, lists and scalars are replaced), so
# every config read, at parse time, in params and in scripts, sees that case's config.
# Its run.name becomes <run.name>/<case>, so resources/, results/, logs/ and benchmarks/
# split per case. The top-level workflow, with the common config, builds what every
# case shares: data/, cutouts/, powerplants.csv, and the shapes, HIFLD grid and base
# network under <dir>/<run.name>/shared/. Every case module defines those rules too;
# the ruleorder below makes the top-level copy build them once.
#
# A case whose config differs from the common one only in DOWNSTREAM_CONFIG_KEYS also
# shares everything up to add_extra_components: its resources/ point at the shared
# directory (run.upstream_dir), and only the files of CASE_STAGE_RULES (prepare_network,
# add_sectors, line upgrades) go to resources/<run.name>/<case>/ (CASE_RESOURCES). Any
# other case builds its whole chain after the base network under its own directory.

import re
from collections import defaultdict

from snakemake.logging import logger
from snakemake.utils import update_config

# Config read by the shared rules (build_shapes, build_hifld_grid, build_base_network,
# build_powerplants, the retrieve rules). A case that changes one would silently get
# the common build, so it is an error. Extend this list when a shared rule starts
# reading another key.
SHARED_CONFIG_KEYS = [
    ("model_topology",),
    ("offshore_network",),
    ("offshore_shape",),
    ("renewable", "offwind", "min_shore_distance"),
    ("renewable", "offwind", "max_shore_distance"),
    ("lines", "length_factor"),
    ("lines", "types"),
    ("electricity", "demand", "bus_allocation"),
    ("atlite",),
    ("enable", "build_cutout"),
    ("costs", "ng_fuel_year"),
    ("renewable", "EGS", "dispatch"),
    ("pudl_path",),
]

# Config read only by CASE_STAGE_RULES and the rules after them (solve_network, the
# postprocessing), never by a rule up to add_extra_components or by its script. A case
# that changes nothing else reuses the shared build up to add_extra_components. Add a
# key only after checking every reader (grep rules/ and scripts/, including whole-section
# reads such as config_provider("lines") that a shared script might index).
DOWNSTREAM_CONFIG_KEYS = [
    ("scenario", "ll"),
    ("lines", "expand_across_trans_grp"),
    ("lines", "dlr"),
    ("lines", "reconductoring"),
    ("lines", "sssc"),
    ("costs", "max_growth"),
    ("electricity", "min_unit_capacity"),
]

# Rules after add_extra_components that write under resources/ and read
# DOWNSTREAM_CONFIG_KEYS: their outputs must use CASE_RESOURCES (CASE_NETWORKS,
# CASE_PROFILES), never the shared directory.
CASE_STAGE_RULES = {"build_line_upgrades", "prepare_network", "add_sectors"}

# Output locations the cases may share; any other file written by the same rule in
# every case would be overwritten case by case.
SHARED_OUTPUT_PREFIXES = (
    SHARED_RESOURCES,
    DATA,
    "cutouts/",
    "repo_data/",
    "../docs/",
    "resources/powerplants/",
)


def _config_value(cfg, keys):
    for key in keys:
        if not isinstance(cfg, dict) or key not in cfg:
            return None
        cfg = cfg[key]
    return cfg


def _without_downstream(cfg):
    """``cfg`` without DOWNSTREAM_CONFIG_KEYS."""
    cfg = copy.deepcopy(cfg)
    for keys in DOWNSTREAM_CONFIG_KEYS:
        node = cfg
        for key in keys[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(keys[-1], None)
    return cfg


def case_config(name, overrides):
    """The common config with one case's overrides, writing under <run.name>/<name>/."""
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError(f"cases.{name} must be a mapping of config overrides.")
    overrides = overrides or {}
    if "run" in overrides or "cases" in overrides:
        raise ValueError(
            f"cases.{name} overrides `{'run' if 'run' in overrides else 'cases'}`; "
            "set run options once, for all cases, outside `cases:`."
        )
    cfg = copy.deepcopy(COMMON_CONFIG)
    update_config(cfg, copy.deepcopy(overrides))
    changed = [
        ".".join(keys)
        for keys in SHARED_CONFIG_KEYS
        if _config_value(cfg, keys) != _config_value(COMMON_CONFIG, keys)
    ]
    if changed:
        raise ValueError(
            f"cases.{name} changes {', '.join(changed)}, which the shared base network "
            "(or shared data) is built from; set it outside `cases:` for all cases."
        )
    # compared before run is changed below
    shares_upstream = _without_downstream(cfg) == _without_downstream(COMMON_CONFIG)
    base = COMMON_CONFIG["run"].get("name")
    cfg["run"]["name"] = f"{base}/{name}" if base else name
    cfg["run"]["shared_dir"] = SHARED_RDIR
    if shares_upstream:
        cfg["run"]["upstream_dir"] = SHARED_RDIR
        SHARES_UPSTREAM.append(name)
    return cfg


SHARES_UPSTREAM = []


if run.get("shared_resources"):
    raise ValueError("run.shared_resources cannot be combined with `cases:`.")

CASE_RULE_PREFIX = {}
for case_name, case_overrides in CASES.items():
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(case_name)):
        raise ValueError(
            f"Case name {case_name!r}: use letters, digits, '.', '_' or '-' (it becomes a directory)."
        )
    if case_name == "shared":
        raise ValueError("`shared` is reserved for the directory every case shares.")
    prefix = "case_" + re.sub(r"\W", "_", str(case_name))
    if prefix in CASE_RULE_PREFIX.values():
        raise ValueError(f"Case names collide after sanitizing: {case_name!r}.")
    CASE_RULE_PREFIX[case_name] = prefix
    workflow.module(
        prefix,
        snakefile=workflow.main_snakefile,
        config=case_config(case_name, case_overrides),
    )
    workflow.userule(rules=["*"], from_module=prefix, name_modifier=prefix + "_*")(
        lambda: None
    )

_own_build = [case for case in CASES if case not in SHARES_UPSTREAM]
logger.info(
    f"Cases mode: {len(SHARES_UPSTREAM)} of {len(CASES)} cases share the build up to "
    "add_extra_components"
    + (f"; own build: {', '.join(map(str, _own_build))}" if _own_build else "")
)


# Rules writing the same file: the top-level copy (common config) first, then the cases
# in order. Anything shared outside SHARED_OUTPUT_PREFIXES is a per-case file on a path
# that does not depend on run.name.
def _instance(rule_name):
    """The case a rule belongs to, or None for the top-level (shared) workflow."""
    for case, prefix in CASE_RULE_PREFIX.items():
        if rule_name.startswith(prefix + "_"):
            return case
    return None


_producers = defaultdict(list)
for _rule in workflow.rules:
    for _output in _rule.output:
        _producers[str(_output)].append(_rule.name)


def _base_rule(rule_name):
    """The rule name without its case prefix."""
    case = _instance(rule_name)
    return (
        rule_name[len(CASE_RULE_PREFIX[case]) + 1 :] if case is not None else rule_name
    )


_collisions = []
for _output, _names in _producers.items():
    # Within one workflow (e.g. solve_network vs solve_network_validation) the
    # usual rule resolution applies; only copies across cases matter here.
    if len({_instance(name) for name in _names}) < 2:
        continue
    # a case-stage file reads the case's own config: never one shared copy
    if not _output.startswith(SHARED_OUTPUT_PREFIXES) or any(
        _base_rule(name) in CASE_STAGE_RULES for name in _names
    ):
        _collisions.append(f"{_output} ({', '.join(_names)})")
        continue
    workflow.ruleorder(*_names)
if _collisions:
    raise ValueError(
        "Every case would write these files to the same path; route them through "
        "RESOURCES/RESULTS (CASE_RESOURCES for CASE_STAGE_RULES) or add them to "
        "SHARED_OUTPUT_PREFIXES:\n  " + "\n  ".join(_collisions)
    )


def case_targets(target, wildcards):
    """The inputs of rule `target` of every case."""
    files = []
    for prefix in CASE_RULE_PREFIX.values():
        for item in workflow.get_rule(f"{prefix}_{target}").input:
            files.extend(item(wildcards) if callable(item) else [item])
    return files
