# Rules to Optimize/Solve Network


def pop_layout_input(wildcards):
    if wildcards["sector"] != "E":
        return POPULATION + "{interconnect}/pop_layout_elec_s{simpl}_c{clusters}.csv"
    else:
        return []


def ev_policy_input(wildcards):
    if wildcards["sector"] != "E":
        return "repo_data/config/policy_constraints/ev_policy.csv"
    else:
        return []


rule solve_network:
    params:
        solving=config_provider("solving"),
        foresight=config_provider("foresight"),
        # KVL cycle bases, shared by every case on the same topology (see configure_cycle_basis)
        cycle_basis_cache=SHARED_RESOURCES + "cycle_basis/",
    input:
        unpack(line_upgrade_files),
        network=CASE_NETWORKS
        + "{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}.nc",
        flowgates="repo_data/ReEDS_Constraints/transmission/transmission_capacity_init_AC_ba_NARIS2024.csv",
        safer_reeds="repo_data/config/policy_constraints/reeds/prm_annual.csv",
        rps_reeds="repo_data/config/policy_constraints/reeds/rps_fraction.csv",
        ces_reeds="repo_data/config/policy_constraints/reeds/ces_fraction.csv",
        rec_trade="repo_data/config/policy_constraints/reeds/rectable.csv",
        rec_hydrofrac="repo_data/config/policy_constraints/reeds/hydrofrac_policy.csv",
        rec_oosfrac="repo_data/config/policy_constraints/reeds/oosfrac.csv",
        rec_style="repo_data/config/policy_constraints/reeds/recstyle.csv",
        rec_unbundled_rps="repo_data/config/policy_constraints/reeds/unbundled_limit_rps.csv",
        rec_unbundled_ces="repo_data/config/policy_constraints/reeds/unbundled_limit_ces.csv",
        rec_banned_rps="repo_data/config/policy_constraints/reeds/techs_banned_rps.csv",
        rec_banned_ces="repo_data/config/policy_constraints/reeds/techs_banned_ces.csv",
        rec_banned_imports_rps="repo_data/config/policy_constraints/reeds/techs_banned_imports_rps.csv",
        interface_limits=config["electricity"]["transmission_interface_limits"],
        pop_layout=pop_layout_input,
        ev_policy=ev_policy_input,
    output:
        network=RESULTS
        + "{interconnect}/networks/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}.nc",
        config=RESULTS
        + "{interconnect}/configs/config.elec_s{simpl}_c{clusters}_l{ll}_{opts}_{sector}.yaml",
    log:
        solver=normpath(
            LOGS
            + "solve_network/{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}_solver.log"
        ),
        python=LOGS
        + "solve_network/{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}_python.log",
    benchmark:
        (
            BENCHMARKS
            + "solve_network/{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}"
        )
    threads: solver_threads
    resources:
        walltime=config_provider("walltime", "solve_network"),
        mem_mb=lambda wildcards, input, attempt: (input.size // 100000) * attempt * 150,
    conda:
        "../envs/environment.yaml"
    script:
        "../scripts/solve_network.py"
