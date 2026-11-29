"""
Adds demand to the network.

Depending on study, the load will all be aggregated to a single load
type, or distributed to different sectors and end use fuels.
"""

import logging
from pathlib import Path

import pandas as pd
import pypsa
from _helpers import configure_logging, get_multiindex_snapshots, log_network_schema, mock_snakemake
from constants_sector import (
    TRANSPORT_FUELS,
    SecCarriers,
    SecNames,
)

logger = logging.getLogger(__name__)


def attach_demand(n: pypsa.Network, df: pd.DataFrame, carrier: str, suffix: str):
    """
    Add demand to network from specified configuration setting.

    Returns network with demand added.
    """
    df.index = pd.to_datetime(df.index)
    assert len(df.index) == len(
        n.snapshots,
    ), "Demand time series length does not match network snapshots"
    df.index = n.snapshots
    n.add(
        "Load",
        df.columns,
        suffix=suffix,
        bus=df.columns,
        p_set=df,
        carrier=carrier,
    )


def to_busbar(df: pd.DataFrame, distribution_loss: float) -> pd.DataFrame:
    """End-use electricity demand grossed up by the distribution losses to the transmission busbar."""
    if not 0.0 <= distribution_loss < 1.0:
        raise ValueError(f"electricity.demand.distribution_loss must be in [0, 1), got {distribution_loss}")
    return df / (1.0 - distribution_loss)


def parse_demand_file(demand_file: str, simpl: str) -> list[str]:
    """Splits a ``{sector}_{end_use}_s{simpl}.pkl`` demand file name into its parts."""
    return Path(demand_file).name.removesuffix(f"_s{simpl}.pkl").split("_")


if __name__ == "__main__":
    if "snakemake" not in globals():
        snakemake = mock_snakemake("add_demand", interconnect="western")
    configure_logging(snakemake)

    demand_files = snakemake.input.demand
    n = pypsa.Network(snakemake.input.network)
    schema_entry = log_network_schema(n, stage="entry")

    sectors = snakemake.params.sectors

    # add snapshots
    sns_config = snakemake.params.snapshots
    planning_horizons = snakemake.params.planning_horizons

    n.snapshots = get_multiindex_snapshots(sns_config, planning_horizons)
    n.set_investment_periods(periods=planning_horizons)

    if isinstance(demand_files, str):
        demand_files = [demand_files]

    # demand profiles are end-use; the network balances at the busbar
    distribution_loss = float(snakemake.params.get("distribution_loss", 0.0) or 0.0)

    if sectors == "E" or sectors == "":  # electricity only
        assert len(demand_files) == 1

        suffix = ""
        carrier = "AC"

        df = to_busbar(pd.read_csv(demand_files[0], index_col=0), distribution_loss)
        attach_demand(n, df, carrier, suffix)
        logger.info(f"Electricity demand added to network (end-use / (1 - {distribution_loss:g}) distribution losses)")

    else:  # sector files
        for demand_file in demand_files:
            parsed_name = parse_demand_file(demand_file, snakemake.wildcards.simpl)

            if len(parsed_name) == 2:
                sector = parsed_name[0].upper()
                end_use = parsed_name[1].upper().replace("-", "_")

                sec_name = SecNames[sector].value
                if sector.lower() == "transport":  # hack for now to get names to work
                    sec_car = TRANSPORT_FUELS[end_use.lower()]
                else:
                    sec_car = SecCarriers[end_use].value

                carrier = f"{sec_name}-{sec_car}"

                log_statement = f"{sector} {end_use} demand added to network"

            else:
                raise NotImplementedError

            suffix = f"-{carrier}"

            df = pd.read_pickle(demand_file)
            if sector.lower() != "transport" and end_use == SecCarriers.ELECTRICITY.name:
                df = to_busbar(df, distribution_loss)
            attach_demand(n, df, carrier, suffix)
            logger.info(log_statement)

    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output.network)
