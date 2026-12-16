"""
build_prepared.py - Build flows_prepared.parquet from the raw flows.parquet.

Script version of scratch/genera_flows_prepared.ipynb (same logic, English column names).

Steps:
    1. clean     drop flows with start_rtt = 0 or end_rtt = 0 (failed RTT readings) and assign
                 each flow to train / val / test with the boundaries in splits.json
    2. prefixes  IPv4/IPv6 network prefixes of every IP address (levels L1, L2, L3)
    3. ports     service ports fitted on the TRAIN flows before the tune cutoff only: ports below 32768 seen in at least
                 N_THRESHOLD training flows, plus two fixed ranges (dCache WAN, IN2P3 pools)
    4. write     orientation (client -> server or server -> client), server/client columns,
                 port categories; the result is written to flows_prepared.parquet, and the
                 fitted choices to preparation_config.json next to it

Output columns that differ from the notebook (Italian names there):
    verso -> orientation, verso_incerto -> orientation_ambiguous, an_durata_s -> an_duration_s,
    porta_servizio -> service_port, porta_client -> client_port_band.
db.register_prepared() works with both versions of the file.

Columns starting with "an_" are known only at the END of the flow: they are kept for analysis
and evaluation, never as model inputs (leakage).

Usage (from the root of the repository):
    python -m flowtok.build_prepared
    python -m flowtok.build_prepared --input /scratch/pavan/flows.parquet
    python -m flowtok.build_prepared --help          # all the options
"""

import argparse
import ipaddress
import json
import time
from pathlib import Path

import duckdb
import pandas as pd

from flowtok import db, paths

# =============================================================================
# Parameters (same values as the notebook)
# =============================================================================

N_THRESHOLD = 1000  # min training flows for a named service port
SERVICE_PORT_RANGES = [(20000, 24999), (30000, 30999)]  # always service ports (see docs)
EPHEMERAL_RANGE = (32768, 60999)  # Linux default range for client ports
PREFIX_LENGTHS = {"L1": (16, 32), "L2": (24, 48), "L3": (24, 64)}  # (IPv4, IPv6) per level


# =============================================================================
# Command line
# =============================================================================


def parse_args():
    """Read the options from the command line; every option has a default."""
    parser = argparse.ArgumentParser(
        description="Build flows_prepared.parquet from the raw flows.parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=paths.DATA_DIR / "flows.parquet",
        help="raw flows (default: <data dir>/student_dataset/flows.parquet; "
        "<data dir> = $FLOWTOK_DATA_DIR if set, else data/)",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=paths.DATA_DIR / "splits.json",
        help="split boundaries (default: <data dir>/student_dataset/splits.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=paths.PREPARED,
        help="output file (default: <data dir>/student_dataset/flows_prepared.parquet)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the output file if it already exists"
    )
    parser.add_argument(
        "--ports-from",
        type=Path,
        default=None,
        help="preparation_config.json of a training run: reuse its named service ports instead "
        "of fitting them (to prepare new flows for a model that is already trained)",
    )
    parser.add_argument("--threads", type=int, default=8, help="DuckDB threads (default 8)")
    parser.add_argument("--memory", default="8GB", help="DuckDB memory limit (default 8GB)")
    return parser.parse_args()


# =============================================================================
# Steps
# =============================================================================


def register_clean(con, input_file, splits_file):
    """Step 1. View `flows_clean`: valid RTTs only, with t_start and split."""
    with open(splits_file) as f:
        splits = json.load(f)
    train_end = splits["train_end_inclusive"]
    val_end = splits["validation_end_inclusive"]

    con.execute(
        f"CREATE OR REPLACE VIEW flows AS SELECT * FROM read_parquet('{input_file.as_posix()}')"
    )
    con.execute(f"""
        CREATE OR REPLACE VIEW flows_clean AS
        SELECT
            *,
            CAST(flow_start AS TIMESTAMPTZ) AS t_start,
            CASE
                WHEN CAST(flow_start AS TIMESTAMPTZ) <= TIMESTAMPTZ '{train_end}' THEN 'train'
                WHEN CAST(flow_start AS TIMESTAMPTZ) <= TIMESTAMPTZ '{val_end}'   THEN 'val'
                ELSE 'test'
            END AS split
        FROM flows
        WHERE start_rtt > 0 AND end_rtt > 0
    """)
    n_raw = con.execute("SELECT COUNT(*) FROM flows").fetchone()[0]
    counts = con.execute(
        "SELECT split, COUNT(*) AS n FROM flows_clean GROUP BY split ORDER BY split"
    ).df()
    print(f"Raw flows: {n_raw:,} | kept: {int(counts['n'].sum()):,}")
    print(counts.to_string(index=False))


def prefixes(ip_string):
    """Version and prefix at each level of one IP address (None if the address is not valid)."""
    try:
        ip = ipaddress.ip_address(ip_string)
    except ValueError:
        return {"version": None, **{level: None for level in PREFIX_LENGTHS}}
    if ip.version == 6 and ip.ipv4_mapped is not None:  # ::ffff:a.b.c.d is an IPv4 address
        ip = ip.ipv4_mapped
    out = {"version": ip.version}
    for level, (len4, len6) in PREFIX_LENGTHS.items():
        length = len4 if ip.version == 4 else len6
        out[level] = str(ipaddress.ip_network(f"{ip}/{length}", strict=False))
    return out


def register_ip_map(con):
    """Step 2. Table `ip_map`: one row per distinct IP with its L1, L2, L3 prefixes."""
    ips = con.execute("""
        SELECT "meta.src_ip" AS ip FROM flows_clean
        UNION
        SELECT "meta.dst_ip" FROM flows_clean
    """).df()["ip"]
    ip_map = pd.DataFrame([prefixes(s) for s in ips])
    ip_map.insert(0, "ip", ips.values)
    con.register("ip_map", ip_map)
    print(f"Distinct IPs: {len(ip_map):,} | not valid: {int(ip_map['version'].isna().sum())}")


def fit_service_ports(con, cutoff, n_min=N_THRESHOLD, table="flows_clean"):
    """Step 3. Named service ports, fitted on the training flows before the tune cutoff only.
    Defines the SQL macros."""
    candidates = con.execute(f"""
        SELECT port, SUM(n) AS n
        FROM (
            SELECT "meta.dst_port" AS port, COUNT(*) AS n
            FROM {table} WHERE split = 'train' AND epoch(t_start) < {cutoff} GROUP BY 1
            UNION ALL
            SELECT "meta.src_port", COUNT(*)
            FROM {table} WHERE split = 'train' AND epoch(t_start) < {cutoff} GROUP BY 1
        )
        WHERE port < {EPHEMERAL_RANGE[0]}
        GROUP BY port
        HAVING SUM(n) >= {n_min}
        ORDER BY n DESC
    """).df()

    in_range = pd.Series(False, index=candidates.index)
    for low, high in SERVICE_PORT_RANGES:
        in_range |= candidates["port"].between(low, high)
    named = candidates.loc[~in_range, "port"].astype(int).tolist()
    print(f"Candidate ports: {len(candidates)} | named service ports: {len(named)}")
    return define_port_macros(con, named)


def define_port_macros(con, named):
    """SQL macros is_service, service_port_cat and port_band for a given list of named ports
    (fitted by fit_service_ports, or frozen from the preparation_config.json of a training run)."""
    # SQL pieces: "x IN (443, 1094, ...)" and "x BETWEEN 20000 AND 24999 OR ..."
    named_sql = ", ".join(map(str, named)) if named else "NULL"  # IN (NULL) is never true
    ranges_sql = " OR ".join(f"x BETWEEN {low} AND {high}" for low, high in SERVICE_PORT_RANGES)
    eph_low, eph_high = EPHEMERAL_RANGE

    # is_service(x): is port x a service (server) port?
    con.execute(f"""
        CREATE OR REPLACE MACRO is_service(x) AS
            x IN ({named_sql}) OR {ranges_sql}
    """)
    # service_port_cat(p): category of the server port (named ports keep their number)
    range_cases = "\n".join(
        f"WHEN p BETWEEN {low} AND {high} THEN 'RANGE_{low}'" for low, high in SERVICE_PORT_RANGES
    )
    con.execute(f"""
        CREATE OR REPLACE MACRO service_port_cat(p) AS
            CASE
                {range_cases}
                WHEN p IN ({named_sql})    THEN CAST(p AS VARCHAR)
                WHEN p < 1024              THEN 'WELL_KNOWN'
                WHEN p < {eph_low}         THEN 'REGISTERED'
                WHEN p <= {eph_high}       THEN 'EPHEMERAL'
                ELSE                            'HIGH'
            END
    """)
    # port_band(p): coarse band of the client port
    con.execute(f"""
        CREATE OR REPLACE MACRO port_band(p) AS
            CASE
                WHEN p < 1024       THEN 'WELL_KNOWN'
                WHEN p < {eph_low}  THEN 'REGISTERED'
                WHEN p <= {eph_high} THEN 'EPHEMERAL'
                ELSE                     'HIGH'
            END
    """)
    return named


def orientation_sql(dst, src):
    """SQL for the orientation from the two ports: C2S if the destination is the server.
    If both ports are service ports, the lower one is taken as the server whatever the
    direction (the flow is then marked ambiguous, see ambiguous_sql) (#27)."""
    eph_low = EPHEMERAL_RANGE[0]
    return f"""CASE
                    WHEN is_service({dst}) AND is_service({src})
                        THEN CASE WHEN {dst} <= {src} THEN 'C2S' ELSE 'S2C' END
                    WHEN is_service({dst}) THEN 'C2S'
                    WHEN is_service({src}) THEN 'S2C'
                    WHEN {dst} < {eph_low} AND {src} >= {eph_low} THEN 'C2S'
                    WHEN {src} < {eph_low} AND {dst} >= {eph_low} THEN 'S2C'
                    WHEN {dst} <= {src} THEN 'C2S'
                    ELSE 'S2C'
                END"""


def ambiguous_sql(dst, src):
    """SQL: TRUE when the ports cannot tell which endpoint is the server: both are service
    ports (#27), or neither is and both are on the same side of the ephemeral range."""
    eph_low = EPHEMERAL_RANGE[0]
    return f"""((is_service({dst}) AND is_service({src}))
                 OR NOT (is_service({dst}) OR is_service({src})
                         OR ({dst} < {eph_low}) <> ({src} < {eph_low})))"""


def register_prepared_view(con):
    """Step 4. View `flows_prepared`: orientation, server/client columns, port categories."""
    canonical = []
    for col in ["site", "asn", "L1", "L2", "L3"]:
        canonical.append(
            f"CASE WHEN orientation = 'C2S' THEN dst_{col} ELSE src_{col} END AS server_{col}"
        )
        canonical.append(
            f"CASE WHEN orientation = 'C2S' THEN src_{col} ELSE dst_{col} END AS client_{col}"
        )
    canonical_sql = ",\n            ".join(canonical)
    dst, src = 'f."meta.dst_port"', 'f."meta.src_port"'
    orientation = orientation_sql(dst, src)
    ambiguous = ambiguous_sql(dst, src)

    con.execute(f"""
        CREATE OR REPLACE VIEW flows_prepared AS
        WITH base AS (
            SELECT
                f.*,
                ms.L1 AS src_L1, ms.L2 AS src_L2, ms.L3 AS src_L3,
                md.L1 AS dst_L1, md.L2 AS dst_L2, md.L3 AS dst_L3,
                -- C2S: the destination is the server; S2C: the source is the server
                {orientation} AS orientation,
                -- ambiguous: the ports alone cannot tell which endpoint is the server
                {ambiguous} AS orientation_ambiguous
            FROM flows_clean AS f
            LEFT JOIN ip_map AS ms ON f."meta.src_ip" = ms.ip
            LEFT JOIN ip_map AS md ON f."meta.dst_ip" = md.ip
        ),
        clean AS (
            SELECT
                flow_id, t_start, split,
                delta_rtt, start_rtt,
                end_rtt            AS an_end_rtt,
                endpoints_reversed AS an_endpoints_reversed,
                epoch(CAST(flow_end AS TIMESTAMPTZ)) - epoch(t_start) AS an_duration_s,
                "meta.ip_version"      AS ip_version,
                "meta.experiment_name" AS experiment,
                "meta.experiment_name" || '_' || CAST("meta.activity_id" AS VARCHAR) AS exp_act,
                COALESCE("meta.application", 'MISSING') AS application,
                "meta.syslog.hostname" AS hostname,
                COALESCE("meta.cric.src.name", 'MISSING') AS src_site,
                COALESCE("meta.cric.dst.name", 'MISSING') AS dst_site,
                CASE WHEN "meta.cric.src.asn" IS NULL OR "meta.cric.src.asn" = 0
                     THEN 'MISSING' ELSE CAST("meta.cric.src.asn" AS VARCHAR) END AS src_asn,
                CASE WHEN "meta.cric.dst.asn" IS NULL OR "meta.cric.dst.asn" = 0
                     THEN 'MISSING' ELSE CAST("meta.cric.dst.asn" AS VARCHAR) END AS dst_asn,
                src_L1, src_L2, src_L3, dst_L1, dst_L2, dst_L3,
                "meta.src_port" AS src_port,
                "meta.dst_port" AS dst_port,
                "meta.src_ip"   AS src_ip,
                "meta.dst_ip"   AS dst_ip,
                orientation, orientation_ambiguous,
                CASE WHEN orientation = 'C2S' THEN "meta.dst_port" ELSE "meta.src_port" END AS service_port_num,
                CASE WHEN orientation = 'C2S' THEN "meta.src_port" ELSE "meta.dst_port" END AS client_port_num
            FROM base
        )
        SELECT
            * EXCLUDE (service_port_num, client_port_num),
            service_port_cat(service_port_num) AS service_port,
            port_band(client_port_num)         AS client_port_band,
            {canonical_sql}
        FROM clean
    """)


def sanity_checks(con, output):
    """Quick checks on the written file (same as the last cell of the notebook)."""
    con.execute(f"CREATE OR REPLACE VIEW prep AS SELECT * FROM read_parquet('{output.as_posix()}')")
    print(
        con.execute("SELECT split, COUNT(*) AS n FROM prep GROUP BY split ORDER BY split")
        .df()
        .to_string(index=False)
    )
    print(
        con.execute("""
        SELECT
            SUM(CASE WHEN orientation = 'C2S' AND (server_L2 <> dst_L2 OR client_L2 <> src_L2) THEN 1 ELSE 0 END)
          + SUM(CASE WHEN orientation = 'S2C' AND (server_L2 <> src_L2 OR client_L2 <> dst_L2) THEN 1 ELSE 0 END)
                AS canonical_errors,
            ROUND(100 * AVG(CASE WHEN orientation = 'S2C' THEN 1 ELSE 0 END), 3) AS pct_S2C,
            ROUND(100 * AVG(CAST(orientation_ambiguous AS INTEGER)), 3)         AS pct_ambiguous,
            SUM(CASE WHEN an_duration_s < 0 THEN 1 ELSE 0 END)                  AS negative_durations
        FROM prep
        WHERE split = 'train'
    """)
        .df()
        .to_string(index=False)
    )
    n_cols = len(con.execute("DESCRIBE prep").df())
    print(f"Columns: {n_cols} | size: {output.stat().st_size / 1e9:.2f} GB")


# =============================================================================
# Main
# =============================================================================


def main():
    """Command line: clean the raw flows, assign the splits, fit the service ports on train and write
    flows_prepared.parquet.
    """
    args = parse_args()
    t_start = time.time()
    print(f"Input:  {args.input}\nSplits: {args.splits}\nOutput: {args.output}")
    for f in (args.input, args.splits):
        if not f.exists():
            raise FileNotFoundError(f)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} already exists: use --overwrite to replace it.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    con = db.connect(threads=args.threads, memory_limit=args.memory)
    print("DuckDB", duckdb.__version__)

    print("\n[1/4] Cleaning and splits")
    register_clean(con, args.input, args.splits)

    print("\n[2/4] IP prefixes")
    register_ip_map(con)

    if args.ports_from:
        print(f"\n[3/4] Service ports (frozen, from {args.ports_from})")
        with open(args.ports_from) as f:
            frozen = json.load(f)
        named = define_port_macros(con, frozen["named_service_ports"])
        cutoff = frozen.get("tune_start_epoch")  # cutoff of the training run, kept for reference
    else:
        print("\n[3/4] Service ports (fitted on train, before the tune cutoff)")
        cutoff = db.tune_cutoff(con, "flows_clean")
        print(f"Tune cutoff: {pd.to_datetime(cutoff, unit='s', utc=True)}")
        named = fit_service_ports(con, cutoff)

    print("\n[4/4] Writing flows_prepared")
    register_prepared_view(con)
    t0 = time.time()
    con.execute(
        f"COPY (SELECT * FROM flows_prepared) TO '{args.output.as_posix()}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    print(f"Written {args.output.name} in {time.time() - t0:.0f} s")

    # the choices fitted on train, saved next to the output (same keys as configs/preparation_config.json)
    config_file = args.output.parent / "preparation_config.json"
    with open(config_file, "w") as f:
        json.dump(
            {
                "_note": "Choices fitted on the training flows before the tune cutoff only. prefix_lengths: [IPv4, IPv6] prefix length per level.",
                "N_threshold": N_THRESHOLD,
                "tune_start_epoch": None if cutoff is None else float(cutoff),
                "named_service_ports": named,
                "service_port_ranges": [list(r) for r in SERVICE_PORT_RANGES],
                "linux_ephemeral_range": list(EPHEMERAL_RANGE),
                "prefix_lengths": {k: list(v) for k, v in PREFIX_LENGTHS.items()},
            },
            f,
            indent=2,
        )
    print(f"Written {config_file.name}")

    print("\nChecks")
    sanity_checks(con, args.output)
    print(f"\nDone in {time.time() - t_start:.0f} s.")


if __name__ == "__main__":
    main()
