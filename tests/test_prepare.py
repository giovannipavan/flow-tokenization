"""Issue #16: service ports (build_prepared) and vocabularies (prepare) are fitted only on
training flows before the tune cutoff, so adding tune flows must not change them."""

import duckdb

from flowtok import build_prepared, prepare

CUTOFF = 1_000_000  # fixed tune cutoff (epoch seconds)
N_MIN = 3  # small frequency threshold: a few rows are enough

# (seconds, server port, application). Before the cutoff: port 443 three times, 5000 once.
BEFORE = [(10, 443, "xrootd")] * 3 + [(20, 5000, "http")]
# In tune, port 5000 becomes common: it would cross the threshold if tune were counted.
TUNE = [(CUTOFF + 10, 5000, "http")] * 5


def make_con(rows):
    """In-memory DuckDB with a fake `flows_clean` (also visible as `fp`), all in train."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("""
        CREATE TABLE flows_clean (t_start TIMESTAMPTZ, split VARCHAR,
            "meta.dst_port" INTEGER, "meta.src_port" INTEGER, application VARCHAR)
    """)
    con.executemany("INSERT INTO flows_clean VALUES (to_timestamp(?), 'train', ?, 50000, ?)", rows)
    con.execute("CREATE VIEW fp AS SELECT * FROM flows_clean")
    return con


def test_service_ports_ignore_tune_flows():
    con_train, con_all = make_con(BEFORE), make_con(BEFORE + TUNE)
    named_train = build_prepared.fit_service_ports(con_train, CUTOFF, n_min=N_MIN)
    named_all = build_prepared.fit_service_ports(con_all, CUTOFF, n_min=N_MIN)
    assert named_train == named_all == [443]
    for con in (con_train, con_all):  # the earlier flow on port 5000 keeps its encoding
        assert con.execute("SELECT service_port_cat(5000)").fetchone()[0] == "REGISTERED"


def test_vocabularies_ignore_tune_flows():
    columns = {"application": ["application"]}
    fitted = [
        prepare.build_vocabularies(make_con(rows), CUTOFF, n_min=N_MIN, vocab_columns=columns)
        for rows in (BEFORE, BEFORE + TUNE)
    ]
    assert fitted[0] == fitted[1]
    assert fitted[0][0] == {"application": {"xrootd": 4}}  # "http": 1 flow before the cutoff


def test_source_ports_ignore_tune_flows():
    """Same check on the source-port side: in tune, port 5000 appears as the source port."""
    con = make_con(BEFORE)
    con.executemany(
        "INSERT INTO flows_clean VALUES (to_timestamp(?), 'train', 50000, ?, 'http')",
        [(CUTOFF + 10, 5000)] * 5,
    )
    assert build_prepared.fit_service_ports(con, CUTOFF, n_min=N_MIN) == [443]


def test_frozen_ports_give_the_same_encoding():
    """New flows prepared with the frozen port list are encoded as in the training run."""
    con_fit = make_con(BEFORE)
    named = build_prepared.fit_service_ports(con_fit, CUTOFF, n_min=N_MIN)
    con_new = make_con(TUNE)  # new flows only: port 5000 is common here
    build_prepared.define_port_macros(con_new, named)
    for port in (443, 5000):
        query = f"SELECT service_port_cat({port})"
        assert con_new.execute(query).fetchone() == con_fit.execute(query).fetchone()


def test_labels_must_be_known_before_their_use():
    """#26: train flows must end before tune starts, tune flows before validation starts."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute(
        "CREATE TABLE fp (flow_id VARCHAR, t_start TIMESTAMPTZ, split VARCHAR, an_duration_s DOUBLE)"
    )
    rows = [
        ("a", 100, "train", 50),  # ends at 150, before tune (1000): kept
        ("b", 900, "train", 200),  # still running when tune starts: left out
        ("c", 1500, "train", 100),  # tune flow, ends before validation (2000): kept
        ("d", 1900, "train", 300),  # tune flow still running when validation starts: left out
        ("e", 2000, "val", 999),  # validation: always kept
    ]
    con.executemany("INSERT INTO fp VALUES (?, to_timestamp(?), ?, ?)", rows)
    conditions, info = prepare.split_conditions(con, 1000)

    def ids(name):
        query = f"SELECT f.flow_id FROM fp AS f WHERE {conditions[name]}"
        return sorted(r[0] for r in con.execute(query).fetchall())

    assert ids("train_full_enc") == ids("train_enc") == ["a"]
    assert ids("tune_enc") == ["c"]
    assert ids("val_enc") == ["e"]
    assert (info["n_train_label_late"], info["n_tune_label_late"]) == (1, 1)
