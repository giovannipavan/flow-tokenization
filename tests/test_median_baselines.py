"""B0 and B1 may only use labels available when validation starts."""

import duckdb
import pytest

from flowtok.models import b0_median, b1_pair_median


@pytest.mark.parametrize("split", ["val", "test"])
def test_medians_exclude_late_labels_before_counting_pairs(tmp_path, split):
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE fp AS
        SELECT id AS flow_id, part AS split, to_timestamp(start_s) AS t_start,
               duration AS an_duration_s, y AS delta_rtt,
               site AS server_site, 'client' AS client_site,
               asn AS server_asn, 'client' AS client_asn
        FROM (VALUES
            ('a', 'train', 10, 10,  1, 'A', 1),
            ('b', 'train', 20, 80,  3, 'A', 1),
            ('c', 'train', 30, 10,  9, 'B', 1),
            ('d', 'train', 90, 11, 99, 'B', 1),
            ('e', 'train', 95, 10, 99, 'A', 1),
            ('f', 'val',  100, 10,  0, 'A', 1),
            ('g', 'val',  101, 10,  0, 'B', 1),
            ('h', 'test', 200, 10,  0, 'C', 2)
        ) AS flows(id, part, start_s, duration, y, site, asn)
    """)

    # The flow ending exactly at 100 counts. Both labels arriving later are excluded.
    b0_median.run(con, {}, split, tmp_path)
    assert con.execute("SELECT DISTINCT pred FROM pred_b0").fetchall() == [(3.0,)]

    cfg = {"identifier": "site", "min_flows": 2}
    b1_pair_median.run(con, cfg, split, tmp_path)
    # A has two eligible flows. B has only one and must fall back to the ASN pair.
    expected = [("f", 2.0, 1), ("g", 3.0, 2)] if split == "val" else [("h", 3.0, 3)]
    assert (
        con.execute("SELECT flow_id, pred, level FROM pred_b1 ORDER BY flow_id").fetchall()
        == expected
    )
