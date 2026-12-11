"""Issue #27: with two service ports the server is the lower port in both directions, and the
orientation is marked ambiguous; with one service port nothing changes."""

import duckdb

from flowtok import build_prepared as bp


def evaluate(dst, src, named=(443, 1094)):
    con = duckdb.connect()
    bp.define_port_macros(con, list(named))
    query = f"SELECT {bp.orientation_sql(dst, src)}, {bp.ambiguous_sql(dst, src)}"
    return con.execute(query).fetchone()


def test_two_service_ports_same_server_in_both_directions():
    assert evaluate(dst=1094, src=443) == ("S2C", True)  # 443 -> 1094: server is 443
    assert evaluate(dst=443, src=1094) == ("C2S", True)  # reversed: server is still 443


def test_one_service_port_is_certain():
    assert evaluate(dst=443, src=50000) == ("C2S", False)
    assert evaluate(dst=50000, src=443) == ("S2C", False)


def test_no_service_port_same_side_is_ambiguous():
    assert evaluate(dst=40000, src=50000)[1] is True
