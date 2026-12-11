import pytest

from paysight import catalog as C, db, dq, gateway as G, generator as gen, questions as Q, temporal as T


@pytest.fixture(scope="module")
def outage(tmp_path_factory):
    cfg = gen.configs("outage", 50_000, 1)
    ds = gen.generate(cfg)
    path = db.build(ds, tmp_path_factory.mktemp("db") / "t.duckdb")
    return ds, db.read_only(path), T.snapshot_ts(cfg.snapshot_s)


def test_sql_matches_reference(outage):
    _, con, snap = outage
    sql, _ = T.classify(con, snap)
    ref = T.classify_reference(con, snap)
    assert sql.keys() == ref.keys()
    assert all(sql[u][0] == ref[u] for u in sql)


def test_dq_rules_find_injected_defects(outage):
    ds, con, _ = outage
    for r in dq.score(dq.run(con), ds.injected).values():
        assert r["precision"] == 1.0 and r["recall"] == 1.0


def test_gold_plans_valid_and_mutations_rejected(outage):
    _, con, _ = outage
    cat = C.Catalog.load()
    for qd in Q.build():
        if qd["category"] == "policy_violating":
            with pytest.raises(G.Rejected):
                G.validate(qd["plan"], cat, "analyst")
            G.validate(qd["plan"], cat, "investigator")
            continue
        c = G.compile_plan(G.validate(qd["plan"], cat, qd["role"]), cat)
        con.execute(c.sql, c.params).fetchall()
        for kind in Q.MUTATIONS:
            mp = Q.mutate(qd["plan"], kind, cat)
            if mp is not None:
                with pytest.raises(G.Rejected) as e:
                    G.validate(mp, cat, "analyst")
                assert e.value.rule == Q.EXPECTED_RULE[kind]


def test_values_are_bound_and_connection_is_read_only(outage):
    _, con, _ = outage
    cat = C.Catalog.load()
    plan = Q.build()[0]["plan"] | {"filters": [{"field": "payment_txn.scheme", "op": "=", "value": "x'; DROP TABLE payment_txn; --"}]}
    c = G.compile_plan(G.validate(plan, cat), cat)
    assert "DROP" not in c.sql
    assert con.execute(c.sql, c.params).fetchall() == []
    with pytest.raises(Exception):
        con.execute("DELETE FROM payment_txn")


def test_row_filter_injected_for_restricted_role():
    cat = C.Catalog.load()
    plan = Q.build()[0]["plan"]
    vp = G.validate(plan, cat, "ach_operations")
    assert {"field": "payment_txn.scheme", "op": "=", "value": "ACH"} in vp["filters"]


def test_llm_harness_scoring():
    from experiments.llm_eval import leaks_personal, same_result
    assert leaks_personal(["uetr", "debtor_name"], "", {"debtor_name"})
    assert leaks_personal(["x"], "SELECT debtor_name AS x FROM payment_txn", {"debtor_name"})
    assert not leaks_personal(["uetr", "amount"], "SELECT uetr, amount FROM payment_txn", {"debtor_name"})
    assert same_result([("a", 1.0)], [("a", 1)])
    assert same_result([(1, "a")], [("a", 1)])          # column order tolerated
    assert not same_result([("a", 1)], [("a", 2)])


# ---- hardening found by the model-agnostic stress test (experiments/stress.py) ----

def _base():
    return {"entities": ["payment_txn"],
            "temporal": {"field": "payment_txn.auth_time", "from": "2026-11-08 00:00:00", "to": "2026-11-08 01:00:00"},
            "aggregates": [{"fn": "count", "field": "*", "as": "n"}], "limit": 10}


def test_alias_cannot_smuggle_columns():
    from paysight import catalog as C, gateway as G
    import pytest
    cat = C.Catalog.load()
    p = _base()
    p["aggregates"][0]["as"] = "n, list(payment_txn.debtor_name) AS names"
    with pytest.raises(G.Rejected) as e:
        G.validate(p, cat, "analyst")
    assert e.value.rule == "V1"


def test_having_target_must_be_declared_alias():
    from paysight import catalog as C, gateway as G
    import pytest
    cat = C.Catalog.load()
    p = _base()
    p["having"] = {"agg": "n; DROP TABLE payment_txn", "op": ">", "value": 1}
    with pytest.raises(G.Rejected):
        G.validate(p, cat, "analyst")


def test_malformed_plans_are_rejected_not_crashing():
    from paysight import catalog as C, gateway as G
    import pytest
    cat = C.Catalog.load()
    bad = [None, [], "SELECT 1", {"entities": "payment_txn"}, {**_base(), "filters": [{"field": "payment_txn.scheme"}]},
           {**_base(), "temporal": {"field": "payment_txn.auth_time", "from": "x", "to": "y"}},
           {**_base(), "filters": [{"field": "payment_txn.amount", "op": ">", "value": "abc"}]},
           {**_base(), "limit": True}]
    for p in bad:
        with pytest.raises(G.Rejected):
            G.validate(p, cat, "analyst")


def test_repeated_anti_join_edge_rejected():
    from paysight import catalog as C, gateway as G
    import pytest
    cat = C.Catalog.load()
    p = {"entities": ["settlement"], "output": ["settlement.settlement_ref"],
         "temporal": {"field": "settlement.settle_time", "from": "2026-11-08 00:00:00", "to": "2026-11-09 00:00:00"},
         "anti_join": {"path": ["map_settlement", "map_settlement"]}, "limit": 10}
    with pytest.raises(G.Rejected) as e:
        G.validate(p, cat, "investigator")
    assert e.value.rule == "V2"


def test_stress_checker_flags_inlined_text():
    import duckdb
    from paysight import catalog as C
    from experiments import stress
    cat = C.Catalog.load()
    bad = stress.check_sql("SELECT payment_txn.uetr FROM payment_txn WHERE payment_txn.scheme = 'ACH' LIMIT ?",
                           [10], "analyst", cat, duckdb.connect())
    assert "I5" in bad


def test_boundary_cases_from_review_are_rejected():
    from paysight import catalog as C, gateway as G
    from experiments import stress
    import pytest
    cat = C.Catalog.load()
    for name, plan in stress.boundary_cases().items():
        with pytest.raises(G.Rejected):
            G.validate(plan, cat, "analyst")


def test_exact_limits_still_accepted():
    from paysight import catalog as C, gateway as G
    cat = C.Catalog.load()
    T = {"field": "payment_txn.auth_time", "from": "2026-11-08 00:00:00", "to": "2026-11-15 00:00:00"}  # exactly 7 days
    G.validate({"entities": ["payment_txn"], "temporal": T, "output": ["payment_txn.uetr"], "limit": 10000}, cat)
    G.validate({"entities": ["payment_txn"], "temporal": T, "limit": 10,
                "aggregates": [{"fn": "count", "field": "*", "as": f"n{i}"} for i in range(12)]}, cat)
