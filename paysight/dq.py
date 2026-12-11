"""Declarative data-quality rules (unit-test-like constraints, in the spirit of Deequ)."""
from __future__ import annotations

RULES = {
    "duplicate_status": """SELECT uetr FROM status_report GROUP BY uetr, status HAVING count(*) > 1""",
    "missing_end_to_end_id": """SELECT uetr FROM payment_txn WHERE end_to_end_id IS NULL""",
    "settlement_before_authorization": """
        SELECT s.settlement_ref FROM payment_txn p
        JOIN id_map m ON p.uetr = m.uetr JOIN settlement s ON m.settlement_ref = s.settlement_ref
        WHERE s.settle_time < p.auth_time""",
    "rejection_after_settlement": """
        SELECT a.uetr FROM status_report a JOIN status_report r ON a.uetr = r.uetr
        WHERE a.status = 'ACSC' AND r.status = 'RJCT' AND r.event_time > a.event_time""",
    "settlement_without_mapping": """
        SELECT s.settlement_ref FROM settlement s
        WHERE NOT EXISTS (SELECT 1 FROM id_map m WHERE m.settlement_ref = s.settlement_ref)""",
}

INJECTED_KEY = {
    "duplicate_status": "dup_status",
    "missing_end_to_end_id": "missing_e2e",
    "settlement_before_authorization": "settle_before_auth",
    "rejection_after_settlement": "reject_after_settle",
    "settlement_without_mapping": "orphan_settlement",
}


def run(con) -> dict[str, set]:
    return {name: {r[0] for r in con.execute(sql).fetchall()} for name, sql in RULES.items()}


def score(found: dict[str, set], injected: dict[str, set]) -> dict:
    out = {}
    for name, hits in found.items():
        truth = injected[INJECTED_KEY[name]]
        tp = len(hits & truth)
        out[name] = {"flagged": len(hits), "injected": len(truth),
                     "precision": tp / len(hits) if hits else 1.0,
                     "recall": tp / len(truth) if truth else 1.0}
    return out
