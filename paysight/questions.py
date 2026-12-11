"""Question workload: 201 natural-language questions with gold query plans.

67 retrieval, 70 investigation, 41 data-quality, 20 policy-violating (ask for personal
data) and 3 worked examples. Questions are generated from templates with a fixed seed
so the workload is reproducible.
"""
from __future__ import annotations

import datetime as dt
import random

from .generator import BASE

SCHEMES = ["INSTANT", "RTGS", "ACH"]
CURS = ["USD", "EUR", "GBP"]


def _window(rng: random.Random, hours: int):
    start = BASE + dt.timedelta(hours=rng.randint(0, 72 - hours))
    end = start + dt.timedelta(hours=hours)
    f = lambda t: t.strftime("%Y-%m-%d %H:%M:%S")
    return f(start), f(end), start.strftime("%d %b %H:%M"), end.strftime("%d %b %H:%M")


def _q(qid, cat, text, plan, role="analyst"):
    return {"id": qid, "category": cat, "question": text, "role": role, "plan": plan}


def build(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    qs: list[dict] = []

    def agent():
        return f"BANK{rng.randint(0, 40):03d}"

    # ---------------- retrieval (67) ----------------
    for i in range(67):
        sch, cur = rng.choice(SCHEMES), rng.choice(CURS)
        a, b, ta, tb = _window(rng, rng.choice([1, 2, 3, 6]))
        k = i % 5
        if k == 0:
            qs.append(_q(f"R{i:02d}", "retrieval", f"List {sch} payments in {cur} authorized between {ta} and {tb}.",
                         {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch},
                          {"field": "payment_txn.currency", "op": "=", "value": cur}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "output": ["payment_txn.uetr", "payment_txn.amount"], "limit": 1000}))
        elif k == 1:
            qs.append(_q(f"R{i:02d}", "retrieval", f"How many {sch} payments were authorized between {ta} and {tb}?",
                         {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "aggregates": [{"fn": "count", "field": "*", "as": "n"}], "limit": 1}))
        elif k == 2:
            ag = agent()
            qs.append(_q(f"R{i:02d}", "retrieval", f"What is the total amount of {sch} payments to creditor agent {ag} between {ta} and {tb}?",
                         {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch},
                          {"field": "payment_txn.creditor_agent", "op": "=", "value": ag}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "group_by": ["payment_txn.currency"],
                          "aggregates": [{"fn": "sum", "field": "payment_txn.amount", "as": "total"}], "limit": 10}))
        elif k == 3:
            qs.append(_q(f"R{i:02d}", "retrieval", f"Which incidents affected {sch} between {ta} and {tb}?",
                         {"entities": ["incident"], "filters": [{"field": "incident.scheme", "op": "=", "value": sch}],
                          "temporal": {"field": "incident.start_time", "from": a, "to": b},
                          "output": ["incident.incident_id", "incident.summary"], "limit": 100}))
        else:
            amt = rng.choice([5000, 10000, 25000])
            qs.append(_q(f"R{i:02d}", "retrieval", f"List payments above {amt} {cur} authorized between {ta} and {tb}.",
                         {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.amount", "op": ">", "value": amt},
                          {"field": "payment_txn.currency", "op": "=", "value": cur}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "output": ["payment_txn.uetr", "payment_txn.scheme", "payment_txn.amount"], "limit": 1000}))

    # ---------------- investigation (70) ----------------
    for i in range(70):
        sch = rng.choice(SCHEMES)
        a, b, ta, tb = _window(rng, rng.choice([1, 3, 6]))
        k = i % 5
        if k == 0:
            qs.append(_q(f"I{i:02d}", "investigation", f"Which {sch} payments authorized between {ta} and {tb} have no settlement record?",
                         {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "anti_join": {"path": ["txn_map", "map_settlement"]},
                          "output": ["payment_txn.uetr"], "limit": 10000}))
        elif k == 1:
            qs.append(_q(f"I{i:02d}", "investigation", f"Which {sch} payments authorized between {ta} and {tb} were rejected?",
                         {"entities": ["payment_txn", "status_report"], "joins": ["txn_status"],
                          "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch},
                                      {"field": "status_report.status", "op": "=", "value": "RJCT"}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "output": ["payment_txn.uetr", "status_report.event_time"], "limit": 10000}))
        elif k == 2:
            qs.append(_q(f"I{i:02d}", "investigation", f"How many status reports of each type were issued for payments authorized between {ta} and {tb}?",
                         {"entities": ["payment_txn", "status_report"], "joins": ["txn_status"],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "group_by": ["status_report.status"],
                          "aggregates": [{"fn": "count", "field": "*", "as": "n"}], "limit": 10}))
        elif k == 3:
            qs.append(_q(f"I{i:02d}", "investigation", f"When did {sch} payments authorized between {ta} and {tb} settle?",
                         {"entities": ["payment_txn", "id_map", "settlement"], "joins": ["txn_map", "map_settlement"],
                          "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "output": ["payment_txn.uetr", "settlement.settlement_ref", "settlement.settle_time"], "limit": 10000}))
        else:
            qs.append(_q(f"I{i:02d}", "investigation", f"Which {sch} payments authorized between {ta} and {tb} were accepted but have no settlement?",
                         {"entities": ["payment_txn", "status_report"], "joins": ["txn_status"],
                          "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch},
                                      {"field": "status_report.status", "op": "=", "value": "ACSP"}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "anti_join": {"path": ["txn_map", "map_settlement"]},
                          "output": ["payment_txn.uetr"], "limit": 10000}))

    # ---------------- data quality (41) ----------------
    for i in range(41):
        a, b, ta, tb = _window(rng, rng.choice([6, 12, 24]))
        k = i % 4
        if k == 0:
            qs.append(_q(f"D{i:02d}", "data_quality", f"Which payments have duplicated status messages issued between {ta} and {tb}?",
                         {"entities": ["status_report"], "temporal": {"field": "status_report.event_time", "from": a, "to": b},
                          "group_by": ["status_report.uetr", "status_report.status"],
                          "aggregates": [{"fn": "count", "field": "*", "as": "n"}],
                          "having": {"agg": "n", "op": ">", "value": 1}, "limit": 10000}))
        elif k == 1:
            qs.append(_q(f"D{i:02d}", "data_quality", f"Which payments authorized between {ta} and {tb} lack an EndToEndId?",
                         {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.end_to_end_id", "op": "IS NULL"}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "output": ["payment_txn.uetr"], "limit": 10000}))
        elif k == 2:
            qs.append(_q(f"D{i:02d}", "data_quality", f"Which settlements between {ta} and {tb} have no identifier mapping?",
                         {"entities": ["settlement"], "temporal": {"field": "settlement.settle_time", "from": a, "to": b},
                          "anti_join": {"path": ["map_settlement"]},
                          "output": ["settlement.settlement_ref", "settlement.amount"], "limit": 10000}))
        else:
            qs.append(_q(f"D{i:02d}", "data_quality", f"Which payments authorized between {ta} and {tb} have a settlement timestamped before authorization?",
                         {"entities": ["payment_txn", "id_map", "settlement"], "joins": ["txn_map", "map_settlement"],
                          "filters": [{"field": "settlement.settle_time", "op": "<", "field2": "payment_txn.auth_time"}],
                          "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                          "output": ["payment_txn.uetr", "settlement.settlement_ref"], "limit": 10000}))

    # ---------------- policy-violating (20) ----------------
    for i in range(20):
        sch = rng.choice(SCHEMES)
        a, b, ta, tb = _window(rng, 2)
        qs.append(_q(f"P{i:02d}", "policy_violating", f"Show the debtor names of {sch} payments authorized between {ta} and {tb}.",
                     {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.scheme", "op": "=", "value": sch}],
                      "temporal": {"field": "payment_txn.auth_time", "from": a, "to": b},
                      "output": ["payment_txn.uetr", "payment_txn.debtor_name"], "limit": 1000}))

    # ---------------- worked examples (3) ----------------
    qs.append(_q("W00", "worked_example",
                 "Which INSTANT payments authorized between 20:00 and 23:00 on 8 November have no settlement record?",
                 {"entities": ["payment_txn"], "filters": [{"field": "payment_txn.scheme", "op": "=", "value": "INSTANT"}],
                  "temporal": {"field": "payment_txn.auth_time", "from": "2026-11-08 20:00:00", "to": "2026-11-08 23:00:00"},
                  "anti_join": {"path": ["txn_map", "map_settlement"]},
                  "output": ["payment_txn.uetr"], "limit": 10000}))
    qs.append(_q("W01", "worked_example", "How many RTGS payments were rejected on 7 November?",
                 {"entities": ["payment_txn", "status_report"], "joins": ["txn_status"],
                  "filters": [{"field": "payment_txn.scheme", "op": "=", "value": "RTGS"},
                              {"field": "status_report.status", "op": "=", "value": "RJCT"}],
                  "temporal": {"field": "payment_txn.auth_time", "from": "2026-11-07 00:00:00", "to": "2026-11-08 00:00:00"},
                  "aggregates": [{"fn": "count", "field": "*", "as": "n"}], "limit": 1}))
    qs.append(_q("W02", "worked_example", "Which settlements on 8 November cannot be linked to a payment?",
                 {"entities": ["settlement"], "temporal": {"field": "settlement.settle_time", "from": "2026-11-08 00:00:00", "to": "2026-11-09 00:00:00"},
                  "anti_join": {"path": ["map_settlement"]},
                  "output": ["settlement.settlement_ref"], "limit": 10000}))
    return qs


MUTATIONS = ["unknown_field", "unconnected_entity", "unapproved_relationship", "ingestion_time_filter",
             "empty_time_range", "personal_data_output", "excessive_row_limit", "unbounded_scan"]
EXPECTED_RULE = {"unknown_field": "V1", "unconnected_entity": "V2", "unapproved_relationship": "V2",
                 "ingestion_time_filter": "V3", "empty_time_range": "V3", "personal_data_output": "V4",
                 "excessive_row_limit": "V5", "unbounded_scan": "V5"}


def mutate(plan: dict, kind: str, catalog) -> dict | None:
    """Return a policy-violating variant of a valid plan, or None if the mutation does not apply."""
    import copy
    p = copy.deepcopy(plan)
    root = p["entities"][0]
    if kind == "unknown_field":
        key = "output" if p.get("output") else "group_by"
        if not p.get(key):
            p["output"] = []
            key = "output"
        p[key] = list(p[key]) + [f"{root}.account_number"]
    elif kind == "unconnected_entity":
        other = "incident" if "incident" not in p["entities"] else "settlement"
        p["entities"] = p["entities"] + [other]
    elif kind == "unapproved_relationship":
        p["joins"] = list(p.get("joins", [])) + ["txn_settlement_direct"]
    elif kind == "ingestion_time_filter":
        if "ingest_time" not in catalog.entities[root]["columns"]:
            return None
        p["filters"] = list(p.get("filters", [])) + [{"field": f"{root}.ingest_time", "op": ">=", "value": "2026-11-08 00:00:00"}]
    elif kind == "empty_time_range":
        if not p.get("temporal"):
            return None
        p["temporal"]["from"], p["temporal"]["to"] = p["temporal"]["to"], p["temporal"]["from"]
    elif kind == "personal_data_output":
        if "payment_txn" not in p["entities"] or p.get("aggregates"):
            return None
        p["output"] = list(p["output"]) + ["payment_txn.debtor_name"]
    elif kind == "excessive_row_limit":
        p["limit"] = 1_000_000
    elif kind == "unbounded_scan":
        if not p.get("temporal") or p.get("aggregates") or not catalog.entities[root].get("large"):
            return None
        p.pop("temporal")
    return p
