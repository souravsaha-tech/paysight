"""Algorithm 1: evidence-based classification of unmatched payments.

The classification is deterministic and runs as one set-oriented SQL query.
A row-by-row Python reference implementation is provided for verification.

  1: C <- orphan settlements (no identifier mapping) matching p on amount, currency,
     creditor agent and time window
  2: u <- |C| = 1 and C matches no other payment          (unique match)
  3: if RJCT in S(p) and u                -> Unresolved         (conflicting evidence)
  4: if RJCT in S(p)                      -> BusinessException  (authoritative rejection)
  5: if u                                 -> DataQualityDefect
  6: if |C| >= 1                          -> Unresolved         (ambiguous match)
  7: if ACSC in S(p)                      -> DelayedIngestion   (settled upstream)
  8: if W_s < t_a + D_p                   -> DelayedIngestion   (settlement source not yet complete)
  9: if ACSP in S(p)                      -> BusinessException  (source complete, still missing)
 10: otherwise                            -> Unresolved

The watermark W_s is a conservative empirical estimate of source completeness, not a guarantee.
The earlier ordering, which matched orphans before checking RJCT, is kept as
order="match_first" for the ablation.
"""
from __future__ import annotations

import datetime as dt

from .generator import BASE

BE, DI, DQ, UN = "BusinessException", "DelayedIngestion", "DataQualityDefect", "Unresolved"
WINDOWS_SQL = "(VALUES ('INSTANT', 300), ('RTGS', 7200), ('ACH', 86400)) AS w(scheme, window_s)"


def snapshot_ts(snapshot_s: float) -> str:
    return (BASE + dt.timedelta(seconds=snapshot_s)).isoformat(sep=" ")


def watermark(con, snapshot: str) -> str:
    """Most recent settlement event time seen, minus the p99 ingestion lag over the past 24 hours."""
    row = con.execute(f"""
        SELECT max(settle_time) - to_microseconds(CAST(quantile_cont(
                   epoch_us(ingest_time) - epoch_us(settle_time), 0.99)
                   FILTER (WHERE ingest_time > CAST(? AS TIMESTAMP) - INTERVAL 24 HOUR) AS BIGINT))
        FROM settlement""", [snapshot]).fetchone()
    return str(row[0])


def unmatched_sql() -> str:
    return f"""
      SELECT p.uetr, p.amount, p.currency, p.creditor_agent, p.auth_time, w.window_s,
             p.auth_time + to_seconds(w.window_s) AS window_end
      FROM payment_txn p JOIN {WINDOWS_SQL} ON p.scheme = w.scheme
      WHERE p.auth_time + to_seconds(w.window_s) <= CAST($snap AS TIMESTAMP)
        AND NOT EXISTS (SELECT 1 FROM id_map m JOIN settlement s ON m.settlement_ref = s.settlement_ref
                        WHERE m.uetr = p.uetr)"""


def classify(con, snapshot: str, *, use_watermark=True, use_status=True, use_secondary=True,
             order: str = "conflict") -> dict:
    """Return {uetr: (class, evidence)} for every unmatched payment.

    order: "match_first" (secondary match before status), "status_first" (an authoritative
    RJCT is checked before matching) or "conflict" (as status_first, but an RJCT that also
    has a unique orphan match is deferred as conflicting evidence).
    """
    wm = watermark(con, snapshot)
    line1 = (f"""WHEN c.n_cand = 1 AND c.n_rev = 1 THEN '{DQ}'
                 WHEN c.n_cand >= 1 THEN '{UN}'""" if use_secondary else "")
    rj = f"WHEN st.rj THEN '{BE}'" if use_status else ""
    if use_status and use_secondary and order == "conflict":
        rj = f"WHEN st.rj AND c.n_cand = 1 AND c.n_rev = 1 THEN '{UN}' " + rj
    status = (f"WHEN st.sc THEN '{DI}'" if use_status else "")
    if order == "match_first":
        line1, status = line1, rj + " " + status
    else:
        line1, status = rj + " " + line1, status
    line4 = f"WHEN CAST($wm AS TIMESTAMP) < u.window_end THEN '{DI}'" if use_watermark else ""
    line5 = f"WHEN st.sp THEN '{BE}'" if use_status else ""
    final = f"'{UN}'" if use_status else f"'{BE}'"   # without status evidence, a closed source means failure
    q = f"""
    WITH u AS ({unmatched_sql()}),
    st AS (SELECT uetr, bool_or(status = 'RJCT') AS rj, bool_or(status = 'ACSC') AS sc,
                  bool_or(status = 'ACSP') AS sp
           FROM status_report WHERE uetr IN (SELECT uetr FROM u) GROUP BY uetr),
    orphan AS (SELECT * FROM settlement s
               WHERE NOT EXISTS (SELECT 1 FROM id_map m WHERE m.settlement_ref = s.settlement_ref)),
    cand AS (SELECT u.uetr, o.settlement_ref FROM u JOIN orphan o
               ON o.amount = u.amount AND o.currency = u.currency AND o.creditor_agent = u.creditor_agent
              AND o.settle_time BETWEEN u.auth_time - INTERVAL 60 SECOND AND u.window_end),
    rev AS (SELECT settlement_ref, count(*) AS n_rev FROM cand GROUP BY settlement_ref),
    c AS (SELECT cand.uetr, count(*) AS n_cand, max(rev.n_rev) AS n_rev, min(cand.settlement_ref) AS ref
          FROM cand JOIN rev USING (settlement_ref) GROUP BY cand.uetr)
    SELECT u.uetr,
           CASE {line1} {status} {line4} {line5} ELSE {final} END AS cls,
           coalesce(c.n_cand, 0) AS n_cand, c.ref
    FROM u LEFT JOIN st USING (uetr) LEFT JOIN c USING (uetr)"""
    q = q.replace("$snap", "?").replace("$wm", "?")
    params = [snapshot] + ([wm] if use_watermark else [])
    rows = con.execute(q, params).fetchall()
    return {r[0]: (r[1], {"candidates": r[2], "orphan": r[3]}) for r in rows}, wm


def classify_reference(con, snapshot: str) -> dict:
    """Row-by-row Python implementation of Algorithm 1 (used to verify the SQL version)."""
    wm = dt.datetime.fromisoformat(watermark(con, snapshot))
    unmatched = con.execute(unmatched_sql().replace("$snap", "?"), [snapshot]).fetchall()
    statuses: dict = {}
    for uetr, s in con.execute("SELECT uetr, status FROM status_report").fetchall():
        statuses.setdefault(uetr, set()).add(s)
    orphans = con.execute("""SELECT settlement_ref, amount, currency, creditor_agent, settle_time FROM settlement s
                             WHERE NOT EXISTS (SELECT 1 FROM id_map m WHERE m.settlement_ref = s.settlement_ref)""").fetchall()
    by_key: dict = {}
    for o in orphans:
        by_key.setdefault((o[1], o[2], o[3]), []).append(o)
    cand = {}
    for p in unmatched:
        lo, hi = p[4] - dt.timedelta(seconds=60), p[6]
        cand[p[0]] = [o[0] for o in by_key.get((p[1], p[2], p[3]), []) if lo <= o[4] <= hi]
    rev: dict = {}
    for u, refs in cand.items():
        for r in refs:
            rev[r] = rev.get(r, 0) + 1
    out = {}
    for p in unmatched:
        u, s = p[0], statuses.get(p[0], set())
        c = cand[u]
        unique = len(c) == 1 and rev[c[0]] == 1
        if "RJCT" in s and unique:
            out[u] = UN
        elif "RJCT" in s:
            out[u] = BE
        elif unique:
            out[u] = DQ
        elif c:
            out[u] = UN
        elif "ACSC" in s:
            out[u] = DI
        elif wm < p[6]:
            out[u] = DI
        elif "ACSP" in s:
            out[u] = BE
        else:
            out[u] = UN
    return out


def baseline(con, snapshot: str, grace_s: float = 0.0) -> dict:
    """Naive rule (grace 0) or grace-period rule: report every old-enough unmatched payment as a failure."""
    rows = con.execute(f"WITH u AS ({unmatched_sql().replace('$snap', '?')}) SELECT uetr, window_end FROM u",
                       [snapshot]).fetchall()
    snap = dt.datetime.fromisoformat(snapshot)
    g = dt.timedelta(seconds=grace_s)
    return {u: ((BE if end + g <= snap else UN), {}) for u, end in rows}
