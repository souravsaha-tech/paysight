"""Synthetic ISO 20022-style payment chain generator.

Produces linked payment, pacs.002-style status, settlement and identifier-registry
records for three schemes, then applies per-record ingestion lag and an optional
ingestion stall so that only records ingested before the snapshot are visible.
Ground-truth labels are returned separately and are never written to the
database the gateway queries.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import datetime as dt

import numpy as np
import pyarrow as pa

BASE = dt.datetime(2026, 11, 6, 0, 0, 0)
HOUR = 3600.0

SCHEMES = np.array(["INSTANT", "RTGS", "ACH"])
SCHEME_SHARE = np.array([0.50, 0.20, 0.30])
WINDOW_S = np.array([5 * 60.0, 2 * HOUR, 24 * HOUR])  # expected settlement window D_p
CURRENCIES = np.array(["USD", "EUR", "GBP"])
CURRENCY_SHARE = np.array([0.80, 0.15, 0.05])
N_AGENTS = 200

# ground-truth classes for unmatched payments
BE, DI, DQ = "BusinessException", "DelayedIngestion", "DataQualityDefect"


@dataclass(frozen=True)
class Config:
    n_payments: int = 1_000_000
    seed: int = 1
    horizon_h: float = 72.0
    p_reject: float = 0.02            # rejected (RJCT)
    p_never_settle: float = 0.005     # accepted (ACSP) but never settled
    p_status_lost: float = 0.01       # all status reports of the payment lost
    p_straggler: float = 0.0005       # settlement arrives 6-48 h late
    p_map_missing: float = 0.003      # settlement without identifier mapping
    p_missing_e2e: float = 0.001      # DQ: missing EndToEndId
    p_dup_status: float = 0.002       # DQ: duplicated status message
    p_settle_before_auth: float = 0.001  # DQ: settlement timestamp before authorization
    p_reject_after_settle: float = 0.0015  # DQ: RJCT after ACSC
    lag_median_s: float = 30.0
    lag_sigma: float = 1.0            # log-normal shape of ingestion lag
    outage_h: float = 0.0             # settlement-ingestion stall ending at the snapshot
    round_amount_share: float = 0.2   # share of payments with round amounts (creates match ambiguity)
    acsc_schemes: tuple = ("INSTANT", "RTGS", "ACH")  # schemes whose settlement is confirmed by an ACSC status report

    @property
    def snapshot_s(self) -> float:
        return self.horizon_h * HOUR


@dataclass
class Dataset:
    cfg: Config
    tables: dict = field(default_factory=dict)   # visible tables (pyarrow)
    truth: dict = field(default_factory=dict)    # ground truth arrays, never loaded into the DB
    injected: dict = field(default_factory=dict) # injected DQ defects, for scoring the rules


def _ts(seconds: np.ndarray) -> pa.Array:
    us = (np.asarray(seconds) * 1e6).astype("int64") + int(BASE.replace(tzinfo=dt.timezone.utc).timestamp() * 1e6)
    return pa.array(us, type=pa.timestamp("us"))


def _lag(rng, n, cfg) -> np.ndarray:
    return rng.lognormal(np.log(cfg.lag_median_s), cfg.lag_sigma, n)


def _visible_after_stall(ingest: np.ndarray, cfg: Config) -> np.ndarray:
    """Settlement-source stall: records due during the stall are only ingested after it."""
    if cfg.outage_h <= 0:
        return ingest
    start = cfg.snapshot_s - cfg.outage_h * HOUR
    out = ingest.copy()
    stalled = (ingest >= start) & (ingest <= cfg.snapshot_s)
    out[stalled] = cfg.snapshot_s + 1.0
    return out


def generate(cfg: Config) -> Dataset:
    rng = np.random.default_rng([773421, cfg.seed, cfg.n_payments])
    n = cfg.n_payments
    snap = cfg.snapshot_s

    # ---- payments -------------------------------------------------------
    scheme_idx = rng.choice(3, n, p=SCHEME_SHARE)
    window = WINDOW_S[scheme_idx]
    t_auth = np.sort(rng.uniform(0, snap, n))
    rng.shuffle(t_auth)  # keep independence from index
    uetr = np.char.add("U", np.char.zfill(np.arange(n).astype(str), 9))
    e2e = np.char.add("E2E", np.char.zfill(np.arange(n).astype(str), 9)).astype(object)
    amount = np.round(rng.lognormal(6.0, 1.5, n), 2)
    is_round = rng.random(n) < cfg.round_amount_share
    amount[is_round] = rng.choice([50, 100, 250, 500, 1000, 2500, 5000, 10000], is_round.sum())
    currency = CURRENCIES[rng.choice(3, n, p=CURRENCY_SHARE)]
    agent_w = 1.0 / np.arange(1, N_AGENTS + 1)
    agent = np.char.add("BANK", np.char.zfill(rng.choice(N_AGENTS, n, p=agent_w / agent_w.sum()).astype(str), 3))
    debtor = np.char.add("Debtor ", np.char.zfill(rng.integers(0, 50_000, n).astype(str), 5))
    txn_ingest = t_auth + _lag(rng, n, cfg)

    # ---- outcome ----------------------------------------------------------
    u = rng.random(n)
    rejected = u < cfg.p_reject
    never_settle = (u >= cfg.p_reject) & (u < cfg.p_reject + cfg.p_never_settle)
    settled = ~(rejected | never_settle)

    # ---- settlements (one per settled payment) ----------------------------
    s_idx = np.flatnonzero(settled)
    m = s_idx.size
    settle_t = t_auth[s_idx] + rng.uniform(0.05, 0.90, m) * window[s_idx]
    sba = rng.random(m) < cfg.p_settle_before_auth
    settle_t[sba] = t_auth[s_idx][sba] - rng.uniform(1, 60, sba.sum())
    straggler = rng.random(m) < cfg.p_straggler
    s_lag = _lag(rng, m, cfg)
    s_lag[straggler] = rng.uniform(6 * HOUR, 48 * HOUR, straggler.sum())
    s_ingest = _visible_after_stall(settle_t + s_lag, cfg)
    settlement_ref = np.char.add("S", np.char.zfill(np.arange(m).astype(str), 9))
    map_missing = rng.random(m) < cfg.p_map_missing
    s_vis = s_ingest <= snap

    # ---- status reports (independent source, not stalled) -----------------
    lost = rng.random(n) < cfg.p_status_lost
    st_rows = []  # (payment index, status, event time)
    acc = np.flatnonzero(~rejected & ~lost)
    st_rows.append((acc, "ACSP", t_auth[acc] + rng.uniform(0.2, 2.0, acc.size)))
    rj = np.flatnonzero(rejected & ~lost)
    st_rows.append((rj, "RJCT", t_auth[rj] + rng.uniform(0.2, 2.0, rj.size)))
    acsc_ok = np.isin(SCHEMES[scheme_idx[s_idx]], np.array(cfg.acsc_schemes))
    sc_mask = ~lost[s_idx] & acsc_ok
    st_rows.append((s_idx[sc_mask], "ACSC", settle_t[sc_mask] + rng.uniform(0.0, 1.0, sc_mask.sum())))
    # DQ: duplicated status message (copy of ACSP)
    dup = acc[rng.random(acc.size) < cfg.p_dup_status]
    st_rows.append((dup, "ACSP", t_auth[dup] + rng.uniform(0.2, 2.0, dup.size)))
    # DQ: rejection after settlement
    ras = s_idx[sc_mask][rng.random(sc_mask.sum()) < cfg.p_reject_after_settle]
    st_rows.append((ras, "RJCT", t_auth[ras] + window[ras] * 1.0 + rng.uniform(1, 600, ras.size)))
    kinds = ["acsp", "rjct", "acsc", "dup", "ras"]
    st_kind = np.concatenate([np.full(r[0].size, k) for r, k in zip(st_rows, kinds)])
    st_p = np.concatenate([r[0] for r in st_rows])
    st_status = np.concatenate([np.full(r[0].size, r[1]) for r in st_rows])
    st_t = np.concatenate([r[2] for r in st_rows])
    st_ingest = st_t + _lag(rng, st_p.size, cfg)
    st_vis = st_ingest <= snap

    # DQ: missing EndToEndId
    missing_e2e = rng.random(n) < cfg.p_missing_e2e
    e2e[missing_e2e] = None

    # ---- visible tables -----------------------------------------------------
    t_vis = txn_ingest <= snap
    ds = Dataset(cfg)
    ds.tables["payment_txn"] = pa.table({
        "uetr": uetr[t_vis], "end_to_end_id": pa.array(e2e[t_vis], type=pa.string()),
        "scheme": SCHEMES[scheme_idx][t_vis], "amount": amount[t_vis], "currency": currency[t_vis],
        "creditor_agent": agent[t_vis], "debtor_name": debtor[t_vis],
        "auth_time": _ts(t_auth[t_vis]), "ingest_time": _ts(txn_ingest[t_vis]),
    })
    ds.tables["status_report"] = pa.table({
        "uetr": uetr[st_p][st_vis], "status": st_status[st_vis],
        "event_time": _ts(st_t[st_vis]), "ingest_time": _ts(st_ingest[st_vis]),
    })
    sv = np.flatnonzero(s_vis)
    ds.tables["settlement"] = pa.table({
        "settlement_ref": settlement_ref[sv], "amount": amount[s_idx][sv], "currency": currency[s_idx][sv],
        "creditor_agent": agent[s_idx][sv], "settle_time": _ts(settle_t[sv]), "ingest_time": _ts(s_ingest[sv]),
    })
    mv = np.flatnonzero(s_vis & ~map_missing)  # mapping record travels with the settlement record
    ds.tables["id_map"] = pa.table({
        "uetr": uetr[s_idx][mv], "settlement_ref": settlement_ref[mv], "ingest_time": _ts(s_ingest[mv]),
    })
    k = 60
    inc_start = rng.uniform(0, snap - 2 * HOUR, k)
    ds.tables["incident"] = pa.table({
        "incident_id": np.char.add("INC", np.char.zfill(np.arange(k).astype(str), 4)),
        "scheme": SCHEMES[rng.choice(3, k)],
        "start_time": _ts(inc_start), "end_time": _ts(inc_start + rng.uniform(600, 4 * HOUR, k)),
        "summary": np.array(["Synthetic incident " + str(i) for i in range(k)]),
    })

    # ---- ground truth for every payment ------------------------------------
    pay_settle_vis = np.zeros(n, bool)
    pay_settle_vis[s_idx] = s_vis
    pay_map_missing = np.zeros(n, bool)
    pay_map_missing[s_idx] = map_missing
    ds.truth = {
        "uetr": uetr, "t_auth": t_auth, "window": window, "rejected": rejected,
        "never_settle": never_settle, "settled": settled, "map_missing": pay_map_missing,
        "settle_visible": pay_settle_vis, "txn_visible": t_vis, "status_lost": lost,
    }
    ds.injected = {
        "missing_e2e": set(uetr[missing_e2e & t_vis]),
        "dup_status": _both_visible(uetr, st_p, st_kind, st_vis, "dup", "acsp"),
        "settle_before_auth": set(settlement_ref[sba & s_vis & ~map_missing & t_vis[s_idx]]),
        "reject_after_settle": _both_visible(uetr, st_p, st_kind, st_vis, "ras", "acsc"),
        "orphan_settlement": set(settlement_ref[s_vis & map_missing]),
    }
    return ds


def _both_visible(uetr, st_p, st_kind, st_vis, kind_a, kind_b) -> set:
    a = set(st_p[(st_kind == kind_a) & st_vis])
    b = set(st_p[(st_kind == kind_b) & st_vis])
    return set(uetr[np.fromiter(a & b, dtype=np.int64)]) if a & b else set()


def ground_truth_class(ds: Dataset) -> dict:
    """True class of each payment that is unmatched at the snapshot (window closed, no visible settlement link)."""
    t = ds.truth
    closed = t["t_auth"] + t["window"] <= ds.cfg.snapshot_s
    linked = t["settled"] & t["settle_visible"] & ~t["map_missing"]
    unmatched = closed & ~linked & t["txn_visible"]
    cls = np.where(t["rejected"] | t["never_settle"], BE, np.where(t["map_missing"], DQ, DI))
    return dict(zip(t["uetr"][unmatched], cls[unmatched]))


def configs(scenario: str, n: int, seed: int, **kw) -> Config:
    base = Config(n_payments=n, seed=seed)
    if scenario == "healthy":
        return replace(base, **kw)
    if scenario == "outage":
        return replace(base, outage_h=3.0, **kw)
    raise ValueError(scenario)
