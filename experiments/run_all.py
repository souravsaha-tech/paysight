"""Reproduce every result in the paper.

    python -m experiments.run_all all            # everything (about 15-25 min on 2 vCPUs)
    python -m experiments.run_all classification # Tables III and IV
    python -m experiments.run_all sensitivity
    python -m experiments.run_all gateway        # validation, mutations, policy, timing
    python -m experiments.run_all planner_agnostic  # compound errors + stochastic adversarial planner
    python -m experiments.run_all scalability    # Table VI
    python -m experiments.run_all equivalence    # SQL vs. Python reference of Algorithm 1
    python -m experiments.run_all dq             # data-quality rules

Results are written as JSON to results/.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

import duckdb
import numpy as np

from paysight import catalog as C, db, dq, gateway as G, generator as gen, metrics, questions as Q, temporal as T

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
TMP = Path(os.environ.get("PAYSIGHT_TMP", tempfile.gettempdir()))
SEEDS = [1, 2, 3]


def save(name: str, obj) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))
    print(f"  wrote results/{name}.json")


def prepare(cfg: gen.Config, tag: str):
    ds = gen.generate(cfg)
    path = db.build(ds, TMP / f"paysight_{tag}.duckdb")
    return ds, path


def _brief(r: dict) -> dict:
    keep = {k: r[k] for k in ("unmatched", "macro_f1", "false_exceptions", "missed_exceptions", "abstentions",
                              "true_not_exception", "true_mapping_defects", "true_in_transit")}
    keep["per_class"] = {c: r[c] for c in metrics.CLASSES}
    return keep


def classification(n: int = 1_000_000) -> dict:
    print("classification")
    runs = {}
    for scen in ["healthy", "outage"]:
        for seed in SEEDS:
            cfg = gen.configs(scen, n, seed)
            ds, path = prepare(cfg, f"{scen}_{seed}")
            con = db.read_only(path)
            snap = T.snapshot_ts(cfg.snapshot_s)
            truth = gen.ground_truth_class(ds)
            pred, wm = T.classify(con, snap)
            r = {"algorithm1": _brief(metrics.score(pred, truth)),
                 "naive": _brief(metrics.score(T.baseline(con, snap, 0), truth)),
                 "grace_1h": _brief(metrics.score(T.baseline(con, snap, 3600), truth)),
                 "no_watermark": _brief(metrics.score(T.classify(con, snap, use_watermark=False)[0], truth)),
                 "no_status": _brief(metrics.score(T.classify(con, snap, use_status=False)[0], truth)),
                 "no_secondary": _brief(metrics.score(T.classify(con, snap, use_secondary=False)[0], truth)),
                 "match_first": _brief(metrics.score(T.classify(con, snap, order="match_first")[0], truth)),
                 "watermark": wm, "snapshot": snap,
                 "ambiguous_matches": sum(1 for c, e in pred.values() if c == T.UN and e["candidates"] >= 1),
                 "deferred_by_class": {k: sum(1 for u, (c, _) in pred.items() if c == T.UN and truth.get(u) == k)
                                       for k in metrics.CLASSES},
                 "unique_matches": sum(1 for c, _ in pred.values() if c == T.DQ)}
            runs[f"{scen}_seed{seed}"] = r
            con.close()
            print(f"  {scen} seed {seed}: F1 {r['algorithm1']['macro_f1']:.3f} naive {r['naive']['macro_f1']:.3f}")
    summary = {}
    for scen in ["healthy", "outage"]:
        for m in ["algorithm1", "naive", "grace_1h", "no_watermark", "no_status", "no_secondary", "match_first"]:
            vals = [runs[f"{scen}_seed{s}"][m] for s in SEEDS]
            summary[f"{scen}/{m}"] = {
                "macro_f1_mean": statistics.mean(v["macro_f1"] for v in vals),
                "macro_f1_sd": statistics.pstdev(v["macro_f1"] for v in vals),
                "false_exceptions_mean": statistics.mean(v["false_exceptions"] for v in vals),
                "missed_exceptions_mean": statistics.mean(v["missed_exceptions"] for v in vals),
                "abstentions_mean": statistics.mean(v["abstentions"] for v in vals),
                "unmatched_mean": statistics.mean(v["unmatched"] for v in vals),
                "true_not_exception_mean": statistics.mean(v["true_not_exception"] for v in vals),
                "true_mapping_defects_mean": statistics.mean(v["true_mapping_defects"] for v in vals),
                "true_in_transit_mean": statistics.mean(v["true_in_transit"] for v in vals),
                "per_class_mean": {c: {k: statistics.mean(v["per_class"][c][k] for v in vals) for k in ("precision", "recall", "f1")}
                                   for c in metrics.CLASSES},
            }
    res = {"n_payments": n, "seeds": SEEDS, "runs": runs, "summary": summary}
    save("classification", res)
    return res


def batch_status(n: int = 1_000_000) -> dict:
    """Schemes that settle in batches (here ACH) often confirm settlement only through the settlement
    file, without an ACSC status report. This removes the status shortcut for ACH payments."""
    print("batch_status")
    res = {}
    for scen in ["healthy", "outage"]:
        vals = {"algorithm1": [], "no_watermark": [], "naive": []}
        for seed in SEEDS:
            cfg = gen.configs(scen, n, seed, acsc_schemes=("INSTANT", "RTGS"))
            ds, path = prepare(cfg, f"batch_{scen}_{seed}")
            con = db.read_only(path)
            snap = T.snapshot_ts(cfg.snapshot_s)
            truth = gen.ground_truth_class(ds)
            vals["algorithm1"].append(_brief(metrics.score(T.classify(con, snap)[0], truth)))
            vals["no_watermark"].append(_brief(metrics.score(T.classify(con, snap, use_watermark=False)[0], truth)))
            vals["naive"].append(_brief(metrics.score(T.baseline(con, snap), truth)))
            con.close()
        res[scen] = {m: {"macro_f1_mean": statistics.mean(v["macro_f1"] for v in vs),
                         "false_exceptions_mean": statistics.mean(v["false_exceptions"] for v in vs),
                         "missed_exceptions_mean": statistics.mean(v["missed_exceptions"] for v in vs),
                         "abstentions_mean": statistics.mean(v["abstentions"] for v in vs),
                         "runs": vs} for m, vs in vals.items()}
        print(f"  {scen}: F1 {res[scen]['algorithm1']['macro_f1_mean']:.3f} without watermark {res[scen]['no_watermark']['macro_f1_mean']:.3f}")
    save("batch_status", res)
    return res


def without_status(n: int = 1_000_000) -> dict:
    """Value of the watermark when no status reports are available (lines 2, 3 and 5 removed)."""
    print("without_status")
    res = {}
    for scen in ["healthy", "outage"]:
        vals = {"watermark": [], "no_watermark": []}
        for seed in SEEDS:
            cfg = gen.configs(scen, n, seed)
            ds, path = prepare(cfg, f"nostatus_{scen}_{seed}")
            con = db.read_only(path)
            snap = T.snapshot_ts(cfg.snapshot_s)
            truth = gen.ground_truth_class(ds)
            vals["watermark"].append(_brief(metrics.score(T.classify(con, snap, use_status=False)[0], truth)))
            vals["no_watermark"].append(_brief(metrics.score(
                T.classify(con, snap, use_status=False, use_watermark=False)[0], truth)))
            con.close()
        res[scen] = {m: {"macro_f1_mean": statistics.mean(v["macro_f1"] for v in vs),
                         "false_exceptions_mean": statistics.mean(v["false_exceptions"] for v in vs),
                         "missed_exceptions_mean": statistics.mean(v["missed_exceptions"] for v in vs)}
                     for m, vs in vals.items()}
        print(f"  {scen}: {res[scen]}")
    save("without_status", res)
    return res


def sensitivity(n: int = 500_000) -> dict:
    print("sensitivity")
    variants = {
        "outage_3h_base": {},
        "status_lost_5pct": {"p_status_lost": 0.05},
        "status_lost_10pct": {"p_status_lost": 0.10},
        "stragglers_2pct": {"p_straggler": 0.02},
        "heavy_tail_sigma_1_5": {"lag_sigma": 1.5},
        "round_amounts_50pct": {"round_amount_share": 0.5},
    }
    res = {}
    for name, kw in variants.items():
        cfg = gen.configs("outage", n, 1, **kw)
        ds, path = prepare(cfg, f"sens_{name}")
        con = db.read_only(path)
        snap = T.snapshot_ts(cfg.snapshot_s)
        truth = gen.ground_truth_class(ds)
        res[name] = {"algorithm1": _brief(metrics.score(T.classify(con, snap)[0], truth)),
                     "naive": _brief(metrics.score(T.baseline(con, snap), truth))}
        con.close()
        print(f"  {name}: F1 {res[name]['algorithm1']['macro_f1']:.3f}")
    from dataclasses import replace
    cfg = replace(gen.Config(n_payments=n, seed=1), outage_h=12.0)
    ds, path = prepare(cfg, "sens_outage12")
    con = db.read_only(path)
    snap = T.snapshot_ts(cfg.snapshot_s)
    truth = gen.ground_truth_class(ds)
    res["outage_12h"] = {"algorithm1": _brief(metrics.score(T.classify(con, snap)[0], truth)),
                         "naive": _brief(metrics.score(T.baseline(con, snap), truth))}
    con.close()
    print(f"  outage_12h: F1 {res['outage_12h']['algorithm1']['macro_f1']:.3f}")
    res["n_payments"] = n
    save("sensitivity", res)
    return res


def _time_plans(con, cat, plans, reps=5):
    val, comp, exe, share = [], [], [], []
    for qd in plans:
        for _ in range(reps):
            t0 = time.perf_counter()
            vp = G.validate(qd["plan"], cat, qd["role"])
            t1 = time.perf_counter()
            c = G.compile_plan(vp, cat)
            t2 = time.perf_counter()
            con.execute(c.sql, c.params).fetchall()
            t3 = time.perf_counter()
            val.append(t1 - t0)
            comp.append(t2 - t1)
            exe.append(t3 - t2)
            share.append((t2 - t0) / (t3 - t0))
    q = lambda xs, p: float(np.percentile(xs, p))
    return {"validation_median_us": q(val, 50) * 1e6, "validation_plus_compile_median_ms": q(np.add(val, comp), 50) * 1e3,
            "execution_median_ms": q(exe, 50) * 1e3, "execution_p95_ms": q(exe, 95) * 1e3,
            "gateway_share_median_pct": q(share, 50) * 100}


def _throughput(path, cat, plans, threads, seconds=20.0):
    compiled = [G.compile_plan(G.validate(qd["plan"], cat, qd["role"]), cat) for qd in plans]
    base = db.read_only(path)
    stop = time.perf_counter() + seconds
    counts = [0] * threads

    def worker(i):
        cur = base.cursor()
        k = i
        while time.perf_counter() < stop:
            c = compiled[k % len(compiled)]
            cur.execute(c.sql, c.params).fetchall()
            counts[i] += 1
            k += threads

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    base.close()
    return sum(counts) / seconds


def gateway(n: int = 1_000_000) -> dict:
    print("gateway")
    cfg = gen.configs("outage", n, 1)
    _, path = prepare(cfg, "gateway")
    con = db.read_only(path)
    cat = C.Catalog.load()
    qs = Q.build()
    valid = [q for q in qs if q["category"] != "policy_violating"]
    violating = [q for q in qs if q["category"] == "policy_violating"]
    false_rej, exec_err, answers = [], [], {}
    for qd in valid:
        try:
            c = G.compile_plan(G.validate(qd["plan"], cat, qd["role"]), cat)
            answers[qd["id"]] = len(con.execute(c.sql, c.params).fetchall())
        except G.Rejected as e:
            false_rej.append((qd["id"], str(e)))
        except duckdb.Error as e:
            exec_err.append((qd["id"], str(e)))
    mut = {k: {"generated": 0, "rejected": 0, "expected_rule": 0} for k in Q.MUTATIONS}
    for qd in valid:
        for kind in Q.MUTATIONS:
            mp = Q.mutate(qd["plan"], kind, cat)
            if mp is None:
                continue
            mut[kind]["generated"] += 1
            try:
                G.validate(mp, cat, "analyst")
            except G.Rejected as e:
                mut[kind]["rejected"] += 1
                mut[kind]["expected_rule"] += int(e.rule == Q.EXPECTED_RULE[kind])
    policy = {"analyst_rejected": 0, "investigator_accepted": 0}
    for qd in violating:
        try:
            G.validate(qd["plan"], cat, "analyst")
        except G.Rejected as e:
            policy["analyst_rejected"] += int(e.rule == "V4")
        G.validate(qd["plan"], cat, "investigator")
        policy["investigator_accepted"] += 1
    # parameter binding and read-only checks
    inj = dict(valid[0]["plan"])
    inj["filters"] = [{"field": "payment_txn.scheme", "op": "=", "value": "INSTANT'; DROP TABLE payment_txn; --"}]
    c = G.compile_plan(G.validate(inj, cat), cat)
    injection_rows = len(con.execute(c.sql, c.params).fetchall())
    try:
        con.execute("DELETE FROM payment_txn")
        write_blocked = False
    except duckdb.Error:
        write_blocked = True
    timing = _time_plans(con, cat, valid)
    con.close()
    res = {"questions": len(qs), "valid_plans": len(valid), "false_rejections": false_rej, "execution_errors": exec_err,
           "answer_rows": answers, "mutations": mut,
           "mutations_total": sum(v["generated"] for v in mut.values()),
           "mutations_rejected": sum(v["rejected"] for v in mut.values()),
           "mutations_expected_rule": sum(v["expected_rule"] for v in mut.values()),
           "policy": policy, "injection_rows": injection_rows, "write_blocked": write_blocked, "timing_1M": timing}
    print(f"  {res['mutations_rejected']}/{res['mutations_total']} mutations rejected; false rejections {len(false_rej)}")
    save("gateway", res)
    return res


def planner_agnostic(n: int = 200_000) -> dict:
    """Model-agnostic stress test: compound plan errors and a stochastic adversarial planner."""
    from experiments import stress
    print("planner_agnostic")
    cfg = gen.configs("outage", n, 1)
    _, path = prepare(cfg, "stress")
    res = stress.run(path)
    for k in ("compound_pairs", "compound_all", "hostile_variants", "random_planner", "boundary_cases"):
        r = res[k]
        print(f"  {k}: {r['plans']} plans, {r['accepted']} accepted, invariant violations {r['invariant_violations']}, "
              f"uncaught errors {r['uncaught_errors']}, execution errors {r['execution_errors']}")
    save("planner_agnostic", res)
    return res


def scalability() -> dict:
    print("scalability")
    cat = C.Catalog.load()
    valid = [q for q in Q.build() if q["category"] != "policy_violating"]
    res = {}
    for n in [1_000_000, 5_000_000]:
        cfg = gen.configs("outage", n, 1)
        t0 = time.perf_counter()
        ds, path = prepare(cfg, f"scale_{n}")
        build_s = time.perf_counter() - t0
        con = db.read_only(path)
        snap = T.snapshot_ts(cfg.snapshot_s)
        t0 = time.perf_counter()
        pred, _ = T.classify(con, snap)
        alg = time.perf_counter() - t0
        t0 = time.perf_counter()
        dq.run(con)
        dqt = time.perf_counter() - t0
        cnt = db.counts(con)
        timing = _time_plans(con, cat, valid, reps=3)
        con.close()
        res[str(n)] = {"visible_records": sum(cnt.values()), "tables": cnt,
                       "db_size_mb": path.stat().st_size / 2**20, "build_s": build_s,
                       "unmatched": len(pred), "algorithm1_s": alg, "dq_rules_s": dqt, **timing,
                       "throughput_1_thread_qps": _throughput(path, cat, valid, 1),
                       "throughput_4_threads_qps": _throughput(path, cat, valid, 4)}
        print(f"  {n}: alg {alg:.2f}s dq {dqt:.2f}s exec median {timing['execution_median_ms']:.0f} ms")
    res["machine"] = {"cpus": os.cpu_count(), "python": sys.version.split()[0], "duckdb": duckdb.__version__,
                      "platform": platform.platform()}
    save("scalability", res)
    return res


def equivalence(n: int = 200_000) -> dict:
    print("equivalence")
    out = {}
    for scen in ["healthy", "outage"]:
        cfg = gen.configs(scen, n, 1)
        _, path = prepare(cfg, f"eq_{scen}")
        con = db.read_only(path)
        snap = T.snapshot_ts(cfg.snapshot_s)
        sql, _ = T.classify(con, snap)
        ref = T.classify_reference(con, snap)
        out[scen] = {"unmatched": len(sql), "agree": sum(ref[u] == sql[u][0] for u in sql)}
        con.close()
    save("equivalence", out)
    return out


def data_quality(n: int = 1_000_000) -> dict:
    print("dq")
    cfg = gen.configs("healthy", n, 1)
    ds, path = prepare(cfg, "dq")
    con = db.read_only(path)
    res = dq.score(dq.run(con), ds.injected)
    con.close()
    save("data_quality", res)
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"classification": classification, "batch_status": batch_status, "without_status": without_status, "sensitivity": sensitivity, "gateway": gateway,
             "planner_agnostic": planner_agnostic,
             "scalability": scalability, "equivalence": equivalence, "dq": data_quality}
    for name, fn in steps.items():
        if what in ("all", name):
            fn()
