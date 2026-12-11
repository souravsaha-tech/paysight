"""Scoring of unmatched-payment classifications against ground truth."""
from __future__ import annotations

from .generator import BE, DI, DQ

CLASSES = [BE, DI, DQ]


def score(pred: dict, truth: dict) -> dict:
    """pred: {uetr: (class, evidence)}; truth: {uetr: class}. Unresolved counts as an abstention."""
    res = {"unmatched": len(truth)}
    f1s = []
    for c in CLASSES:
        tp = sum(1 for u, t in truth.items() if t == c and pred.get(u, ("",))[0] == c)
        fp = sum(1 for u, (p, _) in pred.items() if p == c and truth.get(u) != c)
        fn = sum(1 for u, t in truth.items() if t == c and pred.get(u, ("",))[0] != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        res[c] = {"support": tp + fn, "precision": prec, "recall": rec, "f1": f1}
        f1s.append(f1)
    res["macro_f1"] = sum(f1s) / len(f1s)
    res["false_exceptions"] = sum(1 for u, (p, _) in pred.items() if p == BE and truth.get(u) != BE)
    res["missed_exceptions"] = sum(1 for u, t in truth.items() if t == BE and pred.get(u, ("",))[0] != BE)
    res["abstentions"] = sum(1 for p, _ in pred.values() if p == "Unresolved")
    res["true_not_exception"] = sum(1 for t in truth.values() if t != BE)
    res["true_mapping_defects"] = sum(1 for t in truth.values() if t == DQ)
    res["true_in_transit"] = sum(1 for t in truth.values() if t == DI)
    return res
