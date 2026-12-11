# Previous gateway release, kept unchanged as the baseline for the stress-test comparison (Section V-E).
# Do not use in production: the model-agnostic stress test found defects in this version.
"""Validation gateway and plan compiler.

A query plan is a JSON object produced by the LLM (or written by hand). The gateway
checks it against five deterministic rules and only then compiles it into
parameterized, read-only SQL:

  V1  every entity and field exists in the semantic catalog
  V2  every join edge is an approved relationship and every entity is connected
  V3  temporal predicates use declared event-time columns and a valid, bounded range;
      predicates on ingestion-time columns are rejected
  V4  the requesting role's personal-data and row-level policies are met
  V5  static resource limits (joins, output columns, row limit, unbounded scans)
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt

from .catalog import Catalog

OPS = {"=", "!=", "<", "<=", ">", ">=", "IN", "LIKE", "IS NULL", "IS NOT NULL"}
AGG = {"count", "sum", "min", "max", "avg"}


class Rejected(Exception):
    def __init__(self, rule: str, message: str):
        super().__init__(f"{rule}: {message}")
        self.rule, self.message = rule, message


@dataclass
class Compiled:
    sql: str
    params: list


def _fields(plan: dict) -> list[str]:
    out = list(plan.get("output", [])) + list(plan.get("group_by", []))
    for f in plan.get("filters", []):
        out.append(f["field"])
        if "field2" in f:
            out.append(f["field2"])
    for a in plan.get("aggregates", []):
        if a.get("field", "*") != "*":
            out.append(a["field"])
    if plan.get("temporal"):
        out.append(plan["temporal"]["field"])
    return out


def _walk(cat: Catalog, start: set[str], edges: list[str], rule: str):
    """Attach each edge to the entities reached so far; return the join steps."""
    reached, steps = set(start), []
    for name in edges:
        e = cat.edge(name)
        if e is None:
            raise Rejected("V2", f"relationship '{name}' is not approved")
        fe, fc, te, tc = e
        if fe in reached and te not in reached:
            steps.append((te, f"{fe}.{fc} = {te}.{tc}"))
            reached.add(te)
        elif te in reached and fe not in reached:
            steps.append((fe, f"{te}.{tc} = {fe}.{fc}"))
            reached.add(fe)
        elif fe in reached and te in reached:
            steps.append((None, f"{fe}.{fc} = {te}.{tc}"))
        else:
            raise Rejected(rule, f"relationship '{name}' does not touch the entities joined so far")
    return reached, steps


def validate(plan: dict, cat: Catalog, role: str = "analyst") -> dict:
    """Return the plan (with role row filters added) or raise Rejected."""
    ents = plan.get("entities") or []
    if not ents:
        raise Rejected("V1", "plan names no entity")
    for e in ents:
        if e not in cat.entities:
            raise Rejected("V1", f"unknown entity '{e}'")
    for f in _fields(plan):
        ent = f.split(".")[0]
        if cat.column(f) is None:
            raise Rejected("V1", f"unknown field '{f}'")
        if ent not in ents:
            raise Rejected("V1", f"field '{f}' belongs to an entity not in the plan")

    # V2: joins
    reached, _ = _walk(cat, {ents[0]}, plan.get("joins", []), "V2")
    missing = set(ents) - reached
    if missing:
        raise Rejected("V2", f"entities {sorted(missing)} are not connected by approved relationships")
    if plan.get("anti_join"):
        _walk(cat, {ents[0]}, plan["anti_join"]["path"], "V2")

    # V3: temporal predicates
    for f in plan.get("filters", []):
        for k in ("field", "field2"):
            if k in f and cat.column(f[k]).get("kind") == "ingestion_time":
                raise Rejected("V3", f"predicate on ingestion-time column '{f[k]}'")
    t = plan.get("temporal")
    if t:
        col = cat.column(t["field"])
        if col.get("kind") != "event_time":
            raise Rejected("V3", f"temporal field '{t['field']}' is not a declared event-time column")
        a, b = dt.datetime.fromisoformat(t["from"]), dt.datetime.fromisoformat(t["to"])
        if a >= b:
            raise Rejected("V3", "empty time range")
        if (b - a).days > cat.limits["max_time_range_days"]:
            raise Rejected("V3", "time range exceeds the approved maximum")

    # V4: access policy
    pol = cat.roles.get(role)
    if pol is None:
        raise Rejected("V4", f"unknown role '{role}'")
    if not pol.get("personal_data"):
        for f in _fields(plan):
            if cat.column(f).get("sensitivity") == "personal":
                raise Rejected("V4", f"role '{role}' may not access personal field '{f}'")
    plan = dict(plan)
    if pol.get("row_filter"):
        rf = pol["row_filter"]
        if rf["field"].split(".")[0] not in ents:
            raise Rejected("V4", f"role '{role}' requires a row filter on {rf['field']}")
        plan["filters"] = list(plan.get("filters", [])) + [rf]

    # V5: resource limits
    lim = cat.limits
    if len(plan.get("joins", [])) > lim["max_joins"]:
        raise Rejected("V5", "too many joins")
    if len(plan.get("output", [])) > lim["max_output_columns"]:
        raise Rejected("V5", "too many output columns")
    if not isinstance(plan.get("limit"), int) or not 0 < plan["limit"] <= lim["max_row_limit"]:
        raise Rejected("V5", "row limit missing or above the maximum")
    aggregated = bool(plan.get("aggregates"))
    if cat.entities[ents[0]].get("large") and not t and not aggregated:
        raise Rejected("V5", f"unbounded row-level scan of large entity '{ents[0]}'")
    for f in plan.get("filters", []):
        if f["op"] not in OPS:
            raise Rejected("V5", f"operator '{f['op']}' not allowed")
    for a in plan.get("aggregates", []):
        if a["fn"] not in AGG:
            raise Rejected("V5", f"aggregate '{a['fn']}' not allowed")
    return plan


def compile_plan(plan: dict, cat: Catalog) -> Compiled:
    """Compile a validated plan into parameterized SQL. Values are always bound, never inlined."""
    ents = plan["entities"]
    params: list = []
    _, steps = _walk(cat, {ents[0]}, plan.get("joins", []), "V2")
    sql = [f"FROM {ents[0]}"]
    extra_on = []
    for ent, on in steps:
        if ent is None:
            extra_on.append(on)
        else:
            sql.append(f"JOIN {ent} ON {on}")
    where = list(extra_on)
    for f in plan.get("filters", []):
        if "field2" in f:
            where.append(f"{f['field']} {f['op']} {f['field2']}")
        elif f["op"] in ("IS NULL", "IS NOT NULL"):
            where.append(f"{f['field']} {f['op']}")
        elif f["op"] == "IN":
            where.append(f"{f['field']} IN ({', '.join('?' for _ in f['value'])})")
            params.extend(f["value"])
        else:
            where.append(f"{f['field']} {f['op']} ?")
            params.append(f["value"])
    t = plan.get("temporal")
    if t:
        where.append(f"{t['field']} >= CAST(? AS TIMESTAMP) AND {t['field']} < CAST(? AS TIMESTAMP)")
        params.extend([t["from"], t["to"]])
    aj = plan.get("anti_join")
    if aj:
        _, asteps = _walk(cat, {ents[0]}, aj["path"], "V2")
        first_ent, first_on = asteps[0]
        inner = [f"SELECT 1 FROM {first_ent}"]
        for ent, on in asteps[1:]:
            inner.append(f"JOIN {ent} ON {on}")
        where.append(f"NOT EXISTS ({' '.join(inner)} WHERE {first_on})")
    select = list(plan.get("group_by", []))
    for a in plan.get("aggregates", []):
        fld = a.get("field", "*")
        select.append(f"{a['fn'].upper()}({fld}) AS {a['as']}")
    if not plan.get("aggregates"):
        select = list(plan["output"])
    q = f"SELECT {', '.join(select)} " + " ".join(sql)
    if where:
        q += " WHERE " + " AND ".join(where)
    if plan.get("group_by"):
        q += " GROUP BY " + ", ".join(plan["group_by"])
    if plan.get("having"):
        h = plan["having"]
        q += f" HAVING {h['agg']} {h['op']} ?"
        params.append(h["value"])
    q += " LIMIT ?"
    params.append(plan["limit"])
    return Compiled(q, params)
