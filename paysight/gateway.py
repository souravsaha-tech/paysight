"""Validation gateway and plan compiler.

A query plan is a JSON object produced by the LLM (or written by hand). The gateway
checks it against five deterministic rules and only then compiles it into
parameterized, read-only SQL:

  V1  the plan is well formed, every entity and field exists in the semantic catalog,
      every filter value matches its column's declared type, and every alias is a plain
      identifier (no plan-supplied text is ever inlined into SQL), and the projection is
      consistent with any grouping; timestamps are UTC without offsets
  V2  every join edge is an approved relationship and every entity is connected
  V3  temporal predicates use declared event-time columns and a valid, bounded range;
      predicates on ingestion-time columns are rejected
  V4  the requesting role's personal-data and row-level policies are met
  V5  static resource limits: joins including the anti-join path, result columns including
      aggregates, row limit, and no row-level scan of any large entity without a temporal
      predicate on a large entity or an aggregate
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import re

from .catalog import Catalog

OPS = {"=", "!=", "<", "<=", ">", ">=", "IN", "LIKE", "IS NULL", "IS NOT NULL"}
AGG = {"count", "sum", "min", "max", "avg"}
CMP = {"=", "!=", "<", "<=", ">", ">="}
IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,30}$")
SCALAR = (str, int, float)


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


def _is_scalar(v) -> bool:
    return isinstance(v, SCALAR) and not isinstance(v, bool)


def _str_list(plan: dict, key: str, nonempty: bool = False) -> None:
    v = plan.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v) or (nonempty and not v):
        raise Rejected("V1", f"'{key}' must be a {'non-empty ' if nonempty else ''}list of names")


def _check_structure(plan) -> None:
    """V1 (form): the plan has the expected shape, so later rules never see malformed input."""
    if not isinstance(plan, dict):
        raise Rejected("V1", "plan is not a JSON object")
    _str_list(plan, "entities", nonempty=True)
    for key in ("output", "group_by", "joins"):
        _str_list(plan, key)
    filters = plan.get("filters", [])
    if not isinstance(filters, list):
        raise Rejected("V1", "'filters' must be a list")
    for f in filters:
        if not isinstance(f, dict) or not isinstance(f.get("field"), str) or not isinstance(f.get("op"), str):
            raise Rejected("V1", "each filter needs a 'field' and an 'op'")
        if "field2" in f:
            if not isinstance(f["field2"], str):
                raise Rejected("V1", "'field2' must be a field name")
        elif f["op"] in ("IS NULL", "IS NOT NULL"):
            pass
        elif f["op"] == "IN":
            v = f.get("value")
            if not isinstance(v, list) or not v or not all(_is_scalar(x) for x in v):
                raise Rejected("V1", "IN needs a non-empty list of values")
        elif not _is_scalar(f.get("value")):
            raise Rejected("V1", f"filter on '{f['field']}' needs a scalar value")
    aggs = plan.get("aggregates", [])
    if not isinstance(aggs, list):
        raise Rejected("V1", "'aggregates' must be a list")
    for a in aggs:
        if not isinstance(a, dict) or not isinstance(a.get("fn"), str) or not isinstance(a.get("field", "*"), str):
            raise Rejected("V1", "each aggregate needs 'fn' and 'field'")
        if not isinstance(a.get("as"), str) or not IDENT.match(a["as"]):
            raise Rejected("V1", "aggregate alias must be a plain identifier")
    h = plan.get("having")
    if h is not None:
        aliases = {a["as"] for a in aggs}
        if not isinstance(h, dict) or not isinstance(h.get("agg"), str) or h["agg"] not in aliases or h.get("op") not in CMP or not _is_scalar(h.get("value")) \
                or isinstance(h.get("value"), str):
            raise Rejected("V1", "'having' must compare a declared aggregate alias with a number")
    gb = set(plan.get("group_by", []))
    if gb and any(f not in gb for f in plan.get("output", [])):
        raise Rejected("V1", "with group_by, every output field must be a grouping field")
    if aggs and plan.get("output") and not gb:
        raise Rejected("V1", "output fields cannot be mixed with aggregates without group_by")
    t = plan.get("temporal")
    if t is not None:
        if not isinstance(t, dict) or not all(isinstance(t.get(k), str) for k in ("field", "from", "to")):
            raise Rejected("V1", "'temporal' needs 'field', 'from' and 'to'")
    aj = plan.get("anti_join")
    if aj is not None:
        if not isinstance(aj, dict):
            raise Rejected("V1", "'anti_join' must be an object with a 'path'")
        _str_list(aj, "path", nonempty=True)


def _check_value_type(col: dict, field: str, value) -> None:
    """V1 (types): a bound value must match the declared column type."""
    typ = col.get("type")
    vals = value if isinstance(value, list) else [value]
    for v in vals:
        if typ == "decimal" and (isinstance(v, str) or not _is_scalar(v)):
            raise Rejected("V1", f"value for '{field}' must be a number")
        if typ == "text" and not isinstance(v, str):
            raise Rejected("V1", f"value for '{field}' must be text")
        if typ == "timestamp":
            try:
                ts = dt.datetime.fromisoformat(v)
            except (TypeError, ValueError):
                raise Rejected("V1", f"value for '{field}' must be an ISO timestamp")
            if ts.tzinfo is not None:
                raise Rejected("V1", f"value for '{field}' must be a UTC timestamp without an offset")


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
    _check_structure(plan)
    ents = plan["entities"]
    for e in ents:
        if e not in cat.entities:
            raise Rejected("V1", f"unknown entity '{e}'")
    for f in _fields(plan):
        ent = f.split(".")[0]
        if cat.column(f) is None:
            raise Rejected("V1", f"unknown field '{f}'")
        if ent not in ents:
            raise Rejected("V1", f"field '{f}' belongs to an entity not in the plan")
    for f in plan.get("filters", []):
        if "field2" in f:
            if cat.column(f["field"]).get("type") != cat.column(f["field2"]).get("type"):
                raise Rejected("V1", f"cannot compare '{f['field']}' with '{f['field2']}' of a different type")
        elif f["op"] not in ("IS NULL", "IS NOT NULL"):
            _check_value_type(cat.column(f["field"]), f["field"], f["value"])
        if f["op"] == "LIKE" and cat.column(f["field"]).get("type") != "text":
            raise Rejected("V1", f"LIKE applies only to text fields, not '{f['field']}'")
    for a in plan.get("aggregates", []):
        if a["fn"] in ("sum", "avg") and a.get("field", "*") != "*" and cat.column(a["field"]).get("type") != "decimal":
            raise Rejected("V1", f"aggregate '{a['fn']}' needs a numeric field")
    h = plan.get("having")
    if h:
        a = next(a for a in plan["aggregates"] if a["as"] == h["agg"])
        if a["fn"] != "count" and cat.column(a.get("field", "*")) and cat.column(a["field"]).get("type") != "decimal":
            raise Rejected("V1", "'having' compares a number with a non-numeric aggregate")

    # V2: joins
    reached, _ = _walk(cat, {ents[0]}, plan.get("joins", []), "V2")
    missing = set(ents) - reached
    if missing:
        raise Rejected("V2", f"entities {sorted(missing)} are not connected by approved relationships")
    if plan.get("anti_join"):
        _, asteps = _walk(cat, {ents[0]}, plan["anti_join"]["path"], "V2")
        if any(ent is None for ent, _ in asteps):
            raise Rejected("V2", "anti-join path must reach a new entity at every step")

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
        try:
            a, b = dt.datetime.fromisoformat(t["from"]), dt.datetime.fromisoformat(t["to"])
        except ValueError:
            raise Rejected("V3", "time range bounds are not ISO timestamps")
        if a.tzinfo is not None or b.tzinfo is not None:
            raise Rejected("V3", "time range bounds must be UTC timestamps without an offset")
        if a >= b:
            raise Rejected("V3", "empty time range")
        if b - a > dt.timedelta(days=cat.limits["max_time_range_days"]):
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
    n_joins = len(plan.get("joins", [])) + len((plan.get("anti_join") or {}).get("path", []))
    if n_joins > lim["max_joins"]:
        raise Rejected("V5", "too many joins (including the anti-join path)")
    n_cols = (len(plan.get("group_by", [])) + len(plan.get("aggregates", []))) if plan.get("aggregates") \
        else len(plan.get("output", []))
    if n_cols > lim["max_output_columns"]:
        raise Rejected("V5", "too many output columns")
    lv = plan.get("limit")
    if not isinstance(lv, int) or isinstance(lv, bool) or not 0 < lv <= lim["max_row_limit"]:
        raise Rejected("V5", "row limit missing or above the maximum")
    aggregated = bool(plan.get("aggregates"))
    if not aggregated and not plan.get("output"):
        raise Rejected("V5", "plan returns no columns")
    if not aggregated:
        large = [e for e in ents if cat.entities[e].get("large")]
        bounded = t and cat.entities[t["field"].split(".")[0]].get("large")
        if large and not bounded:
            raise Rejected("V5", f"unbounded row-level scan of large entity '{large[0]}' "
                                 "(needs a temporal predicate on a large entity or an aggregate)")
    for f in plan.get("filters", []):
        if f["op"] not in OPS:
            raise Rejected("V5", f"operator '{f['op']}' not allowed")
    for a in plan.get("aggregates", []):
        if a["fn"] not in AGG:
            raise Rejected("V5", f"aggregate '{a['fn']}' not allowed")
        if a.get("field", "*") == "*" and a["fn"] != "count":
            raise Rejected("V5", f"aggregate '{a['fn']}' needs a field")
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
