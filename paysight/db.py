"""Load visible tables into DuckDB and open read-only connections for the gateway."""
from __future__ import annotations

from pathlib import Path

import duckdb

from .generator import Dataset


def build(ds: Dataset, path: Path | str) -> Path:
    path = Path(path)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    for name, tbl in ds.tables.items():
        con.register("_src", tbl)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _src")
        con.unregister("_src")
    con.close()
    return path


def read_only(path: Path | str, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    cfg = {"threads": threads} if threads else {}
    return duckdb.connect(str(path), read_only=True, config=cfg)


def counts(con) -> dict:
    names = ["payment_txn", "status_report", "settlement", "id_map", "incident"]
    return {n: con.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in names}
