"""Semantic catalog: entities, approved relationships, definitions, roles and limits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT = Path(__file__).with_name("catalog.yaml")


@dataclass
class Catalog:
    entities: dict
    relationships: dict
    definitions: dict
    windows: dict
    roles: dict
    limits: dict

    @classmethod
    def load(cls, path: Path | str = DEFAULT) -> "Catalog":
        d = yaml.safe_load(Path(path).read_text())
        return cls(d["entities"], d["relationships"], d["definitions"],
                   d["processing_windows"], d["roles"], d["limits"])

    def column(self, qualified: str) -> dict | None:
        ent, _, col = qualified.partition(".")
        return self.entities.get(ent, {}).get("columns", {}).get(col)

    def edge(self, name: str) -> tuple[str, str, str, str] | None:
        r = self.relationships.get(name)
        if not r:
            return None
        fe, fc = r["from"].split(".")
        te, tc = r["to"].split(".")
        return fe, fc, te, tc

    def without_semantics(self) -> "Catalog":
        """Catalog variant with relationships and definitions removed (ablation A1 for the LLM harness)."""
        return Catalog(self.entities, {}, {}, self.windows, self.roles, self.limits)
