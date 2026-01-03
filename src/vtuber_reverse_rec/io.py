from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DatasetPaths:
    data_dir: Path
    out_dir: Path
    ontology_path: Path
    denylist_path: Path
    game_tags_path: Path
    graphs_dir: Path
    artifacts_dir: Path


def ensure_dirs(p: DatasetPaths) -> None:
    p.out_dir.mkdir(parents=True, exist_ok=True)
    p.graphs_dir.mkdir(parents=True, exist_ok=True)
    p.artifacts_dir.mkdir(parents=True, exist_ok=True)


def iter_json_files(data_dir: Path) -> Iterable[Path]:
    for fp in sorted(data_dir.glob("*.json")):
        if fp.is_file():
            yield fp


def load_json(fp: Path):
    with fp.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(fp: Path, obj) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    with fp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_denylist(fp: Path) -> set[str]:
    """
    denylist.json format:
      { "denylist": ["asmr", "shorts", ...] }
    """
    if not fp.exists():
        return set()
    obj = load_json(fp)
    deny = obj.get("denylist", [])
    return set(map(str, deny))


def load_ontology(fp: Path) -> list[str]:
    """
    ontology.txt: one tag per line, empty lines and comments ignored.
    """
    tags: list[str] = []
    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tags.append(line)
    if not tags:
        raise ValueError(f"Ontology file had no tags: {fp}")
    return tags
