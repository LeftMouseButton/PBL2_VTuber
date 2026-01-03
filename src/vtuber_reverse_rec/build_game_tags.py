from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .io import iter_json_files, load_json, save_json, load_denylist


@dataclass(frozen=True)
class GameTagsEntry:
    inputs: list[str]
    is_game: bool
    tags: list[str]


def collect_topic_ids(data_dir: Path) -> set[str]:
    topics: set[str] = set()
    for fp in iter_json_files(data_dir):
        arr = load_json(fp)
        if not isinstance(arr, list):
            continue
        for s in arr:
            tid = s.get("topic_id")
            if tid:
                topics.add(str(tid))
    return topics


def generate_blank_game_tags(
    *,
    data_dir: Path,
    denylist_path: Path,
    out_path: Path,
    include_denied: bool = False,
) -> None:
    deny = load_denylist(denylist_path)
    topics = collect_topic_ids(data_dir)
    topics_sorted = sorted(topics)

    obj: dict[str, dict] = {}
    for tid in topics_sorted:
        if (tid in deny) and (not include_denied):
            continue
        obj[tid] = {
            "inputs": [tid],
            # Mark as game by default; your denylist is where you exclude non-game topics
            "is_game": True,
            "tags": [],
        }

    save_json(out_path, obj)
