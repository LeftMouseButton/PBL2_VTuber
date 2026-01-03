from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from .io import iter_json_files, load_json, load_denylist, save_json
from .timeutils import parse_iso8601_z, find_dataset_time_bounds
from .weighting import WeightConfig, stream_edge_weight, softcap_duration, recency_weight


@dataclass(frozen=True)
class BuildConfig:
    half_life_days: float = 180.0
    soft_cap_seconds: float = 5.0 * 3600.0


@dataclass
class BuildOutputs:
    vtuber_game_graph_path: Path
    collab_graph_path: Path
    metadata_path: Path


def load_all_streams(data_dir: Path) -> list[dict]:
    streams: list[dict] = []
    for fp in iter_json_files(data_dir):
        arr = load_json(fp)
        if not isinstance(arr, list):
            continue
        for s in arr:
            if isinstance(s, dict):
                streams.append(s)
    return streams


def _vtuber_node_id(channel_obj: dict) -> str:
    cid = channel_obj.get("id")
    if cid:
        return str(cid)
    # fallback: name
    return str(channel_obj.get("name") or "unknown_channel")


def build_graphs(
    *,
    data_dir: Path,
    denylist_path: Path,
    out_dir: Path,
    cfg: BuildConfig,
) -> BuildOutputs:
    deny = load_denylist(denylist_path)

    # Load all streams to get dataset "now" = max start_actual
    all_streams = load_all_streams(data_dir)
    tb = find_dataset_time_bounds(all_streams)
    now_utc = tb.max_dt.astimezone(timezone.utc)

    wcfg = WeightConfig(half_life_days=cfg.half_life_days, soft_cap_seconds=cfg.soft_cap_seconds)

    # Graph 1: bipartite VTuber <-> Game(topic_id)
    # We'll store VTubers as "vt:<channel_id>" and games as "g:<topic_id>" to avoid collisions.
    B = nx.Graph()
    # Graph 2: collaboration graph among VTubers
    C = nx.Graph()

    # Aggregate edge weights
    # vt-game edge: sum over streams of (recency * softcapped_duration)
    # collab edges: aggregate both (a) recency-decayed count, (b) recency-decayed duration
    vt_game_weight: dict[tuple[str, str], float] = {}
    collab_count: dict[tuple[str, str], float] = {}
    collab_dur: dict[tuple[str, str], float] = {}
    last_seen: dict[str, datetime] = {}


    # Build nodes/edges
    for s in all_streams:
        topic_id = s.get("topic_id")
        if not topic_id:
            continue
        topic_id = str(topic_id)
        if topic_id in deny:
            continue

        ch = s.get("channel") or {}
        vt_id_raw = _vtuber_node_id(ch)
        vt = f"vt:{vt_id_raw}"
        g = f"g:{topic_id}"

        # timestamps
        start_actual = s.get("start_actual")
        if not start_actual:
            continue
        start_utc = parse_iso8601_z(str(start_actual))

        # duration
        dur = float(s.get("duration") or 0.0)

        # vt-game weight
        w = stream_edge_weight(now_utc=now_utc, start_utc=start_utc, duration_seconds=dur, cfg=wcfg)
        vt_game_weight[(vt, g)] = vt_game_weight.get((vt, g), 0.0) + w

        prev = last_seen.get(vt)
        if (prev is None) or (start_utc > prev):
            last_seen[vt] = start_utc


        # Store node attrs
        B.add_node(vt, bipartite="vtuber", kind="vtuber", channel_id=vt_id_raw,
                   name=ch.get("name"), english_name=ch.get("english_name"),
                   org=ch.get("org"), suborg=ch.get("suborg"))
        B.add_node(g, bipartite="game", kind="game", topic_id=topic_id)

        # collaborations
        collabs = s.get("collabs") or []
        if not isinstance(collabs, list):
            continue

        r = recency_weight(now_utc, start_utc, cfg.half_life_days)
        for cobj in collabs:
            if not isinstance(cobj, dict):
                continue
            other_id = cobj.get("id")
            if not other_id:
                continue
            other_id = str(other_id)
            other = f"vt:{other_id}"

            # Sym-up: treat as undirected canonical key
            a, b = sorted([vt, other])
            key = (a, b)

            # count component (recency-decayed)
            collab_count[key] = collab_count.get(key, 0.0) + r

            # duration component (recency-decayed * softcapped duration_seconds)
            cdur = float(cobj.get("duration_seconds") or 0.0)
            cdur_eff = softcap_duration(cdur, cfg.soft_cap_seconds)
            collab_dur[key] = collab_dur.get(key, 0.0) + r * cdur_eff

            # add node attrs for other if we can’t fill them here
            C.add_node(vt, kind="vtuber")
            C.add_node(other, kind="vtuber")

    # Materialize bipartite edges
    for (vt, g), w in vt_game_weight.items():
        B.add_edge(vt, g, weight=w)

    # Materialize collab edges with both components
    # Provide a combined weight too (for diffusion), defaulting to normalized mix later.
    for (a, b), cnt in collab_count.items():
        dur = collab_dur.get((a, b), 0.0)
        C.add_edge(a, b, count_weight=cnt, duration_weight=dur)

    out_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir = out_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "artifacts"
    meta_dir.mkdir(parents=True, exist_ok=True)

    vg_path = graphs_dir / "vtuber_game.gpickle"
    co_path = graphs_dir / "collab.gpickle"
    md_path = meta_dir / "build_metadata.json"

    import pickle

    with open(vg_path, "wb") as f:
        pickle.dump(B, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(co_path, "wb") as f:
        pickle.dump(C, f, protocol=pickle.HIGHEST_PROTOCOL)

    last_seen_path = meta_dir / "last_seen.json"
    save_json(last_seen_path, {vt: dt.isoformat() for vt, dt in last_seen.items()})
    save_json(md_path, {
        "now_utc": now_utc.isoformat(),
        "min_utc": tb.min_dt.isoformat(),
        "max_utc": tb.max_dt.isoformat(),
        "half_life_days": cfg.half_life_days,
        "soft_cap_seconds": cfg.soft_cap_seconds,
        "denylist_size": len(load_denylist(denylist_path)),
        "vtuber_game_edges": B.number_of_edges(),
        "vtuber_nodes": sum(1 for n, d in B.nodes(data=True) if d.get("kind") == "vtuber"),
        "game_nodes": sum(1 for n, d in B.nodes(data=True) if d.get("kind") == "game"),
        "collab_edges": C.number_of_edges(),
        "collab_nodes": C.number_of_nodes(),
    })

    return BuildOutputs(
        vtuber_game_graph_path=vg_path,
        collab_graph_path=co_path,
        metadata_path=md_path,
    )
