from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import pickle

from .io import load_json





def inspect_vtuber_fps_breakdown(
    vtuber_game_gpickle: Path,
    game_tags_path: Path,
    vtuber_contains: str,
    tag: str = "fps",
    top_n_games: int = 25,
) -> None:
    """
    Find vtuber nodes whose name/english_name/channel_id contains vtuber_contains (case-insensitive),
    then show their top games by edge weight and whether each game has `tag`.
    """
    with open(vtuber_game_gpickle, "rb") as f:
        B = pickle.load(f)

    game_tags = load_json(game_tags_path)

    q = vtuber_contains.lower()

    # find matching vtubers
    matches = []
    for n, d in B.nodes(data=True):
        if not (isinstance(n, str) and n.startswith("vt:")):
            continue
        name = (d.get("name") or "")
        en = (d.get("english_name") or "")
        cid = (d.get("channel_id") or n[3:])
        hay = f"{name} {en} {cid}".lower()
        if q in hay:
            matches.append(n)

    if not matches:
        print(f"No vtuber matched: {vtuber_contains}")
        return

    for vt in matches:
        d = B.nodes[vt]
        label = d.get("english_name") or d.get("name") or vt[3:]
        print("\n====================================================")
        print(f"VTuber: {label}   ({vt})")
        print("====================================================")

        # collect games
        rows = []
        total = 0.0
        fps_total = 0.0

        for nb in B.neighbors(vt):
            if not (isinstance(nb, str) and nb.startswith("g:")):
                continue
            ed = B.get_edge_data(vt, nb) or {}
            w = float(ed.get("weight") or 0.0)
            if w <= 0:
                continue

            topic_id = nb[2:]
            tags = game_tags.get(topic_id, {}).get("tags", [])
            has = tag in tags

            total += w
            if has:
                fps_total += w

            rows.append((topic_id, w, has, tags))

        rows.sort(key=lambda x: x[1], reverse=True)

        print(f"Total weight (all games): {total:.1f}")
        print(f"Total weight ({tag} games): {fps_total:.1f}")
        print(f"Fraction: {(fps_total/total if total>0 else 0.0):.3f}")
        print()
        print("Rank | topic_id                       | weight       | has_tag")
        print("-----+--------------------------------+--------------+--------")

        for i, (tid, w, has, tags) in enumerate(rows[:top_n_games], 1):
            print(f"{i:>4} | {tid:<30} | {w:>12.1f} | {has}")


def list_top_topics(
    vtuber_game_gpickle: Path,
    game_tags_path: Path,
    top_n: int = 30,
    tag: str = "fps",
) -> None:
    # ---- load graph (pickle, NOT networkx helper) ----
    with open(vtuber_game_gpickle, "rb") as f:
        B = pickle.load(f)

    game_tags = load_json(game_tags_path)

    topic_weight = defaultdict(float)

    for u, v, ed in B.edges(data=True):
        g = u if isinstance(u, str) and u.startswith("g:") else v
        if not (isinstance(g, str) and g.startswith("g:")):
            continue
        topic_weight[g[2:]] += float(ed.get("weight") or 0.0)

    ranked = sorted(topic_weight.items(), key=lambda x: x[1], reverse=True)[:top_n]

    print(f"\nTop {top_n} topic_ids by total weight:\n")
    print("Rank | topic_id                       | total_weight | has_tag")
    print("-----+--------------------------------+--------------+--------")

    for i, (tid, w) in enumerate(ranked, 1):
        tags = game_tags.get(tid, {}).get("tags", [])
        print(f"{i:>4} | {tid:<30} | {w:>12.1f} | {tag in tags}")
