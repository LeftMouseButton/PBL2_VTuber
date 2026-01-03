from __future__ import annotations

import argparse
from pathlib import Path

from .build_game_tags import generate_blank_game_tags
from .build_graphs import build_graphs, BuildConfig
from .predict import run_query, PredictConfig
from .inspect import list_top_topics, inspect_vtuber_fps_breakdown



def main() -> None:
    p = argparse.ArgumentParser(prog="vtuber-rec", description="Reverse recommendation of VTubers for game marketing.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # generate-game-tags
    p_tags = sub.add_parser("generate-game-tags", help="Generate blank game_tags.json from observed topic_ids.")
    p_tags.add_argument("--data-dir", type=Path, required=True, help="Directory containing 1 JSON file per VTuber channel.")
    p_tags.add_argument("--denylist", type=Path, required=True, help="denylist.json path.")
    p_tags.add_argument("--out", type=Path, required=True, help="Output path for game_tags.json.")
    p_tags.add_argument("--include-denied", action="store_true", help="Include denylisted topic_ids in game_tags.json")

    # build-graphs
    p_build = sub.add_parser("build-graphs", help="Build VTuber-Game and collaboration graphs.")
    p_build.add_argument("--data-dir", type=Path, required=True)
    p_build.add_argument("--denylist", type=Path, required=True)
    p_build.add_argument("--out-dir", type=Path, required=True)
    p_build.add_argument("--half-life-days", type=float, default=180.0)
    p_build.add_argument("--soft-cap-hours", type=float, default=5.0)

    # query
    p_q = sub.add_parser("query", help="Query top VTubers for a hypothetical game's tags.")
    p_q.add_argument("--graphs-dir", type=Path, required=True, help="Directory containing graphs/*.gpickle")
    p_q.add_argument("--ontology", type=Path, required=True, help="ontology.txt path")
    p_q.add_argument("--game-tags", type=Path, required=True, help="game_tags.json path")
    p_q.add_argument("--tags", type=str, required=True, help='Comma-separated tags, e.g. "fps,multiplayer,competitive"')
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--algo", type=str, default="linear", choices=["linear", "tag_only", "social_only"])
    p_q.add_argument("--alpha", type=float, default=0.7, help="Linear mix weight on tag influence vs social influence.")
    p_q.add_argument("--collab-mix", type=float, default=0.5, help="Mix count vs duration in collab weights (0..1).")
    p_q.add_argument("--inactive-cutoff-days", type=float, default=90.0, help="Exclude VTubers whose most recent stream is older than this.")

    # inspect tags
    p_ins = sub.add_parser("inspect-topics", help="List top topic_ids by total weight and tag presence.")
    p_ins.add_argument("--graphs-dir", type=Path, required=True)
    p_ins.add_argument("--game-tags", type=Path, required=True)
    p_ins.add_argument("--top-n", type=int, default=30)
    p_ins.add_argument("--tag", type=str, default="fps")
    p_v = sub.add_parser("inspect-vtuber", help="Inspect a vtuber's top games and whether they match a tag.")
    p_v.add_argument("--graphs-dir", type=Path, required=True)
    p_v.add_argument("--game-tags", type=Path, required=True)
    p_v.add_argument("--vtuber", type=str, required=True, help='Substring to match, e.g. "Towa" or "Tokoyami"')
    p_v.add_argument("--tag", type=str, default="fps")
    p_v.add_argument("--top-n-games", type=int, default=25)




    args = p.parse_args()

    if args.cmd == "inspect-topics":
        vg = args.graphs_dir / "graphs" / "vtuber_game.gpickle"
        list_top_topics(
            vtuber_game_gpickle=vg,
            game_tags_path=args.game_tags,
            top_n=args.top_n,
            tag=args.tag,
        )
        return
        
    if args.cmd == "inspect-vtuber":
        vg = args.graphs_dir / "graphs" / "vtuber_game.gpickle"
        inspect_vtuber_fps_breakdown(
            vtuber_game_gpickle=vg,
            game_tags_path=args.game_tags,
            vtuber_contains=args.vtuber,
            tag=args.tag,
            top_n_games=args.top_n_games,
        )
        return


    if args.cmd == "generate-game-tags":
        generate_blank_game_tags(
            data_dir=args.data_dir,
            denylist_path=args.denylist,
            out_path=args.out,
            include_denied=args.include_denied,
        )
        print(f"Wrote blank game tags to: {args.out}")
        return

    if args.cmd == "build-graphs":
        cfg = BuildConfig(
            half_life_days=float(args.half_life_days),
            soft_cap_seconds=float(args.soft_cap_hours) * 3600.0,
        )
        outs = build_graphs(
            data_dir=args.data_dir,
            denylist_path=args.denylist,
            out_dir=args.out_dir,
            cfg=cfg,
        )
        print("Built graphs:")
        print(f"  VTuber-Game: {outs.vtuber_game_graph_path}")
        print(f"  Collabs:     {outs.collab_graph_path}")
        print(f"  Metadata:    {outs.metadata_path}")
        return

    if args.cmd == "query":
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        vg = args.graphs_dir / "graphs" / "vtuber_game.gpickle"
        co = args.graphs_dir / "graphs" / "collab.gpickle"
        cfg = PredictConfig(
            top_k=int(args.top_k),
            algo=str(args.algo),
            alpha=float(args.alpha),
            collab_mix=float(args.collab_mix),
        )
        run_query(
            vtuber_game_gpickle=vg,
            collab_gpickle=co,
            ontology_path=args.ontology,
            game_tags_path=args.game_tags,
            query_tags=tags,
            cfg=cfg,
        )
        return
