from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx

from .io import load_json, load_ontology

from datetime import datetime, timezone
from .timeutils import parse_iso8601_z  # or write a tiny iso parser



@dataclass(frozen=True)
class PredictConfig:
    top_k: int = 5
    algo: str = "linear"  # linear | tag_only | social_only
    alpha: float = 0.7    # weight on tag influence vs social influence
    # which collab edge attributes to use
    collab_mix: float = 0.5  # 0..1: mix count_weight vs duration_weight
    inactive_cutoff_days: float = 90.0
    beta: float = 0.55        # bounded propagation boost (max multiplier = 1 + beta)
    lambda_eig: float = 0.70  # mix eigenvector vs weighted-degree in propagation term


include_supporting_analyses: bool = True
community_method: str = "leiden"  # leiden | louvain
eigen_max_iter: int = 500
eigen_tol: float = 1e-6


def load_last_seen(last_seen_path: Path) -> dict[str, datetime]:
    obj = load_json(last_seen_path)
    out = {}
    for k, v in obj.items():
        # v is isoformat with +00:00
        out[k] = datetime.fromisoformat(v).astimezone(timezone.utc)
    return out


def _minmax_norm(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    vmin = min(values.values())
    vmax = max(values.values())
    if vmax <= vmin:
        return {k: 0.0 for k in values}
    return {k: (v - vmin) / (vmax - vmin) for k, v in values.items()}


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0.0 else 0.0


def load_graphs(vtuber_game_gpickle: Path, collab_gpickle: Path) -> tuple[nx.Graph, nx.Graph]:
    import pickle

    with open(vtuber_game_gpickle, "rb") as f:
        B = pickle.load(f)
    with open(collab_gpickle, "rb") as f:
        C = pickle.load(f)


    return B, C


def load_game_tags(game_tags_path: Path) -> dict:
    return load_json(game_tags_path)

def tag_score_from_focus_likelihood_multiplicative(
    any_abs: dict[str, float],
    any_frac: dict[str, float],
    all_abs: dict[str, float],
    coverage: dict[str, float],
    *,
    purity_bonus: float = 0.25,     # mild specialization boost (any_frac)
    coverage_bonus: float = 1.00,   # rewards matching MORE of the query tags
    synergy_bonus: float = 1.00,    # rewards games that match ALL query tags
) -> dict[str, float]:
    """
    Multiplicative intent:
      - match vtubers who play fps OR competitive (volume)
      - prefer vtubers who cover BOTH tags (coverage)
      - strongly prefer vtubers who play games with BOTH tags simultaneously (synergy)

    score_raw = base_any
                * (1 + purity_bonus * any_frac)
                * (1 + coverage_bonus * coverage)
                * (1 + synergy_bonus * base_all)

    then minmax normalize to [0,1].
    """
    # log-compress volumes
    vol_any = {vt: math.log1p(max(0.0, v)) for vt, v in any_abs.items()}
    vol_all = {vt: math.log1p(max(0.0, v)) for vt, v in all_abs.items()}

    base_any = _minmax_norm(vol_any)
    base_all = _minmax_norm(vol_all) if vol_all else {}

    out: dict[str, float] = {}
    keys = set(base_any) | set(any_frac) | set(coverage) | set(base_all)

    for vt in keys:
        b_any = float(base_any.get(vt, 0.0))
        p = 1.0 + float(purity_bonus) * float(any_frac.get(vt, 0.0))
        c = 1.0 + float(coverage_bonus) * float(coverage.get(vt, 0.0))
        s = 1.0 + float(synergy_bonus) * float(base_all.get(vt, 0.0))
        out[vt] = b_any * p * c * s

    return _minmax_norm(out)

def compute_focus_activity_multi(
    B: nx.Graph,
    game_tags: dict,
    query_tags: list[str],
):
    """
    Extended focus activity with multiplicative semantics.

    Returns:
      any_abs[vt]   : sum weights where game matches ANY query tag
      total_abs[vt] : sum weights over all vt->game edges
      any_frac[vt]  : any_abs / total_abs
      all_abs[vt]   : sum weights where game matches ALL query tags
      coverage[vt]  : average per-tag coverage fraction
    """
    q = [t.strip() for t in query_tags if t and t.strip()]
    qset = set(q)

    any_abs = {}
    all_abs = {}
    total_abs = {}
    any_frac = {}
    coverage = {}

    per_tag_abs = {t: {} for t in q}

    for u, v, ed in B.edges(data=True):
        # Identify vtuber <-> game edge (same logic as existing code)
        if u.startswith("vt:") and v.startswith("g:"):
            vt, g = u, v
        elif v.startswith("vt:") and u.startswith("g:"):
            vt, g = v, u
        else:
            continue

        w = float(ed.get("weight") or 0.0)
        if w <= 0:
            continue

        total_abs[vt] = total_abs.get(vt, 0.0) + w

        topic_id = g[2:]  # strip "g:"
        gt = game_tags.get(topic_id)
        if not gt or gt.get("is_game") is False:
            continue

        tags = set(gt.get("tags") or [])

        # OR (any-tag match)
        if tags & qset:
            any_abs[vt] = any_abs.get(vt, 0.0) + w

        # AND (all-tags synergy)
        if qset and qset.issubset(tags):
            all_abs[vt] = all_abs.get(vt, 0.0) + w

        # Per-tag volumes (coverage)
        for t in q:
            if t in tags:
                d = per_tag_abs[t]
                d[vt] = d.get(vt, 0.0) + w

    # Fractions + coverage
    for vt, tot in total_abs.items():
        aa = any_abs.get(vt, 0.0)
        any_frac[vt] = aa / tot if tot > 0 else 0.0

        if q:
            cov = 0.0
            for t in q:
                cov += (per_tag_abs[t].get(vt, 0.0) / tot) if tot > 0 else 0.0
            coverage[vt] = cov / float(len(q))
        else:
            coverage[vt] = 0.0

    return any_abs, total_abs, any_frac, all_abs, coverage


def compute_focus_activity(
    B: nx.Graph,
    game_tags: dict,
    query_tags: list[str],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """
    focus_abs[vt] = sum weights of vt->game edges where game has any query tag
    total_abs[vt] = sum weights of all vt->game edges (regardless of tags)
    focus_frac[vt] = focus_abs / total_abs
    """
    q = set(query_tags)
    focus_abs: dict[str, float] = {}
    total_abs: dict[str, float] = {}
    focus_frac: dict[str, float] = {}

    for u, v, ed in B.edges(data=True):
        vt, g = (u, v)
        if not (isinstance(vt, str) and vt.startswith("vt:")):
            vt, g = g, u
        if not (isinstance(vt, str) and vt.startswith("vt:")):
            continue
        if not (isinstance(g, str) and g.startswith("g:")):
            continue

        w = float(ed.get("weight") or 0.0)
        if w <= 0:
            continue

        total_abs[vt] = total_abs.get(vt, 0.0) + w

        topic_id = g[2:]
        gt = game_tags.get(topic_id)
        if not gt:
            continue
        if gt.get("is_game") is False:
            continue
        tags = gt.get("tags") or []
        if any((t in q) for t in tags):
            focus_abs[vt] = focus_abs.get(vt, 0.0) + w

    for vt, tot in total_abs.items():
        fa = focus_abs.get(vt, 0.0)
        focus_frac[vt] = fa / tot if tot > 0 else 0.0

    return focus_abs, total_abs, focus_frac

import math

def tag_score_from_focus_likelihood(
    focus_abs: dict[str, float],
    focus_frac: dict[str, float],
    purity_bonus: float = 0.25,   # 0.0 = ignore purity entirely
) -> dict[str, float]:
    """
    FPS likelihood (volume-first):
      base = minmax(log1p(focus_abs))
      score = base * (1 + purity_bonus * focus_frac)

    - log1p compresses huge grinders so they don't totally dominate.
    - focus_frac gives a SMALL boost (specialists get slightly higher).
    """
    # log-compress volume
    vol = {vt: math.log1p(max(0.0, fa)) for vt, fa in focus_abs.items()}
    vol_norm = _minmax_norm(vol)

    out = {}
    keys = set(vol_norm) | set(focus_frac)
    for vt in keys:
        base = float(vol_norm.get(vt, 0.0))
        frac = float(focus_frac.get(vt, 0.0))
        out[vt] = base * (1.0 + purity_bonus * frac)
    return out



def build_vtuber_tag_profiles(
    B: nx.Graph,
    game_tags: dict,
    ontology: list[str],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """
    Returns:
      vt_tag_weights[vt][tag] = weighted preference strength for tag
      vt_total_tag_mass[vt] = total mass across all tags (for normalization / fractions)
    """
    ontology_set = set(ontology)
    vt_tag_weights: dict[str, dict[str, float]] = {}
    vt_total: dict[str, float] = {}

    for vt, g, ed in B.edges(data=True):
        # Ensure we have correct direction: vt node starts with "vt:"
        if not (isinstance(vt, str) and vt.startswith("vt:")):
            vt, g = g, vt
        if not (isinstance(vt, str) and vt.startswith("vt:")):
            continue
        if not (isinstance(g, str) and g.startswith("g:")):
            continue

        topic_id = g[2:]  # strip "g:"
        gt = game_tags.get(topic_id)
        if not gt:
            continue
        if gt.get("is_game") is False:
            continue

        tags = gt.get("tags") or []
        if not isinstance(tags, list) or not tags:
            continue

        w = float(ed.get("weight") or 0.0)
        if w <= 0:
            continue

        for t in tags:
            t = str(t)
            if t not in ontology_set:
                # ignore unknown tags
                continue
            vt_tag_weights.setdefault(vt, {})
            vt_tag_weights[vt][t] = vt_tag_weights[vt].get(t, 0.0) + w
            vt_total[vt] = vt_total.get(vt, 0.0) + w

    return vt_tag_weights, vt_total


def tag_influence_scores(
    vt_tag_weights: dict[str, dict[str, float]],
    vt_total: dict[str, float],
    query_tags: list[str],
) -> dict[str, float]:
    """
    Simple tag influence: fraction of tag-mass that lies in query tags.
      score = sum_vt(query_tag_weights) / total_tag_mass
    """
    q = set(query_tags)
    scores: dict[str, float] = {}
    for vt, tw in vt_tag_weights.items():
        num = sum(w for t, w in tw.items() if t in q)
        den = vt_total.get(vt, 0.0)
        scores[vt] = _safe_div(num, den)
    return scores


def _ensure_mixed_collab_weight(C: nx.Graph, collab_mix: float, *, out_attr: str = "w_mix") -> None:
    """Ensure each edge has a combined weight attribute used for centrality/community analyses."""
    for u, v, ed in C.edges(data=True):
        cw = float(ed.get("count_weight") or 0.0)
        dw = float(ed.get("duration_weight") or 0.0)
        ed[out_attr] = collab_mix * cw + (1.0 - collab_mix) * dw


def weighted_degree_scores(C: nx.Graph, *, weight_attr: str = "w_mix") -> dict[str, float]:
    """Weighted degree = sum of incident edge weights."""
    return {n: float(w) for n, w in C.degree(weight=weight_attr)}


def eigenvector_centrality_scores(
    C: nx.Graph,
    *,
    weight_attr: str = "w_mix",
    max_iter: int = 500,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Eigenvector centrality for undirected weighted graphs."""
    if C.number_of_nodes() == 0:
        return {}
    if C.number_of_edges() == 0:
        return {n: 0.0 for n in C.nodes()}
    try:
        return nx.eigenvector_centrality(C, weight=weight_attr, max_iter=max_iter, tol=tol)
    except Exception:
        # Fallback (slower but robust)
        try:
            return nx.eigenvector_centrality_numpy(C, weight=weight_attr)
        except Exception:
            return {n: 0.0 for n in C.nodes()}


def community_assignments(
    C: nx.Graph,
    *,
    method: str = "leiden",
    weight_attr: str = "w_mix",
    seed: int = 42,
) -> dict[str, int]:
    """
    Community detection on an undirected collaboration graph.

    - method="leiden": uses igraph + leidenalg (recommended).
    - method="louvain": uses NetworkX louvain_communities.
    """
    if C.number_of_nodes() == 0:
        return {}
    if C.number_of_edges() == 0:
        return {n: 0 for n in C.nodes()}

    method = (method or "leiden").lower().strip()
    if method == "leiden":
        try:
            import igraph as ig  # type: ignore
            import leidenalg  # type: ignore

            nodes = list(C.nodes())
            idx = {n: i for i, n in enumerate(nodes)}
            edges = [(idx[u], idx[v]) for u, v in C.edges()]
            weights = [float(C[u][v].get(weight_attr) or 0.0) for u, v in C.edges()]

            g = ig.Graph(n=len(nodes), edges=edges, directed=False)
            g.es["weight"] = weights

            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights=g.es["weight"],
                seed=seed,
            )
            memb = list(part.membership)
            return {nodes[i]: int(memb[i]) for i in range(len(nodes))}
        except Exception:
            # fall through to Louvain
            method = "louvain"

    if method == "louvain":
        try:
            from networkx.algorithms.community import louvain_communities

            comms = louvain_communities(C, weight=weight_attr, seed=seed)
            out: dict[str, int] = {}
            for cid, comm in enumerate(comms):
                for n in comm:
                    out[n] = cid
            return out
        except Exception:
            return {n: 0 for n in C.nodes()}

    # Unknown method -> default single community
    return {n: 0 for n in C.nodes()}


def _minmax_0_1(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def print_supporting_analyses(
    *,
    rows: list[dict],
    comm: dict[str, int],
    wdeg_0_1: dict[str, float],
    eig_0_1: dict[str, float],
    name_lookup: dict[str, str] | None = None,
    top_comm_k: int = 5,
    top_in_comm_k: int = 5,
) -> None:
    """
    Print supporting graph analyses under the main ranking table.

    - Community detection (Leiden)
    - Weighted degree centrality (activity / collaboration intensity)
    - Eigenvector centrality (social influence)

    Ensures English names are printed for community leaders, even if they are
    outside the top-K ranking rows.
    """

    print("\nSupporting analyses")
    print("-------------------")

    # ---------- Communities summary ----------
    from collections import Counter

    comm_counts = Counter(comm.values())
    print(f"Communities detected: {len(comm_counts)}")

    top_comms = comm_counts.most_common(top_comm_k)
    comm_summary = ", ".join(
        f"{cid} (n={cnt})" for cid, cnt in top_comms
    )
    print(f"Largest communities: {comm_summary}")

    # ---------- Build robust ID -> English name lookup ----------
    id_to_name: dict[str, str] = {}

    # 1) From rows (top-K)
    for r in rows:
        rid = r.get("node_id") or r.get("vtuber_id") or r.get("id")
        rname = r.get("english_name") or r.get("vtuber") or r.get("name")
        if rid and rname:
            id_to_name[str(rid)] = str(rname)

    # 2) From global lookup (covers non-top-K)
    if name_lookup:
        for k, v in name_lookup.items():
            if k and v:
                id_to_name.setdefault(str(k), str(v))

    # ---------- Largest community leaders ----------
    if top_comms:
        largest_cid = top_comms[0][0]
        members = [vt for vt, cid in comm.items() if cid == largest_cid]

        leaders = sorted(
            members,
            key=lambda vt: eig_0_1.get(vt, 0.0),
            reverse=True
        )[:top_in_comm_k]

        leader_names = []
        for vt in leaders:
            name = id_to_name.get(vt, vt)
            leader_names.append(
                f"{name} ({eig_0_1.get(vt, 0.0):.2f})"
            )

        if leader_names:
            print(
                f"Most influential in community {largest_cid}: "
                + ", ".join(leader_names)
            )


def social_influence_scores(
    C: nx.Graph,
    base_scores: dict[str, float],
    collab_mix: float,
) -> dict[str, float]:
    """
    Social influence = weighted neighbor average of neighbors' base_scores.
    Uses edge attrs:
      count_weight, duration_weight
    combined = mix * count + (1-mix) * duration

    Note: We normalize outgoing weights per node.
    """
    out: dict[str, float] = {}
    for vt in C.nodes():
        # If vt is isolated, social influence = 0
        nbrs = list(C.neighbors(vt))
        if not nbrs:
            out[vt] = 0.0
            continue

        weights: list[tuple[str, float]] = []
        total_w = 0.0
        for nb in nbrs:
            ed = C.get_edge_data(vt, nb) or {}
            cw = float(ed.get("count_weight") or 0.0)
            dw = float(ed.get("duration_weight") or 0.0)
            w = collab_mix * cw + (1.0 - collab_mix) * dw
            if w <= 0:
                continue
            weights.append((nb, w))
            total_w += w

        if total_w <= 0:
            out[vt] = 0.0
            continue

        s = 0.0
        for nb, w in weights:
            s += (w / total_w) * float(base_scores.get(nb, 0.0))
        out[vt] = s

    return out


def combine_scores(
    tag_scores: dict[str, float],
    social_scores: dict[str, float],
    cfg: PredictConfig,
) -> dict[str, float]:
    if cfg.algo == "tag_only":
        raw = dict(tag_scores)
    elif cfg.algo == "social_only":
        raw = dict(social_scores)
    elif cfg.algo == "linear":
        raw = {}
        keys = set(tag_scores) | set(social_scores)
        for k in keys:
            raw[k] = cfg.alpha * float(tag_scores.get(k, 0.0)) + (1.0 - cfg.alpha) * float(social_scores.get(k, 0.0))
    else:
        raise ValueError(f"Unknown algo: {cfg.algo}")
    return _minmax_norm(raw)


def rank_vtubers(
    B: nx.Graph,
    scores: dict[str, float],
    content_scores_0_1: dict[str, float],
    social_scores_0_1: dict[str, float],
    top_k: int,
    *,
    focus_abs: dict[str, float] | None = None,
    focus_frac: dict[str, float] | None = None,
    tag_cov_0_1: dict[str, float] | None = None,  # NEW
    tag_syn_0_1: dict[str, float] | None = None,  # NEW
    allowed_orgs: set[str] | None = None,
    active_vtubers: set[str] | None = None,
    wdeg_0_1: dict[str, float] | None = None,
    eig_0_1: dict[str, float] | None = None,
    comm: dict[str, int] | None = None,
) -> list[dict]:

    """
    Rank VTubers for poster-friendly output.

    - scores: final 0–1 score (already normalized)
    - content_scores_0_1 / social_scores_0_1: display-normalized to [0,1]
    - focus_abs / focus_frac: evidence columns (optional)
    - allowed_orgs: if provided, only include VTubers whose node attr 'org' is in allowed_orgs
    - active_vtubers: if provided, only include VTuber node IDs in this set
    """
    vt_nodes = [
        n for n, d in B.nodes(data=True)
        if d.get("kind") == "vtuber" and isinstance(n, str) and n.startswith("vt:")
    ]

    rows: list[dict] = []
    for vt in vt_nodes:
        if active_vtubers is not None and vt not in active_vtubers:
            continue

        d = B.nodes[vt]
        org = d.get("org")
        if allowed_orgs is not None and org not in allowed_orgs:
            continue

        fa = float((focus_abs or {}).get(vt, 0.0))
        ff = float((focus_frac or {}).get(vt, 0.0))

        rows.append({
            "vtuber": d.get("english_name") or d.get("name") or vt[3:],
            "channel_id": d.get("channel_id") or vt[3:],
            "score_0_1": float(scores.get(vt, 0.0)),
            "content_0_1": float(content_scores_0_1.get(vt, 0.0)),
            "social_0_1": float(social_scores_0_1.get(vt, 0.0)),
            "wdeg_0_1": float((wdeg_0_1 or {}).get(vt, 0.0)),
            "eig_0_1": float((eig_0_1 or {}).get(vt, 0.0)),
            "community": int((comm or {}).get(vt, 0)),
            "node_id": vt,

            # renamed focus columns
            "tag_volume": float((focus_abs or {}).get(vt, 0.0)),
            "tag_fraction": float((focus_frac or {}).get(vt, 0.0)),

            # multiplicative extensions
            "tag_cov": float((tag_cov_0_1 or {}).get(vt, 0.0)),
            "tag_syn": float((tag_syn_0_1 or {}).get(vt, 0.0)),

            "org": org,
            "suborg": d.get("suborg"),
        })


    rows.sort(key=lambda r: r["score_0_1"], reverse=True)
    return rows[:top_k]



def print_pretty_header(query_tags: list[str], cfg) -> None:
    tags = ", ".join(query_tags)
    print(f"Query tags: {tags}")
    print(f"Top-K: {cfg.top_k} | Algo: {cfg.algo} | alpha(content): {cfg.alpha:.2f} | collab_mix: {cfg.collab_mix:.2f}")
    print()

def print_table(rows: list[dict]) -> None:
    # Bottom header row
    headers = [
        "Rank",
        "VTuber",
        "Score",
        "Content",
        "Social",
        "Deg",
        "Eig",
        "Community",
        "Tag_OR",
        "Tag_AND",
    ]

    cols = [
        [str(i + 1) for i in range(len(rows))],
        [r["vtuber"] for r in rows],
        [f'{r["score_0_1"]:.3f}' for r in rows],
        [f'{r["content_0_1"]:.3f}' for r in rows],
        [f'{r["social_0_1"]:.3f}' for r in rows],
        [f'{r["wdeg_0_1"]:.3f}' for r in rows],
        [f'{r["eig_0_1"]:.3f}' for r in rows],
        [str(r["community"]) for r in rows],
        [f'{r["tag_fraction"] * 100:.1f}%' for r in rows],  # OR (absolute)
        [f'{r["tag_syn"] * 100:.1f}%' for r in rows],       # AND (absolute)
    ]

    sep = "  "

    widths = [
        max(len(h), max((len(v) for v in col), default=0))
        for h, col in zip(headers, cols)
    ]

    def fmt_row(vals: list[str]) -> str:
        return sep.join(v.ljust(w) for v, w in zip(vals, widths))

    header_line = fmt_row(headers)

    # Column start positions
    starts = []
    pos = 0
    for w in widths:
        starts.append(pos)
        pos += w + len(sep)
    total_len = len(header_line)

    # Group header line
    top_chars = list(" " * total_len)

    def overlay(label: str, c0: int, c1: int) -> None:
        left = starts[c0]
        right = starts[c1] + widths[c1]
        span = right - left
        lab = label[:span]
        off = left + max(0, (span - len(lab)) // 2)
        for i, ch in enumerate(lab):
            if 0 <= off + i < total_len:
                top_chars[off + i] = ch

    overlay("Centrality", 5, 6)
    overlay("Tag Matching", 8, 9)

    top_line = "".join(top_chars).rstrip()

    # Print
    if top_line:
        print(top_line)
    print(header_line)
    print(sep.join("─" * w for w in widths))
    for i in range(len(rows)):
        print(fmt_row([col[i] for col in cols]))

    print()
    print(
        
        "Score / Content / Social / Deg / Eig are relative (normalized across VTubers). "
        "Tag_OR and Tag_AND are absolute percentages of this VTuber’s activity."
    )







def run_query(
    *,
    vtuber_game_gpickle: Path,
    collab_gpickle: Path,
    ontology_path: Path,
    game_tags_path: Path,
    query_tags: list[str],
    cfg: PredictConfig,
) -> None:
    """
    Poster-friendly query runner.

    Produces:
      - final score (0–1, min-max normalized across included VTubers)
      - display-normalized Content and Social components (each 0–1)
      - evidence columns: FPS Vol (focus_abs) and FPS % (focus_frac)
    """
    from datetime import datetime, timezone

    ontology = load_ontology(ontology_path)
    ont_set = set(ontology)

    bad = [t for t in query_tags if t not in ont_set]
    if bad:
        raise ValueError(f"Unknown tags not in ontology: {bad}")

    # Load graphs + tags
    B, C = load_graphs(vtuber_game_gpickle, collab_gpickle)
    game_tags = load_game_tags(game_tags_path)

    # ---------------------------
    # Active-gating (optional)
    # ---------------------------
    active_vtubers: set[str] | None = None
    if getattr(cfg, "inactive_cutoff_days", None) is not None:
        artifacts_dir = vtuber_game_gpickle.parent.parent / "artifacts"

        meta = load_json(artifacts_dir / "build_metadata.json")
        now_utc = datetime.fromisoformat(meta["now_utc"]).astimezone(timezone.utc)

        last_seen = load_last_seen(artifacts_dir / "last_seen.json")
        cutoff_seconds = float(cfg.inactive_cutoff_days) * 24.0 * 3600.0

        active_vtubers = set()
        for vt, dt in last_seen.items():
            if (now_utc - dt).total_seconds() <= cutoff_seconds:
                active_vtubers.add(vt)

    # ---------------------------
    # Content scoring (likelihood)
    # ---------------------------
    any_abs, total_abs, any_frac, all_abs, coverage = compute_focus_activity_multi(
        B, game_tags, query_tags
    )

    # Absolute AND-match fraction for display only (does NOT affect scoring)
    tag_and_abs = {
        vt: (all_abs.get(vt, 0.0) / total_abs.get(vt, 1.0))
        if total_abs.get(vt, 0.0) > 0 else 0.0
        for vt in total_abs
    }


    coverage_0_1 = _minmax_norm(coverage)
    synergy_0_1 = _minmax_norm({vt: math.log1p(v) for vt, v in all_abs.items()})

    tscore_raw = tag_score_from_focus_likelihood_multiplicative(
        any_abs,
        any_frac,
        all_abs,
        coverage,
        purity_bonus=getattr(cfg, "purity_bonus", 0.25),
        coverage_bonus=getattr(cfg, "coverage_bonus", 1.0),
        synergy_bonus=getattr(cfg, "synergy_bonus", 1.0),
    )
    




    # Social influence (raw)
    sscore_raw = social_influence_scores(C, tscore_raw, cfg.collab_mix)

    # Base intent score (UN-normalized). This mirrors combine_scores() but does NOT min-max yet,
    # because we apply the bounded propagation multiplier before final normalization.
    if cfg.algo == "tag_only":
        base_raw = dict(tscore_raw)
    elif cfg.algo == "social_only":
        base_raw = dict(sscore_raw)
    elif cfg.algo == "linear":
        base_raw = {}
        keys = set(tscore_raw) | set(sscore_raw)
        for k in keys:
            base_raw[k] = cfg.alpha * float(tscore_raw.get(k, 0.0)) + (1.0 - cfg.alpha) * float(sscore_raw.get(k, 0.0))
    else:
        raise ValueError(f"Unknown algo: {cfg.algo}")

    # final_0_1 is computed after centrality (wdeg/eig) is available

    # ---------------------------
    # Filter (active / org) BEFORE display normalization
    # so min-max is computed on the same population you rank.
    # ---------------------------
    allowed_orgs = set(getattr(cfg, "org_allowlist", ())) or None

    def _keep(vt: str) -> bool:
        if active_vtubers is not None and vt not in active_vtubers:
            return False
        if allowed_orgs is not None:
            d = B.nodes.get(vt, {})
            if d.get("org") not in allowed_orgs:
                return False
        return True

    base_raw = {vt: v for vt, v in base_raw.items() if _keep(vt)}
    tscore_raw = {vt: v for vt, v in tscore_raw.items() if _keep(vt)}
    sscore_raw = {vt: v for vt, v in sscore_raw.items() if _keep(vt)}


    # ---------------------------
    # Supporting analyses (collab graph)
    # ---------------------------
    nodes_kept = set(base_raw.keys())
    C_view = C.subgraph(nodes_kept).copy()

    # Collab graph in this project is undirected (nx.Graph), so we use undirected methods.
    _ensure_mixed_collab_weight(C_view, cfg.collab_mix, out_attr="w_mix")

    wdeg_raw = weighted_degree_scores(C_view, weight_attr="w_mix")
    eig_raw = eigenvector_centrality_scores(
        C_view,
        weight_attr="w_mix",
        max_iter=getattr(cfg, "eigen_max_iter", 500),
        tol=getattr(cfg, "eigen_tol", 1e-6),
    )
    comm = community_assignments(
        C_view,
        method=getattr(cfg, "community_method", "leiden"),
        weight_attr="w_mix",
    )

    wdeg_0_1 = _minmax_0_1(wdeg_raw)
    eig_0_1 = _minmax_0_1(eig_raw)

    # Revised marketing-impact score (bounded propagation multiplier)
    beta = float(getattr(cfg, "beta", 0.30))
    lambda_eig = float(getattr(cfg, "lambda_eig", 0.70))
    final_raw = {}
    for vt, base in base_raw.items():
        net = beta * (lambda_eig * float(eig_0_1.get(vt, 0.0)) + (1.0 - lambda_eig) * float(wdeg_0_1.get(vt, 0.0)))
        final_raw[vt] = float(base) * (1.0 + net)
    final_0_1 = _minmax_norm(final_raw)

    # Display-normalize content/social to [0,1] (prettier for screenshots)
    content_0_1 = _minmax_norm(tscore_raw)
    social_0_1 = _minmax_norm(sscore_raw)

    # Poster-friendly header
    tags = ", ".join(query_tags)
    print(f"Query tags: {tags}")
    print(f"Top-K: {cfg.top_k} | Algo: {cfg.algo} | alpha(content): {cfg.alpha:.2f} | collab_mix: {cfg.collab_mix:.2f}")
    if allowed_orgs is not None:
        print(f"Org filter: {', '.join(sorted(allowed_orgs))}")
    if active_vtubers is not None:
        print(f"Active cutoff: {float(cfg.inactive_cutoff_days):.0f} days")
    print()

    rows = rank_vtubers(
        B,
        scores=final_0_1,
        content_scores_0_1=content_0_1,
        social_scores_0_1=social_0_1,
        top_k=cfg.top_k,
        focus_abs=any_abs,
        focus_frac=any_frac,
        tag_cov_0_1=coverage_0_1,   # already absolute
        tag_syn_0_1=tag_and_abs,    # absolute AND percentage
        allowed_orgs=allowed_orgs,
        active_vtubers=active_vtubers,
        wdeg_0_1=wdeg_0_1,
        eig_0_1=eig_0_1,
        comm=comm,
    )






    # Your print_table should read keys: score_0_1, content_0_1, social_0_1, fps_volume, fps_fraction
    print_table(rows)

    if getattr(cfg, "include_supporting_analyses", True):
        print_supporting_analyses(
            rows=rows,
            comm=comm,
            wdeg_0_1=wdeg_0_1,
            eig_0_1=eig_0_1,
            name_lookup={vt: (B.nodes.get(vt, {}).get("english_name") or B.nodes.get(vt, {}).get("name") or vt) for vt in nodes_kept},
        )


