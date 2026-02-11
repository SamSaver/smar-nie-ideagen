from __future__ import annotations
import math
import numpy as np
import networkx as nx
import random
import re
from typing import List, Tuple, Dict, Set, Any, Optional
from collections import defaultdict
import matplotlib.pyplot as plt
import textwrap

Triple = Tuple[str, str, str]

DISPLAY_VERB_MAP = {
    "characterise": "characterizes",
    "characterize": "characterizes",
    "correlate": "correlates with",
    "has use": "has use in",
    "give": "gives/induces",
    "need": "requires",
    "test": "is tested in",
    "pause": "pauses",
    "influence": "influences",
    "support": "supports",
    "precondition": "preconditions",
    "pretreate": "pre-treats",
    "pretreat": "pre-treats",
    "take": "takes",
    "serve": "serves as",
    "improve": "improves",
    "expect": "expects",
    "mark": "marks",
}

def _clean_for_display(s: str) -> str:
    # Keep original case as-is, just trim odd trailing punctuation/space
    s = s.strip().strip(",;:()[]{}")
    s = " ".join(s.split())
    return s

def _verbalize_rel(r: str) -> str:
    v = DISPLAY_VERB_MAP.get(r.lower().strip(), r)
    return v

def render_path_text(
    path: List[Triple],
    inline: bool = True,
    width: int = 88,
    show_indices: bool = True,
    show_hop_scores: bool = False,
    embed_func=None,
    Gp: Optional[nx.DiGraph] = None,
    Th: Optional[List[Triple]] = None,
) -> str:
    """
    Pretty-print a NIE path. If show_hop_scores=True and embed_func/Gp/Th are given,
    prints entity-dominant hop similarity used during chaining.
    """
    if not path:
        return "(empty path)"
    parts = []
    # optional hop scoring (entity-dominant)
    hop_sims = None
    if show_hop_scores and embed_func is not None and Gp is not None and Th is not None:
        label_embeds = prepare_label_embeddings(embed_func, Gp, Th)
        E, R = label_embeds["E"], label_embeds["R"]

        def ent_rel_sim(prev: Triple, nxt: Triple, ent_weight: float = 0.85):
            h1, r1, t1 = prev; h2, r2, t2 = nxt
            Eh1, Et1 = E.get(h1), E.get(t1)
            Eh2, Et2 = E.get(h2), E.get(t2)
            R1, R2   = R.get(r1), R.get(r2)
            if Eh1 is None or Et1 is None or Eh2 is None or Et2 is None or R1 is None or R2 is None:
                return None
            ent_sim = 0.5 * (cosine(Eh1, Eh2) + cosine(Et1, Et2))
            rel_sim = cosine(R1, R2)
            return ent_weight * ent_sim + (1.0 - ent_weight) * rel_sim

        hop_sims = []
        for i in range(1, len(path)):
            hop_sims.append(ent_rel_sim(path[i-1], path[i]))

    # Build inline or multiline text
    if inline:
        buf = []
        for i, (h, r, t) in enumerate(path, 1):
            h_, r_, t_ = _clean_for_display(h), _verbalize_rel(r), _clean_for_display(t)
            middle = f"--[{r_}]-->"
            seg = f"{h_} {middle} {t_}"
            if show_indices:
                seg = f"{i}:{seg}"
            buf.append(seg)
        s = "  ".join(buf)
        return "\n".join(textwrap.wrap(s, width=width))
    else:
        lines = []
        for i, (h, r, t) in enumerate(path, 1):
            h_, r_, t_ = _clean_for_display(h), _verbalize_rel(r), _clean_for_display(t)
            hop_info = ""
            if hop_sims is not None and i > 1:
                sim = hop_sims[i-2]
                hop_info = f"  (hop-sim={sim:.3f})" if sim is not None else ""
            lines.append(f"{i:>2}. {h_}  --[{r_}]-->  {t_}{hop_info}")
        return "\n".join(lines)

def render_sn_fn_summary(e: str, SN: nx.DiGraph, FN: nx.DiGraph, top_k: int = 3) -> str:
    # SN: e -> top in-degree nodes;  FN: top out-degree nodes -> e
    sn_children = [n for n in SN.successors(e)]
    fn_parents  = [n for n in FN.predecessors(e)]
    sn_show = ", ".join(_clean_for_display(x) for x in sn_children[:top_k])
    fn_show = ", ".join(_clean_for_display(x) for x in fn_parents[:top_k])
    return f"SN: {e} → [{sn_show}]\n  FN: [{fn_show}] → {e}"

def render_linear_graph(G: nx.DiGraph) -> str:
    if G.number_of_nodes() == 0: return "(empty)"
    # find the start (in-degree==0) to print left->right
    starts = [n for n in G.nodes() if G.in_degree(n) == 0]
    s = starts[0] if starts else list(G.nodes())[0]
    # linear walk
    order = [s]; cur = s
    while True:
        outs = list(G.successors(cur))
        if not outs: break
        cur = outs[0]; order.append(cur)
    parts = []
    for i in range(len(order)-1):
        u, v = order[i], order[i+1]
        r = G.edges[u, v].get("rel", "")
        parts.append(f"{_clean_for_display(u)} --[{_verbalize_rel(r)}]--> {_clean_for_display(v)}")
    return "\n".join(parts)

def draw_path_matplotlib(
    path: List[Triple],
    figsize=(8, 2.2),
    title: Optional[str] = None,
    node_color="#4C78A8",
    edge_color="#555",
    rel_color="#333",
    tight=True,
):
    """
    Quick NetworkX drawing of a linear path with relation labels.
    Keeps it compact for slides/snippets.
    """
    if not path:
        print("(empty path)")
        return
    G = nx.DiGraph()
    # Add nodes in walk order
    nodes = []
    nodes.append(path[0][0])
    for (_, _, t) in path:
        nodes.append(t)
    # Dedup preserving order
    seen = set(); ordered_nodes = []
    for n in nodes:
        if n not in seen:
            ordered_nodes.append(n); seen.add(n)
    for n in ordered_nodes:
        G.add_node(n, label=_clean_for_display(n))
    # Edges
    for (h, r, t) in path:
        G.add_edge(h, t, rel=_verbalize_rel(r))

    # Simple linear layout left->right
    pos = {n: (i, 0) for i, n in enumerate(ordered_nodes)}
    plt.figure(figsize=figsize)
    nx.draw(G, pos, with_labels=True,
            labels={n: G.nodes[n].get("label", "NA") for n in G.nodes},
            node_color=node_color, edge_color=edge_color,
            font_size=9, node_size=1400, arrows=True, arrowsize=18)
    # edge labels
    elabs = {(u, v): d.get("rel", "") for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=elabs, font_color=rel_color, font_size=8)
    if title:
        plt.title(title, fontsize=10)
    if tight:
        plt.tight_layout()
    plt.show()

def path_metrics(path: List[Triple]) -> Dict[str, Any]:
    """Tiny diagnostics: length, unique nodes, continuity sanity check."""
    if not path:
        return {"len": 0, "uniq_nodes": 0, "continuity": 0.0}
    nodes = [path[0][0]] + [t for (_, _, t) in path]
    uniq_nodes = len(set(nodes))
    continuity = 0.0
    k = 0
    for i in range(1, len(path)):
        cont = (path[i-1][2] == path[i][0]) or (path[i-1][0] == path[i][2])
        continuity += 1.0 if cont else 0.0
        k += 1
    continuity = continuity / k if k else 1.0
    return {"len": len(path), "uniq_nodes": uniq_nodes, "continuity": continuity}

# Build unique normalized vocabularies
def build_norm_map(items: List[str]) -> Tuple[List[str], Dict[str, int]]:
    idx_of_norm: Dict[str, int] = {}
    norm_list: List[str] = []
    for s in items:
        ns = norm(s)
        if ns not in idx_of_norm:
            idx_of_norm[ns] = len(norm_list)
            norm_list.append(ns)
    return norm_list, idx_of_norm

def render_nie_result(
    res: Dict[str, Any],
    idx: int,
    Gp: Optional[nx.DiGraph] = None,
    Th: Optional[List[Triple]] = None,
    embed_func=None,
    show_hop_scores: bool = False,
    show_plot: bool = False,
) -> None:
    """Console-friendly one-stop render for a single NIE result."""
    e = res["e"]
    path = res["path"]
    SN  = res.get("SN_graph"); FN = res.get("FN_graph")
    s_sn = res.get("score_SN", 0.0); s_fn = res.get("score_FN", 0.0); s = res.get("score", 0.0)

    print(f"[{idx}] seed={e}  score={s:.3f} (SN={s_sn:.3f}, FN={s_fn:.3f})")
    print("  Path:")
    print("  " + render_path_text(
        path, inline=False,
        show_hop_scores=show_hop_scores and (embed_func is not None and Gp is not None and Th is not None),
        embed_func=embed_func, Gp=Gp, Th=Th
    ).replace("\n", "\n  "))
    pm = path_metrics(path)
    print(f"  Path metrics: length={pm['len']}, uniq_nodes={pm['uniq_nodes']}, continuity={pm['continuity']:.2f}")
    if SN is not None and FN is not None:
        print("  " + render_sn_fn_summary(e, SN, FN))
    print("  SN_linear:")
    print("  " + render_linear_graph(res["SN_linear"]).replace("\n", "\n  "))
    print("  FN_linear:")
    print("  " + render_linear_graph(res["FN_linear"]).replace("\n", "\n  "))
    # TODO: Show_plot has errors
    # if show_plot:
    #     draw_path_matplotlib(path, title=f"seed={e} score={s:.3f}")

def norm(x: str) -> str:
    """Light normalization for labels to stabilize embeddings.
    Lowercase, collapse spaces, trim leading/trailing simple punctuation.
    """
    x = x.strip().lower()
    x = re.sub(r"\s+", " ", x)
    x = x.strip(",.;:()[]{}'\"")
    return x


def embed_texts(embed_func, items: List[str]) -> np.ndarray:
    if not items:
        return np.zeros((0, 0), dtype=np.float32)
    return embed_func(items, normalize=True)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    # a,b are 1d, already L2-normalized by embed_func
    return float(np.dot(a, b))

def compute_node_weights_on_Th(G_th: nx.MultiDiGraph, nodes: List[str]) -> Dict[str, Dict[str, int]]:
            res = {}
            for n in nodes:
                in_w = G_th.in_degree(n)
                out_w = G_th.out_degree(n)
                res[n] = {"in": int(in_w), "out": int(out_w)}
            return res

def _make_linear_chain_from_nodes(
    nodes: List[str],
    G_template: nx.DiGraph,
    order_rel: str = "order_link"
) -> nx.DiGraph:
    """
    Build a linear chain graph from an ordered list of node ids.
    If a real edge exists between consecutive nodes in G_template, reuse its relation;
    otherwise insert an 'order_link' edge.
    """
    L = nx.DiGraph()
    for n in nodes:
        L.add_node(n, label=G_template.nodes[n].get("label", n) if G_template.has_node(n) else n)
    for i in range(len(nodes) - 1):
        u, v = nodes[i], nodes[i+1]
        if G_template.has_edge(u, v):
            r = G_template.edges[u, v].get("rel", order_rel)
        else:
            r = order_rel
        L.add_edge(u, v, rel=r)
    return L

def linearize_sn_fn_for_e(
    e: str,
    SN: nx.DiGraph,
    FN: nx.DiGraph,
    G_weight_ref: nx.DiGraph,
    sn_order_by: str = "in",   # "in" or "out"
    fn_order_by: str = "out",  # "in" or "out"
) -> Tuple[nx.DiGraph, nx.DiGraph]:
    """
    Reconstruct SN and FN into linear chains as per the paper:
    - SN: e -> n1 -> n2 -> ...    (order by chosen degree; default 'in')
    - FN: n1 -> n2 -> ... -> e    (order by chosen degree; default 'out')
    Degree is computed on G_weight_ref (your local induced H for stability).
    """
    # Collect SN children and FN parents
    sn_children = list(SN.successors(e))
    fn_parents  = list(FN.predecessors(e))

    # Sort by requested degree on the reference graph
    def deg_key(n: str, mode: str) -> int:
        if mode == "in":
            return int(G_weight_ref.in_degree(n))
        if mode == "out":
            return int(G_weight_ref.out_degree(n))
        return int(G_weight_ref.degree(n))

    sn_children.sort(key=lambda n: (-deg_key(n, sn_order_by), n))
    fn_parents.sort(key=lambda n: (-deg_key(n, fn_order_by), n))

    # Build linear sequences
    sn_nodes = [e] + sn_children
    fn_nodes = fn_parents + [e]

    # Use the star graphs themselves as templates to preserve any real edge rels
    SN_linear = _make_linear_chain_from_nodes(sn_nodes, SN)
    FN_linear = _make_linear_chain_from_nodes(fn_nodes, FN)
    return SN_linear, FN_linear