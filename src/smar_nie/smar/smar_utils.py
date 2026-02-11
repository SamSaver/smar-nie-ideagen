import networkx as nx
import numpy as np
from collections import deque
from typing import Dict, List, Tuple, Callable, Optional

SYN = {"order_link","sn_link","fn_link"}
GEN = {"be","is","are","include","includes","has","have","contain","consist of","exist","occur","use of"}
ANALOGY_TAGS = {"ANALOGY", "ANALOGY_BRIDGE", "ANALOGY_SYNTH"}
SYNTHETIC_RELS = {"order_link", "sn_link", "fn_link"}

def _edge_source_to_tags(src_field) -> List[str]:
    if isinstance(src_field, set):
        return sorted(list(src_field))
    if isinstance(src_field, str) and src_field:
        return [src_field]
    return []

def _node_label(G: nx.DiGraph, n: str) -> str:
    return str(G.nodes[n].get("label", n))

def to_ordered_nodes(G: nx.DiGraph):
        # Freeze node order once so all matrices align
        return list(G.nodes())

def adjacency(G: nx.DiGraph, nodes):
        n = len(nodes)
        idx = {u:i for i,u in enumerate(nodes)}
        A = np.zeros((n, n), dtype=np.float32)
        for u,v in G.edges():
            A[idx[u], idx[v]] = 1.0
        return A

def extract_analogy_edges(G: nx.DiGraph) -> List[Tuple[str, str, str, str]]:
    """
    Returns (u_label, v_label, rel, src_tag) for edges whose provenance includes ANALOGY*.
    Skips NIE scaffolding rels unless tag is ANALOGY_SYNTH.
    """
    seen = set(); out = []
    for u, v, d in G.edges(data=True):
        tags = _edge_source_to_tags(d.get("source"))
        if not tags: continue
        if not any(tag in ANALOGY_TAGS for tag in tags): continue
        rel = d.get("rel", "rel")
        if rel in SYNTHETIC_RELS and "ANALOGY_SYNTH" not in tags:  # ignore pure scaffolding
            continue
        u_lbl, v_lbl = _node_label(G, u), _node_label(G, v)
        for tag in tags:
            if tag in ANALOGY_TAGS:
                key = (u_lbl, v_lbl, rel, tag)
                if key not in seen:
                    seen.add(key); out.append(key)
    return out

def greedy_one_to_one(X: np.ndarray, src_nodes: List[str], ga_nodes: List[str],
                        t_node: float = 0.75, topk_per_src: int = 8) -> Dict[str, str]:
        n, m = X.shape
        # candidate list per src
        cand = []
        for i in range(n):
            order = np.argsort(-X[i])[:topk_per_src]
            cand.append([j for j in order if X[i, j] >= t_node])
        # order src by best score
        key = lambda i: (X[i, cand[i][0]] if cand[i] else -1e9)
        src_order = sorted(range(n), key=key, reverse=True)
        used = set()
        mapping = {}
        for i in src_order:
            for j in cand[i]:
                if j not in used:
                    mapping[src_nodes[i]] = ga_nodes[j]
                    used.add(j)
                    break
        return mapping

def _shortest_path_within_k(G: nx.DiGraph, s: str, t: str, k: int, allow_rev=True) -> List[Tuple[str,str,dict]]:
    """Return edge list along a shortest path from s to t with length <= k; empty if none."""
    if s == t:
        return []
    parent = {s: None}
    q = deque([s])
    depth = {s:0}
    found = False
    last = None
    while q and not found:
        u = q.popleft()
        if depth[u] >= k:  # stop expanding beyond k
            continue
        # directed neighbors; optionally add predecessors as reverse continuity
        nxts = list(G.successors(u)) + (list(G.predecessors(u)) if allow_rev else [])
        for v in nxts:
            if v in parent: 
                continue
            parent[v] = u
            depth[v] = depth[u] + 1
            if v == t:
                found = True; last = v; break
            q.append(v)
    if not found:
        return []
    # reconstruct node path t <- ... <- s
    nodes = []
    v = last
    while v is not None:
        nodes.append(v); v = parent[v]
    nodes.reverse()
    # turn into directed edges with attributes from whichever orientation exists
    edges = []
    for i in range(len(nodes)-1):
        a, b = nodes[i], nodes[i+1]
        if G.has_edge(a, b):
            edges.append((a, b, G[a][b]))
        elif G.has_edge(b, a):
            edges.append((b, a, G[b][a]))
        else:
            # should not happen because BFS walked adjacency
            edges.append((a, b, {}))
    return edges