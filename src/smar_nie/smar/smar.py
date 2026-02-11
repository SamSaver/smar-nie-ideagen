import numpy as np
import networkx as nx
import torch
import json
import pickle
from pathlib import Path
import typer
from smar_nie.utils.azure import _make_client, make_azure_embed_func
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple, Callable, Optional, Any
import networkx as nx
from networkx.algorithms import isomorphism as iso

import pygmtools as pygm
pygm.BACKEND = 'pytorch'   # required for GENN-A* neural heuristic
from pygmtools.neural_solvers import genn_astar

from smar_nie.smar.smar_utils import (
    to_ordered_nodes, 
    adjacency,
    SYN,
    GEN,
    greedy_one_to_one,
    _shortest_path_within_k,
    extract_analogy_edges
)


class G1Builder:
    def __init__(self, sink_graph: nx.DiGraph, fountain_graph: nx.DiGraph, model_embeddings):
        self.snG = sink_graph
        self.fnG = fountain_graph
        self.model_embeddings = model_embeddings

    def struct36_features(self, nodes, embed_func=None):
        X = []
        
        if embed_func:
            vecs = embed_func(nodes, normalize=True)
            vecs = [vec[:36] for vec in vecs]
            return np.vstack(vecs).astype(np.float32)
        else:
            for u in nodes:
                vec = self.model_embeddings[u]
                if vec.size > 36:
                    vec = vec[:36]
                X.append(vec)
            return np.vstack(X).astype(np.float32)

    def build_genn_inputs(self):
        sn_nodes = to_ordered_nodes(self.snG)
        fn_nodes = to_ordered_nodes(self.fnG)
        A1 = adjacency(self.snG, sn_nodes)
        A2 = adjacency(self.fnG, fn_nodes)
        F1 = self.struct36_features(sn_nodes)  # (n1, 36)
        F2 = self.struct36_features(fn_nodes)  # (n2, 36)
        # Add batch dimension for pygmtools: (1, n, d) and (1, n, n)
        feat1 = torch.from_numpy(F1).unsqueeze(0)
        feat2 = torch.from_numpy(F2).unsqueeze(0)
        A1_t  = torch.from_numpy(A1).unsqueeze(0)
        A2_t  = torch.from_numpy(A2).unsqueeze(0)
        # TODO: Unbatched dimension because facing error if using the above one
        # feat1 = torch.from_numpy(F1)
        # feat2 = torch.from_numpy(F2)
        # A1_t  = torch.from_numpy(A1)
        # A2_t  = torch.from_numpy(A2)
        return (sn_nodes, fn_nodes, feat1, feat2, A1_t, A2_t)

    def neural_match(self, pretrain='AIDS700nef'):
        sn_nodes, fn_nodes, feat1, feat2, A1, A2 = self.build_genn_inputs()
        # Returns a (1, n1, n2) doubly‑stochastic matrix (soft permutation)
        X = genn_astar(feat1, feat2, A1, A2, pretrain=pretrain, beam_width=5, trust_fact=1)  # backend='pytorch' set earlier
        # TODO: batched version commented
        X = X.squeeze(0).detach().cpu().numpy()                  # (n1, n2)

        # if hasattr(X, "detach"):  # tensor
        #         X = X.detach().cpu().numpy()

        # Turn into a hard permutation with Hungarian on -X
        r, c = linear_sum_assignment(-X)
        # r are indices in sn_nodes, c are indices in fn_nodes
        mapping = {sn_nodes[i]: fn_nodes[j] for i, j in zip(r, c)}
        return mapping, X

    def derive_edit_ops(self, mapping: dict, conf: np.ndarray, min_conf: float = 0.0):
        sn_to_fn = {u:v for u,v in mapping.items() if conf[list(self.snG.nodes()).index(u),
                                                        list(self.fnG.nodes()).index(v)] >= min_conf}
        used_fn = set(sn_to_fn.values())
        # Nodes to delete (unmatched in fn)
        del_nodes = [u for u in self.snG.nodes() if u not in sn_to_fn]
        # Nodes to insert (fn-only)
        ins_nodes = [v for v in self.fnG.nodes() if v not in used_fn]
        # Edge edits: compare edges under the alignment
        edge_del = []
        edge_ins = []
        inv_map  = {v:u for u,v in sn_to_fn.items()}
        for u,v in self.snG.edges():
            if u in sn_to_fn and v in sn_to_fn:
                u2, v2 = sn_to_fn[u], sn_to_fn[v]
                if not self.fnG.has_edge(u2, v2):
                    edge_del.append((u,v))
            else:
                edge_del.append((u,v))
        for u2,v2 in self.fnG.edges():
            # If both endpoints have preimages in snG but edge absent in snG, we must insert
            if u2 in inv_map and v2 in inv_map:
                u1, v1 = inv_map[u2], inv_map[v2]
                if not self.snG.has_edge(u1, v1):
                    edge_ins.append((u1, v1, self.fnG[u2][v2]))
            else:
                # at least one endpoint is new; we will insert after nodes exist
                edge_ins.append((u2, v2, self.fnG[u2][v2]))  # mark in fn-space
        return del_nodes, ins_nodes, edge_del, edge_ins

    def apply_edits(self, mapping: dict, X: np.ndarray) -> nx.DiGraph:
        newG = self.snG.copy()
        del_nodes, ins_nodes, edge_del, edge_ins = self.derive_edit_ops(mapping, X)
        # Delete nodes & edges
        newG.remove_edges_from(edge_del)
        for u in del_nodes:
            if u in newG:
                newG.remove_node(u)
        # Insert missing nodes (use fn attributes if any)
        for v in ins_nodes:
            newG.add_node(v, **self.fnG.nodes[v])
        # Rebuild mapping after deletions/insertions
        # For edges that were specified in fn-space (when new nodes), add them directly by fn labels
        for e in edge_ins:
            u, v, attr = e
            if u in newG and v in newG:
                # If attr came from fnG, preserve 'rel' if present
                rel = attr.get('rel') if isinstance(attr, dict) else attr
                newG.add_edge(u, v, **(attr if isinstance(attr, dict) else {'rel': rel}))
        return newG

    def build_newG1(self, pretrain='AIDS700nef'):
        mapping, X = self.neural_match(pretrain=pretrain)
        newG1 = self.apply_edits(mapping, X)
        return newG1, mapping, X


class EmbedCache:
    def __init__(self, embed_func: Callable[[List[str], bool], np.ndarray], prompt_text: str):
        self.embed = embed_func
        self.prompt = prompt_text
        self._cache: Dict[str, np.ndarray] = {}

    def node_vec(self, label: str) -> np.ndarray:
        """Contextual node embedding: Enc(prompt + ' ' + label), L2-normalized."""
        key = f"n|{label}"
        if key in self._cache:
            return self._cache[key]
        v = self.embed([f"{self.prompt} {label}"], normalize=True)[0]
        self._cache[key] = v
        return v

    def rel_vec(self, rel: str) -> np.ndarray:
        """Contextual relation embedding (optional): Enc(prompt + ' ' + rel)."""
        key = f"r|{rel}"
        if key in self._cache:
            return self._cache[key]
        v = self.embed([f"{self.prompt} {rel}"], normalize=True)[0]
        self._cache[key] = v
        return v

def cos(u: np.ndarray, v: np.ndarray) -> float:
    # rows already normalized by embed_func; dot = cosine
    return float(np.dot(u, v))

# smar_stage2.py
class SMAR:
    def __init__(
            self, 
            Ga: nx.DiGraph,
            embed_func: Callable,
            task_context: str,
            model_embeddings,
            T_node: float = 0.75,
            edge_cover_min: float = 0.50,
            topk_per_src: int = 8,
            synthetic_hop_k: int = 2,
            graph_for_text: str = "extended"
    ):
        self.Ga = Ga
        self.embed_func = embed_func
        self.task_context = task_context
        self.model_embeddings = model_embeddings
        self.T_node = T_node
        self.edge_cover_min = edge_cover_min
        self.topk_per_src = topk_per_src
        self.synthetic_hop_k = synthetic_hop_k
        self.graph_for_text = graph_for_text
        self.G_src = None
        self.ec = EmbedCache(embed_func, self.task_context)
        self.Ga_pruned = None

    def build_prompt_relevant_ga(self, keep_ratio: float = 0.6, min_sim: float = 0.40) -> nx.DiGraph:
        nodes = list(self.Ga.nodes())
        labels = [self.Ga.nodes[n].get("label", str(n)) for n in nodes]
        # prompt relevance ≈ cos(Enc(prompt ⊕ label), Enc(prompt))
        v_prompt = self.ec.node_vec("")  # Enc(prompt + ' ') (works since we always prepend prompt)
        # we embed in mini-batches via cache to avoid repeated calls
        V = np.vstack([self.ec.node_vec(lbl) for lbl in labels])
        sims = (V @ v_prompt.reshape(-1, 1)).ravel()

        k = max(1, int(len(nodes) * keep_ratio))
        order = np.argsort(-sims)
        kept = [nodes[i] for i in order if sims[i] >= min_sim][:k]
        if not kept: kept = [nodes[i] for i in order[:k]]
        H = self.Ga.subgraph(kept).copy()
        # Optional cleanup: drop isolated nodes
        for n in list(H.nodes()):
            if H.degree(n) == 0:
                H.remove_node(n)
        return H

    def contextual_node_matrix(self, G: nx.DiGraph) -> Tuple[List[str], np.ndarray]:
        ns = list(G.nodes())
        V = np.vstack([self.ec.node_vec(G.nodes[n].get("label", str(n))) for n in ns]) if ns else np.zeros((0,0), np.float32)
        return ns, V

    def coverage_with_synthetic_hops(
        self,
        f: Dict[str, str],
        synthetic: Tuple[str, ...] = ("order_link","sn_link","fn_link"),
        hop_k: int = 2,          # <= 2 hops counts as covered
        allow_rev: bool = True   # direction relaxed for synthetic
    ) -> float:
        """
        Structural coverage gate:
        - For synthetic edges in G_src, count as covered if dist_Ga(f(u), f(v)) <= hop_k
        (direction ignored if allow_rev=True).
        - For real relations, require a direct edge in Ga (direction relaxed if allow_rev=True).
        """
        if not f: return 0.0
        tot = ok = 0

        # Precompute a small k-hop reachability map for speed
        # For small graphs, BFS on demand is fine; leaving simple for clarity
        for u, v, d in self.G_src.edges(data=True):
            if u not in f or v not in f:
                continue
            tot += 1
            r = d.get("rel", "")
            u2, v2 = f[u], f[v]

            if r in synthetic:
                # BFS up to hop_k from u2 (and, if allowed, also from v2)
                def within_k(src, tgt):
                    if src == tgt: return True
                    frontier = {src}
                    seen = {src}
                    for _ in range(hop_k):
                        nxt = set()
                        for x in frontier:
                            nxt.update(self.Ga_pruned.successors(x))
                            if allow_rev:
                                nxt.update(self.Ga_pruned.predecessors(x))
                        nxt -= seen
                        if tgt in nxt: return True
                        if not nxt: break
                        seen |= nxt
                        frontier = nxt
                    return False

                if within_k(u2, v2):
                    ok += 1
            else:
                # real relation: require direct edge (direction relaxed if allow_rev)
                if self.Ga_pruned.has_edge(u2, v2) or (allow_rev and self.Ga_pruned.has_edge(v2, u2)):
                    ok += 1

        return (ok / tot) if tot else 0.0

    def _vf2_ctx_best(
        self,
        t_node: float = 0.72,       # contextual node threshold
        t_rel: float  = 0.40,       # contextual relation threshold if you use rel vectors later
        synthetic: Tuple[str, ...] = ("order_link","sn_link","fn_link")
    ) -> Optional[Dict[str, str]]:
        """
        Try VF2 directed, then reversed-directed (swap src edges), then undirected.
        Return the best mapping by mean node similarity.
        """
        def _node_sim(u_lbl, v_lbl) -> float:
            return float(np.dot(self.ec.node_vec(u_lbl), self.ec.node_vec(v_lbl)))

        def _make_matchers(Gs, Gt, directed=True):
            # Prepare node/edge match
            def node_match(a, b):
                u_lbl = a.get('label', a.get('name'))
                v_lbl = b.get('label', b.get('name'))
                return _node_sim(u_lbl, v_lbl) >= t_node

            def edge_match(ea, eb):
                # If source edge is synthetic, accept any relation in Ga
                ra = ea.get('rel', 'rel')
                if ra in synthetic:
                    return True
                # Optional: real relation compatibility — keep loose or add contextual rel sim
                rb = eb.get('rel', 'rel')
                if ra == rb:
                    return True
                # If we maintain contextual relation vectors with ec.rel_vec, you can add:
                # return float(np.dot(ec.rel_vec(ra), ec.rel_vec(rb))) >= t_rel
                return True

            if directed:
                return iso.DiGraphMatcher(Gt, Gs, node_match=node_match, edge_match=edge_match)
            else:
                return iso.GraphMatcher(Gt.to_undirected(), Gs.to_undirected(),
                                        node_match=node_match, edge_match=edge_match)

        # 1) Directed
        GM = _make_matchers(self.G_src, self.Ga_pruned, directed=True)
        sols = list(GM.subgraph_isomorphisms_iter())
        # 2) Reverse-directed (swap src edge directions)
        if not sols:
            G_rev = nx.DiGraph()
            for n,d in self.G_src.nodes(data=True): G_rev.add_node(n, **d)
            for u,v,d in self.G_src.edges(data=True): G_rev.add_edge(v, u, **d)
            GM2 = _make_matchers(G_rev, self.Ga_pruned, directed=True)
            sols = list(GM2.subgraph_isomorphisms_iter())
        # 3) Undirected
        if not sols:
            GM3 = _make_matchers(self.G_src, self.Ga_pruned, directed=False)
            sols = list(GM3.subgraph_isomorphisms_iter())
        if not sols:
            return None

        # Score solutions by mean node similarity
        def sol_score(m):
            # m is Ga_node -> src_node
            sims = []
            for g, s in m.items():
                u_lbl = self.G_src.nodes[s].get('label', s)
                v_lbl = self.Ga_pruned.nodes[g].get('label', g)
                sims.append(_node_sim(u_lbl, v_lbl))
            return float(np.mean(sims)) if sims else 0.0

        best = max(sols, key=sol_score)
        # invert to src->ga
        return {s: g for g, s in best.items()}

    def _top_prompt_neighbors(self, node: str, topk=6) -> List[Tuple[str,str,dict,float]]:
        """Return [(u,v,edata,score)] for edges touching node, scored by prompt-based node relevance."""
        v_prompt = self.ec.node_vec("")
        def score(lbl): return float(np.dot(self.ec.node_vec(lbl), v_prompt))
        cands = []
        for u, v, d in self.Ga_pruned.out_edges(node, data=True):
            lbl = self.Ga_pruned.nodes[v].get("label", v)
            if d.get("rel","rel") in GEN|SYN: 
                continue
            cands.append((u, v, d, score(lbl)))
        for u, v, d in self.Ga_pruned.in_edges(node, data=True):
            lbl = self.Ga_pruned.nodes[u].get("label", u)
            if d.get("rel","rel") in GEN|SYN:
                continue
            cands.append((u, v, d, score(lbl)))
        cands.sort(key=lambda x: -x[3])
        return cands[:topk]

    def must_materialize_interpolation(
        self,
        mapping: Dict[str,str],
        hop_ladder = (2,3,4),
        bridge_topk = 6
    ) -> nx.DiGraph:
        """
        For each synthetic edge (u->v) in src:
        1) try path-lift with hop ladder (2,3,4)
        2) else try neighbor-bridge: pick one neighbor from f(u) and one from f(v) that best 'meet'
        3) else add synthetic 'analogy_inferred' edge directly between u and v
        """
        H = self.G_src.copy()
        inv = {g:s for s,g in mapping.items()}

        def add_ga_edge(a, b, d):
            s1 = inv.get(a, a); s2 = inv.get(b, b)
            if s1 not in H:
                H.add_node(s1, label=self.Ga_pruned.nodes[a].get('label', s1), origin='ANALOGY_PATH')
            if s2 not in H:
                H.add_node(s2, label=self.Ga_pruned.nodes[b].get('label', s2), origin='ANALOGY_PATH')
            if not H.has_edge(s1, s2):
                H.add_edge(s1, s2, rel=d.get('rel','rel'), source={'ANALOGY'})

        for u, v, d in self.G_src.edges(data=True):
            r = d.get('rel','')
            if r not in SYN: 
                # real source relations can keep old behavior (optional)
                continue
            if u not in mapping or v not in mapping:
                continue
            a, b = mapping[u], mapping[v]

            # 1) try path-lift with hop ladder
            imported = False
            for k in hop_ladder:
                path_edges = _shortest_path_within_k(self.Ga_pruned, a, b, k, allow_rev=True)
                if path_edges:
                    for (x, y, edata) in path_edges:
                        # skip generic edges
                        if edata.get('rel','rel') in GEN|SYN: 
                            continue
                        add_ga_edge(x, y, edata)
                    imported = True
                    break

            if imported:
                continue

            # 2) neighbor-bridge: pick one neighbor from a and one from b and connect via the better direction
            Na = self._top_prompt_neighbors(a, topk=bridge_topk)
            Nb = self._top_prompt_neighbors(b, topk=bridge_topk)
            # try a->x and x->b (or reversed)
            best = None
            # build an index for quick edge existence
            has = lambda p,q: self.Ga_pruned.has_edge(p,q) or self.Ga_pruned.has_edge(q,p)
            for (ua, va, da, sa) in Na:
                x = va if ua == a else ua
                for (ub, vb, db, sb) in Nb:
                    y = ub if vb == b else vb
                    # If x==y, even better: one shared neighbor
                    if x == y:
                        best = ('shared', x, da if ua==a else db, sa+sb); break
                    # else check if x and b connect or a and y connect
                    if has(x, b):
                        best = ('x_to_b', (a,x,b), da, sa+sb); break
                    if has(a, y):
                        best = ('a_to_y', (a,y,b), db, sa+sb); break
                if best: break

            if best:
                tag = {'source': {'ANALOGY_BRIDGE'}}
                if best[0] == 'shared':
                    x = best[1]
                    # connect a->x and x->b if exist
                    if self.Ga_pruned.has_edge(a, x): add_ga_edge(a, x, {**self.Ga_pruned[a][x], **tag})
                    elif self.Ga_pruned.has_edge(x, a): add_ga_edge(x, a, {**self.Ga_pruned[x][a], **tag})
                    if self.Ga_pruned.has_edge(x, b): add_ga_edge(x, b, {**self.Ga_pruned[x][b], **tag})
                    elif self.Ga_pruned.has_edge(b, x): add_ga_edge(b, x, {**self.Ga_pruned[b][x], **tag})
                else:
                    a_, mid, b_ = best[1]
                    if self.Ga_pruned.has_edge(a_, mid): add_ga_edge(a_, mid, {**self.Ga_pruned[a_][mid], **tag})
                    elif self.Ga_pruned.has_edge(mid, a_): add_ga_edge(mid, a_, {**self.Ga_pruned[mid][a_], **tag})
                    if self.Ga_pruned.has_edge(mid, b_): add_ga_edge(mid, b_, {**self.Ga_pruned[mid][b_], **tag})
                    elif self.Ga_pruned.has_edge(b_, mid): add_ga_edge(b_, mid, {**self.Ga_pruned[b_][mid], **tag})
                continue

            # 3) synthetic direct analogical edge as last resort
            if not H.has_edge(u, v):
                H.add_edge(u, v, rel='analogy_inferred', source={'ANALOGY_SYNTH'})

        return H

    def path_lift_interpolation(
        self,
        f: Dict[str, str],
        hop_k: int = 2,
        synthetic: Tuple[str, ...] = ("order_link","sn_link","fn_link"),
        allow_rev: bool = True
    ) -> nx.DiGraph:
        """
        For every source edge (u->v):
        - If rel is synthetic, find a shortest path in Ga between f(u) and f(v) with length <= hop_k,
            and import those Ga edges (with their 'rel') into the source graph.
        - If rel is real, keep existing behavior (direct edge import if present).
        """
        H = self.G_src.copy()
        inv = {g:s for s,g in f.items()}
        for u, v, d in self.G_src.edges(data=True):
            if u not in f or v not in f:
                continue
            r = d.get('rel', '')
            u2, v2 = f[u], f[v]

            if r in synthetic:
                # shortest path up to hop_k (direction can be relaxed for scaffold)
                def _neighbors(x):
                    for y in self.Ga_pruned.successors(x): yield x, y
                    if allow_rev:
                        for y in self.Ga_pruned.predecessors(x): yield y, x

                # BFS for shortest path
                from collections import deque
                parent = {u2: None}
                q = deque([u2])
                found = False
                while q and not found:
                    x = q.popleft()
                    # stop expansion when depth > hop_k
                    # we track depth by walking parent pointers if needed
                    for a,b in _neighbors(x):
                        if a != x: continue
                        if b in parent: continue
                        # depth guard
                        depth = 0
                        t = x
                        while t is not None:
                            depth += 1; t = parent[t]
                        if depth > hop_k: 
                            continue
                        parent[b] = x
                        if b == v2:
                            found = True; break
                        q.append(b)

                if found:
                    # reconstruct path v2 <- ... <- u2
                    path_nodes = []
                    t = v2
                    while t is not None:
                        path_nodes.append(t)
                        t = parent[t]
                    path_nodes.reverse()
                    # import edges along the path
                    for i in range(len(path_nodes)-1):
                        a, b = path_nodes[i], path_nodes[i+1]
                        # pick direction from Ga if it exists; otherwise flip
                        if self.Ga_pruned.has_edge(a, b):
                            rel = self.Ga_pruned[a][b].get('rel', 'rel')
                            s1, s2 = inv.get(a, a), inv.get(b, b)
                        else:
                            rel = self.Ga_pruned[b][a].get('rel', 'rel')
                            s1, s2 = inv.get(b, b), inv.get(a, a)
                        # both ends might be unmapped (intermediate analogy nodes): add them as new
                        if s1 not in H:
                            H.add_node(s1, label=self.Ga_pruned.nodes[a].get('label', s1), origin='ANALOGY_PATH')
                        if s2 not in H:
                            H.add_node(s2, label=self.Ga_pruned.nodes[b].get('label', s2), origin='ANALOGY_PATH')
                        if not H.has_edge(s1, s2):
                            H.add_edge(s1, s2, rel=rel, source={'ANALOGY'})
            else:
                # real relation in src: keep direct import if present
                if self.Ga_pruned.has_edge(u2, v2) and not H.has_edge(u, v):
                    H.add_edge(u, v, rel=self.Ga_pruned[u2][v2].get('rel', 'rel'), source={'ANALOGY'})
        return H

    def omega1_extend_ctx(
        self,
        G,
        f: Dict[str,str],
        max_neighbors: int = 5,
        t_rel_neighbor: float = 0.25
    ) -> nx.DiGraph:

        H = G.copy()
        inv = {g:s for s,g in f.items()}
        v_prompt = self.ec.node_vec("")

        def node_rel(lbl: str) -> float:
            return float(np.dot(self.ec.node_vec(lbl), v_prompt))

        for g, s in f.items():
            cands = []
            # out neighbors
            for _, g2, d in self.Ga_pruned.out_edges(g, data=True):
                r = d.get('rel', 'rel')
                if r in SYN or r in GEN: continue
                lbl = self.Ga_pruned.nodes[g2].get('label', g2)
                score = node_rel(lbl)  # simple prompt relevance
                if score < t_rel_neighbor: continue
                cands.append(('out', s, lbl, r, score))
            # in neighbors
            for g1, _, d in self.Ga_pruned.in_edges(g, data=True):
                r = d.get('rel', 'rel')
                if r in SYN or r in GEN: continue
                lbl = self.Ga_pruned.nodes[g1].get('label', g1)
                score = node_rel(lbl)
                if score < t_rel_neighbor: continue
                cands.append(('in', s, lbl, r, score))

            cands.sort(key=lambda x: -x[4])
            kept = 0
            for dirn, s_node, lbl, rel, _ in cands:
                if kept >= max_neighbors: break
                if lbl not in H:
                    H.add_node(lbl, label=lbl, origin='ANALOGY_NEIGHBOR')
                if dirn == 'out':
                    if not H.has_edge(s_node, lbl):
                        H.add_edge(s_node, lbl, rel=rel, source={'ANALOGY'}); kept += 1
                else:
                    if not H.has_edge(lbl, s_node):
                        H.add_edge(lbl, s_node, rel=rel, source={'ANALOGY'}); kept += 1
        return H

    def smar_match_ctx(self, debug=False) -> Dict[str, Any]:
        self.Ga_pruned = self.build_prompt_relevant_ga(keep_ratio=0.60, min_sim=0.40)

        # --- Greedy-X pass (for a fast candidate) ---
        src_nodes, V_src = self.contextual_node_matrix(self.G_src)
        ga_nodes,  V_ga  = self.contextual_node_matrix(self.Ga_pruned)
        X = V_src @ V_ga.T if (V_src.size and V_ga.size) else np.zeros((len(src_nodes), len(ga_nodes)), np.float32)
        m_greedy = greedy_one_to_one(X, src_nodes, ga_nodes, t_node=self.T_node, topk_per_src=self.topk_per_src)
        cov_greedy = self.coverage_with_synthetic_hops(m_greedy, hop_k=self.synthetic_hop_k)

        # --- VF2 pass (always) ---
        m_vf2 = self._vf2_ctx_best(t_node=max(0.68, self.T_node-0.03))
        cov_vf2 = self.coverage_with_synthetic_hops(m_vf2, hop_k=self.synthetic_hop_k) if m_vf2 else 0.0

        # --- Select the mapping ---
        def map_score(mapping, cov):
            if not mapping: return -1e9
            # node-side score from X if available, else recompute via ec
            if V_src.size and V_ga.size:
                idx_s = {n:i for i,n in enumerate(src_nodes)}
                idx_g = {n:i for i,n in enumerate(ga_nodes)}
                sims = []
                for s,g in mapping.items():
                    if s in idx_s and g in idx_g:
                        sims.append(float(X[idx_s[s], idx_g[g]]))
                    else:
                        # fallback to direct embed sim
                        sims.append(float(np.dot(self.ec.node_vec(self.G_src.nodes[s].get('label', s)),
                                                self.ec.node_vec(self.Ga_pruned.nodes[g].get('label', g)))))
                node_s = float(np.mean(sims)) if sims else 0.0
            else:
                node_s = 0.0
            return 0.7*node_s + 0.3*cov

        s_greedy = map_score(m_greedy, cov_greedy)
        s_vf2    = map_score(m_vf2,    cov_vf2)
        mapping, coverage = (m_vf2, cov_vf2) if s_vf2 >= s_greedy else (m_greedy, cov_greedy)

        result = {
            "Ga_size": self.Ga.number_of_nodes(),
            "Ga_pruned_size": self.Ga_pruned.number_of_nodes(),
            "mapping": mapping,
            "coverage": coverage,
            "selected": "VF2" if s_vf2 >= s_greedy else "GreedyX",
            "cov_greedy": cov_greedy,
            "cov_vf2": cov_vf2
        }

        # Gate for interpolation + ω¹ (use coverage after k-hop relax)
        if coverage >= self.edge_cover_min and len(mapping) >= max(2, int(0.6*len(self.G_src))):
            # G_interp   = interpolate_relations_ctx(srcG, Ga_pruned, mapping, ec, t_rel_interp=0.45)
            # G_interp   = path_lift_interpolation(srcG, Ga_pruned, mapping, hop_k=synthetic_hop_k)
            # G_extended = omega1_extend_ctx(G_interp, Ga_pruned, mapping, ec, max_neighbors=3, t_rel_neighbor=0.40)
            G_interp = self.must_materialize_interpolation(mapping, hop_ladder=(2,3,4), bridge_topk=6)
            G_extended = self.omega1_extend_ctx(G_interp, mapping, max_neighbors=5, t_rel_neighbor=0.20)
            result.update({"G_interp": G_interp, "G_extended": G_extended})

        if debug:
            print(f"[SMAR] interp edges after must-materialize: {G_interp.number_of_edges()-self.G_src.number_of_edges()}")
            print(f"[SMAR] ω¹ new nodes: {len(set(G_extended.nodes())-set(G_interp.nodes()))}, "
                f"new edges: {G_extended.number_of_edges()-G_interp.number_of_edges()}")
        return result

    @staticmethod
    def select_top_k_nie(nie_results: List[Dict[str, Any]], k: int, key: str = "score") -> List[Dict[str, Any]]:
        def score_of(rec: Dict[str, Any]) -> float:
            if key in rec and rec[key] is not None: return float(rec[key])
            if "score_SN" in rec and rec["score_SN"] is not None: return float(rec["score_SN"])
            if "score_FN" in rec and rec["score_FN"] is not None: return float(rec["score_FN"])
            return 0.0
        return sorted(nie_results, key=score_of, reverse=True)[:k]

    def run_smar_on_nie_result(
        self,
        nie_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        snG: nx.DiGraph = nie_result["SN_linear"]
        fnG: nx.DiGraph = nie_result["FN_linear"]

        # TODO: Commenting this as it is failing in modular code (Compare Input to this with IPYNB version Input)
        # Can we test by running input from one verson in other verson code
        # g1_builder = G1Builder(snG, fnG, self.model_embeddings)
        # newG1, mapping_genn, X = g1_builder.build_newG1()

        # self.G_src = newG1 # Paper provided options b/w newG1, newG2, Gp
        self.G_src = nx.compose(snG, fnG)

        smar_out = self.smar_match_ctx()
        if self.graph_for_text.lower().startswith("ext") and "G_extended" in smar_out:
            G_for_text = smar_out["G_extended"]
        elif "G_interp" in smar_out:
            G_for_text = smar_out["G_interp"]
        else:
            G_for_text = self.G_src

        mapping = smar_out.get("mapping", {})
        ga_edges = extract_analogy_edges(G_for_text)
        return {"G": G_for_text, "mapping": mapping, "ga_edges": ga_edges, "smar_out": smar_out}
    

# -------------------------
# CLI wrapper (no changes to your SMAR logic)
# -------------------------

app = typer.Typer(help="SMAR stage: run SMAR on a single NIE result (SN/FN linear graphs).")

def _load_graph(path: Path):
    if path.suffix.lower() == ".graphml":
        return nx.read_graphml(path)
    with open(path, "rb") as f:
        return pickle.load(f)

def _load_embeddings(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)   # expected: Dict[str, np.ndarray] for node labels

@app.command("run")
def cli_run(
    sn_graph: Path = typer.Option(..., help="SN_linear graph (GraphML or pickle)"),
    fn_graph: Path = typer.Option(..., help="FN_linear graph (GraphML or pickle)"),
    ga_graph: Path = typer.Option(..., help="Analogy target Ga (GraphML or pickle)"),
    embeddings_pickle: Path = typer.Option(..., help="Pickle with model entity embeddings (label -> np.ndarray)"),
    prompt_text: str = typer.Option(..., help="Task context / prompt text for contextual embeddings"),
    out_graphml: Path = typer.Option(Path("artifacts/graphs/smar_output.graphml"), help="Output graph (GraphML)"),
    out_json: Path = typer.Option(Path("artifacts/runs/smar_result.json"), help="Output JSON (mapping, metrics)"),
    # SMAR knobs (defaults match your class)
    t_node: float = typer.Option(0.75),
    edge_cover_min: float = typer.Option(0.50),
    topk_per_src: int = typer.Option(8),
    synthetic_hop_k: int = typer.Option(2),
    graph_for_text: str = typer.Option("extended"),
    embed_batch_size: int = typer.Option(64, help="Azure embed batch size"),
):
    # Load inputs
    snG = _load_graph(sn_graph)
    fnG = _load_graph(fn_graph)
    Ga  = _load_graph(ga_graph)
    E   = _load_embeddings(embeddings_pickle)

    # Azure embed func (needs AZURE_OPENAI_EMBED_DEP_NAME in env)
    emb_client = _make_client(type="embedding")
    embed_func = make_azure_embed_func(
        emb_client,
        deployment_env_var="AZURE_OPENAI_EMBED_DEP_NAME",
        batch_size=embed_batch_size,
    )

    # Build SMAR and run
    smar = SMAR(
        Ga=Ga,
        embed_func=embed_func,
        task_context=prompt_text,
        model_embeddings=E,
        T_node=t_node,
        edge_cover_min=edge_cover_min,
        topk_per_src=topk_per_src,
        synthetic_hop_k=synthetic_hop_k,
        graph_for_text=graph_for_text,
    )

    nie_payload = {"SN_linear": snG, "FN_linear": fnG}
    result = smar.run_smar_on_nie_result(nie_payload)

    # Save graph
    out_graphml.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(result["G"], out_graphml)

    # Save JSON (mapping & metrics)
    m = result.get("mapping", {}) or {}
    smar_out = result.get("smar_out", {}) or {}
    serial_mapping = {str(k): str(v) for k, v in m.items()}

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "mapping": serial_mapping,
        "coverage": smar_out.get("coverage"),
        "selected": smar_out.get("selected"),
        "cov_greedy": smar_out.get("cov_greedy"),
        "cov_vf2": smar_out.get("cov_vf2"),
        "ga_edges": result.get("ga_edges", []),
        "Ga_size": smar_out.get("Ga_size"),
        "Ga_pruned_size": smar_out.get("Ga_pruned_size"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    typer.echo(f"Saved graph   → {out_graphml}")
    typer.echo(f"Saved summary → {out_json}")

def cli():
    app()

if __name__ == "__main__":
    cli()