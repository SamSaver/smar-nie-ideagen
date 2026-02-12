from __future__ import annotations
import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Set, Any, Optional
from collections import defaultdict
import json
import pickle
from pathlib import Path

import typer
from smar_nie.utils.azure import _make_client, make_azure_embed_func

from smar_nie.nie.nie_utils import (
    norm,
    embed_texts,
    cosine,
    build_norm_map,
    compute_node_weights_on_Th,
    linearize_sn_fn_for_e
)

Triple = Tuple[str, str, str]

# ----------------------------
# Determinism knobs
# ----------------------------
def set_global_seeds(seed: int = 42):
    import os, numpy as _np, random as _rand
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    _rand.seed(seed)
    _np.random.seed(seed)

set_global_seeds(42)


class NodeImportanceEstimator:
    def __init__(
            self,
            Gp, Ud, Vd, Th, embed_func,
            sim_threshold=0.50, 
            max_depth=4, 
            max_branch=12, 
            topB_per_frontier=4,
            sn_fn_top_k=3, 
            rank_use="max",
            soft_node_sim=0.88, 
            backtrack_budget=1, 
            alias_hop_budget=1,
            depth_decay=0.92, 
            min_path_len=3,
            coverage_gate=0.6
    ):
        self.Gp = Gp
        self.Ud = Ud
        self.Vd = Vd
        self.Th = Th
        self.embed_func = embed_func
        self.sim_threshold = sim_threshold
        self.max_depth = max_depth
        self.max_branch = max_branch
        self.topB_per_frontier = topB_per_frontier
        self.sn_fn_top_k = sn_fn_top_k
        self.rank_use = rank_use
        self.soft_node_sim = soft_node_sim
        self.backtrack_budget = backtrack_budget
        self.alias_hop_budget = alias_hop_budget
        self.depth_decay = depth_decay
        self.min_path_len = min_path_len
        self.coverage_gate = coverage_gate

    # ----------------------------
    # 0) Build Th as a directed multigraph (labels preserved)
    # ----------------------------
    def build_Th_graph(self) -> nx.MultiDiGraph:
        G = nx.MultiDiGraph()
        for (h, r, t) in self.Th:
            if h not in G:
                G.add_node(h, label=h)
            if t not in G:
                G.add_node(t, label=t)
            G.add_edge(h, t, rel=r)
        return G


    # ----------------------------
    # 1) Embedding helpers with normalization mapping
    # ----------------------------
    def prepare_label_embeddings(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Pre-embed entities/relations encountered in Gp ∪ Th.
        We embed **normalized** strings, but return dicts keyed by original strings.
        Multiple variants that normalize to the same token share the same vector.
        """
        ents: List[str] = []
        rels: List[str] = []

        for n in self.Gp.nodes():
            ents.append(self.Gp.nodes[n].get("label", str(n)))
        for h, r, t in self.Th:
            ents.extend([h, t])
            rels.append(r)

        ents_norm_list, ent_norm_idx = build_norm_map(ents)
        rels_norm_list, rel_norm_idx = build_norm_map(rels)

        E_mat = embed_texts(self.embed_func, ents_norm_list)
        R_mat = embed_texts(self.embed_func, rels_norm_list)

        # Map back to original forms via normalization index
        E: Dict[str, np.ndarray] = {}
        R: Dict[str, np.ndarray] = {}
        for s in set(ents):
            E[s] = E_mat[ent_norm_idx[norm(s)], :]
        for r in set(rels):
            R[r] = R_mat[rel_norm_idx[norm(r)], :]

        return {"E": E, "R": R}

    # ----------------------------
    # 2) Role-aware seed triple selection (Algorithm 1, lines 2–6)
    # ----------------------------
    def select_seed_triples_for_e(self, e: str) -> List[Triple]:
        seeds = []
        if e in self.Ud:
            # e is head → start from (e, r, t)
            seeds = [(h, r, t) for (h, r, t) in self.Th if h == e]
        if e in self.Vd:
            # e is tail → start from (h, r, e)
            seeds = seeds + [(h, r, t) for (h, r, t) in self.Th if t == e]
        # keep deterministic order
        seeds = sorted(set(seeds), key=lambda x: (x[0], x[1], x[2]))
        return seeds


    # ----------------------------
    # 3) Known-path discovery by semantic chaining (beam of walks)
    # ----------------------------
    def chain_known_paths_for_e(
        self,
        e: str,
        E: Dict[str, np.ndarray],
        R: Dict[str, np.ndarray],
        ent_weight: float = 0.85,
    ) -> List[List[Triple]]:
        seeds = self.select_seed_triples_for_e(e)
        if not seeds:
            return []

        # adjacency indexes
        by_head = defaultdict(list)  # h -> list of (h,r,t)
        by_tail = defaultdict(list)  # t -> list of (h,r,t)
        for (h, r, t) in self.Th:
            by_head[h].append((h, r, t))
            by_tail[t].append((h, r, t))
        for k in by_head: by_head[k].sort(key=lambda x: (x[0], x[1], x[2]))
        for k in by_tail: by_tail[k].sort(key=lambda x: (x[0], x[1], x[2]))

        def ent_rel_sim(prev: Triple, nxt: Triple) -> Optional[float]:
            h1, r1, t1 = prev; h2, r2, t2 = nxt
            Eh1, Et1 = E.get(h1), E.get(t1)
            Eh2, Et2 = E.get(h2), E.get(t2)
            R1, R2   = R.get(r1), R.get(r2)
            if Eh1 is None or Et1 is None or Eh2 is None or Et2 is None or R1 is None or R2 is None:
                return None
            ent_sim = 0.5 * (cosine(Eh1, Eh2) + cosine(Et1, Et2))
            rel_sim = cosine(R1, R2)
            return ent_weight * ent_sim + (1.0 - ent_weight) * rel_sim

        def soft_same_node(a: str, b: str) -> bool:
            va, vb = E.get(a), E.get(b)
            return (va is not None and vb is not None and float(np.dot(va, vb)) >= self.soft_node_sim)

        # Determine default direction
        prefer_forward = (e in self.Ud) and not (e in self.Vd)

        # Beam entries carry: (path, used_backtracks, used_alias)
        beam = [([seed], 0, 0) for seed in seeds[:self.max_branch]]

        def effective_threshold(depth: int) -> float:
            return self.sim_threshold * (self.depth_decay ** max(0, depth - 1))

        def neighbors_forward(node: str) -> List[Triple]:
            return by_head.get(node, [])

        def neighbors_backward(node: str) -> List[Triple]:
            return by_tail.get(node, [])

        def alias_nodes(node: str) -> List[str]:
            # find alias nodes in Th vocabulary that are ≥ soft_node_sim
            al = []
            vnode = E.get(node)
            if vnode is None:
                return al
            # scan only keys present in adjacency to limit cost
            keys = set(by_head.keys()) | set(by_tail.keys())
            for k in keys:
                if k != node:
                    vk = E.get(k)
                    if vk is not None and float(np.dot(vnode, vk)) >= self.soft_node_sim:
                        al.append(k)
            return al[:10]  # cap for safety

        def path_score(p: List[Triple]) -> float:
            if len(p) <= 1: return 0.0
            sc, k = 0.0, 0
            for i in range(1, len(p)):
                s = ent_rel_sim(p[i-1], p[i])
                if s is not None:
                    sc += s; k += 1
            return sc / (k if k else 1)

        for depth in range(1, self.max_depth + 1):
            new_beam = []
            thr = effective_threshold(depth)
            for path, used_back, used_alias in beam:
                cur = path[-1]
                h, r, t = cur

                def try_extend_from(anchor_h, anchor_t, allow_backtrack: bool):
                    cands = []
                    # forward continuity: anchor_t == nxt.h  OR soft alias
                    fwd_heads = [anchor_t]
                    if used_alias < self.alias_hop_budget:
                        fwd_heads += alias_nodes(anchor_t)
                    for head_node in fwd_heads:
                        for nxt in neighbors_forward(head_node):
                            # exact or soft continuity to nxt.h
                            if not (head_node == nxt[0] or soft_same_node(head_node, nxt[0])):
                                continue
                            if nxt in path:  # avoid edge repeat
                                continue
                            s = ent_rel_sim(cur, nxt)
                            if s is not None and s >= thr:
                                cands.append((s, nxt, used_back, used_alias + (1 if head_node != anchor_t else 0)))

                    # optional single backtrack if stuck: nxt.t == anchor_h
                    if allow_backtrack and used_back < self.backtrack_budget:
                        bwd_tails = [anchor_h]
                        if used_alias < self.alias_hop_budget:
                            bwd_tails += alias_nodes(anchor_h)
                        for tail_node in bwd_tails:
                            for nxt in neighbors_backward(tail_node):
                                if not (tail_node == nxt[2] or soft_same_node(tail_node, nxt[2])):
                                    continue
                                if nxt in path:
                                    continue
                                s = ent_rel_sim(cur, nxt)
                                if s is not None and s >= thr:
                                    cands.append((s, nxt, used_back + 1, used_alias + (1 if tail_node != anchor_h else 0)))
                    return cands

                # choose direction
                if prefer_forward:
                    cands = try_extend_from(h, t, allow_backtrack=True)
                else:
                    # in backward-preferred mode, swap roles
                    cands = try_extend_from(t, h, allow_backtrack=True)

                if not cands:
                    # keep as-is
                    new_beam.append((path, used_back, used_alias))
                    continue

                cands.sort(key=lambda x: (-x[0], x[1][0], x[1][1], x[1][2]))
                for s, nxt, nb, na in cands[:self.topB_per_frontier]:
                    new_beam.append((path + [nxt], nb, na))

            if not new_beam:
                break
            # prune beam to max_branch best partial walks
            new_beam.sort(key=lambda x: (-path_score(x[0]), x[0][0][0], x[0][0][1], x[0][0][2]))
            beam = new_beam[:self.max_branch]

        # dedup & keep paths that start at e (as head or tail)
        uniq, seen = [], set()
        for path, _, _ in beam:
            key = tuple(path)
            if key not in seen and path:
                h0, _, t0 = path[0]
                if e == h0 or e == t0:
                    uniq.append(path); seen.add(key)

        # if too short, try greedy extension (one step) with relaxed threshold
        extended = []
        for p in uniq:
            if len(p) >= self.min_path_len:
                extended.append(p); continue
            cur = p[-1]; h, r, t = cur
            thr = max(0.35, self.sim_threshold * (self.depth_decay ** max(1, len(p))))
            # try forward first
            added = False
            for head_node in [t] + alias_nodes(t):
                for nxt in neighbors_forward(head_node):
                    if (head_node == nxt[0] or soft_same_node(head_node, nxt[0])) and nxt not in p:
                        s = ent_rel_sim(cur, nxt)
                        if s is not None and s >= thr:
                            extended.append(p + [nxt]); added = True; break
                if added: break
            if not added:
                extended.append(p)
        return extended


    # ----------------------------
    # 4) Node weights and SN / FN graph construction
    # ----------------------------
    @staticmethod
    def build_sn_fn_graphs_for_e(
        e: str,
        path: List[Triple],
        G_th: nx.MultiDiGraph,
        top_k: int = 3,
        local_neighborhood: bool = True,
    ) -> Tuple[nx.DiGraph, nx.DiGraph]:
        """From a known path, compute node weights and create SN-graph and FN-graph.
        If local_neighborhood is True, compute degrees on a 1-hop induced subgraph
        around nodes in the path (plus e). Otherwise, compute on full G_th.
        """
        
        nodes_in_path = {e} | {h for (h, _, _) in path} | {t for (_, _, t) in path}

        if local_neighborhood:
            neigh = set(nodes_in_path)
            for u in list(nodes_in_path):
                for _, v, _ in G_th.out_edges(u, keys=True):
                    neigh.add(v)
                for v, _, _ in G_th.in_edges(u, keys=True):
                    neigh.add(v)
            H = G_th.subgraph(neigh).copy()
            in_deg = H.in_degree
            out_deg = H.out_degree
            w = {n: {"in": int(in_deg(n)), "out": int(out_deg(n))} for n in nodes_in_path}
        else:
            w = compute_node_weights_on_Th(G_th, sorted(nodes_in_path))

        # sort by in/out
        sn_candidates = sorted(nodes_in_path, key=lambda n: (-w[n]["in"], n))
        fn_candidates = sorted(nodes_in_path, key=lambda n: (-w[n]["out"], n))

        # build small DAGs rooted at e
        SN = nx.DiGraph(); FN = nx.DiGraph()
        SN.add_node(e, label=e); FN.add_node(e, label=e)
        for n in sn_candidates[:top_k]:
            if n == e:
                continue
            SN.add_node(n, label=n)
            SN.add_edge(e, n, rel="sn_link")
        for n in fn_candidates[:top_k]:
            if n == e:
                continue
            FN.add_node(n, label=n)
            FN.add_edge(n, e, rel="fn_link")  # fountain → e
        return SN, FN


    # ----------------------------
    # 5) Similarity between candidate graph and Gp (symmetric, coverage-aware)
    # ----------------------------
    def gp_similarity_score(self, Gcand: nx.DiGraph) -> float:
        gp_ents = sorted({norm(self.Gp.nodes[n].get("label", str(n))) for n in self.Gp.nodes()})
        gc_ents = sorted({norm(Gcand.nodes[n].get("label", str(n))) for n in Gcand.nodes()})
        if not gp_ents or not gc_ents:
            return 0.0
        E_gp = embed_texts(self.embed_func, gp_ents)
        E_gc = embed_texts(self.embed_func, gc_ents)

        # TODO: Good check to add but not required
        # E_gp = np.atleast_2d(E_gp)
        # E_gc = np.atleast_2d(E_gc)

        # best-match both ways
        sim_gc_to_gp = np.max(E_gc @ E_gp.T, axis=1)  # |Gc|
        sim_gp_to_gc = np.max(E_gp @ E_gc.T, axis=1)  # |Gp|

        # coverage = fraction of nodes with sim >= 0.6 (tunable)
        cov_gate = float(self.coverage_gate)
        cov_gc = float(np.mean(sim_gc_to_gp >= cov_gate))
        cov_gp = float(np.mean(sim_gp_to_gc >= cov_gate))

        # symmetric score with coverage component
        score_nodes = 0.5 * (float(np.mean(sim_gc_to_gp)) + float(np.mean(sim_gp_to_gc)))
        score_cov = 0.5 * (cov_gc + cov_gp)
        return 0.7 * score_nodes + 0.3 * score_cov


    # ----------------------------
    # 6) Master NIE runners (Algorithm 1)
    # ----------------------------
    def generate_idea_pathways(
        self,
    ) -> List[Dict[str, Any]]:
        """Return ranked list of potential idea pathways per seed entity e.
        Each result includes best path, SN/FN graphs, and scores.
        """
        # Prepare embeddings cache for Th + Gp
        label_embeds = self.prepare_label_embeddings()
        E, R = label_embeds["E"], label_embeds["R"]

        # Th graph for degree weights
        G_th = self.build_Th_graph()

        results = []
        all_seeds = sorted(set(self.Ud) | set(self.Vd))

        for e in all_seeds:
            paths = self.chain_known_paths_for_e(e, E, R)
            if not paths:
                continue

            best = None

            for path in paths:
                SN, FN = self.build_sn_fn_graphs_for_e(e, path, G_th, top_k=self.sn_fn_top_k)
                # linearize per paper
                SN_lin, FN_lin = linearize_sn_fn_for_e(e, SN, FN, G_th, sn_order_by="in", fn_order_by="out")

                # score linear forms (paper's "reconstructed into linear graphs" then sort by similarity to Gp)
                s_sn = self.gp_similarity_score(SN_lin)
                s_fn = self.gp_similarity_score(FN_lin)
                score = max(s_sn, s_fn) if self.rank_use == "max" else 0.5 * (s_sn + s_fn)

                cand = {
                    "e": e,
                    "path": path,
                    "SN_graph": SN, "FN_graph": FN,
                    "SN_linear": SN_lin, "FN_linear": FN_lin,
                    "score_SN": s_sn, "score_FN": s_fn,
                    "score": score,
                }
                if (best is None) or (cand["score"] > best["score"]):
                    best = cand

            if best:
                best["paths"] = paths  # optional: keep all known paths
                results.append(best)

        results.sort(key=lambda x: (-x["score"], x["e"]))
        return results


    def generate_idea_pathways_with_switch(self, is_sn: bool = True,) -> List[Dict[str, Any]]:
        """Variant that scores only SN or only FN per the paper's boolean switch."""
        label_embeds = self.prepare_label_embeddings()
        E, R = label_embeds["E"], label_embeds["R"]
        G_th = self.build_Th_graph()

        results = []
        all_seeds = sorted(set(self.Ud) | set(self.Vd))

        for e in all_seeds:
            paths = self.chain_known_paths_for_e(e, E, R)
            if not paths:
                continue

            best = None
            for path in paths:
                SN, FN = self.build_sn_fn_graphs_for_e(e, path, G_th, top_k=self.sn_fn_top_k)
                SN_lin, FN_lin = linearize_sn_fn_for_e(e, SN, FN, G_th, sn_order_by="in", fn_order_by="out")

                if is_sn:
                    score = self.gp_similarity_score(SN_lin)
                    cand = {"e": e, "path": path, "graph": SN_lin, "mode": "SN_LINEAR", "score": score,
                            "SN_graph": SN, "FN_graph": FN, "SN_linear": SN_lin, "FN_linear": FN_lin}
                else:
                    score = self.gp_similarity_score(FN_lin)
                    cand = {"e": e, "path": path, "graph": FN_lin, "mode": "FN_LINEAR", "score": score,
                "SN_graph": SN, "FN_graph": FN, "SN_linear": SN_lin, "FN_linear": FN_lin}
            
                if (best is None) or (cand["score"] > best["score"]):
                    best = cand
            if best:
                best["paths"] = paths
                results.append(best)

        results.sort(key=lambda x: (-x["score"], x["e"]))
        return results
    

# -------------------------
# CLI wrapper
# -------------------------
app = typer.Typer(help="NIE: Node Importance Estimation (run generator)")

def _load_graph(path: Path):
    if path.suffix.lower() == ".graphml":
        return nx.read_graphml(path)
    with open(path, "rb") as f:
        return pickle.load(f)

def _load_triples(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return [tuple(x) for x in data]

def _load_list(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def _edges_list(G: nx.DiGraph):
    return [
        {
            "u": G.nodes[u].get("label", u),
            "rel": d.get("rel", ""),
            "v": G.nodes[v].get("label", v),
        }
        for u, v, d in G.edges(data=True)
    ]

@app.command("run")
def cli_run(
    gp_path: Path = typer.Option(..., help="Gp graph (GraphML or pickle)"),
    th_json: Path = typer.Option(..., help="Th triples JSON file: [[h,r,t], ...]"),
    ud_json: Path = typer.Option(..., help="Ud JSON list of entities"),
    vd_json: Path = typer.Option(..., help="Vd JSON list of entities"),
    out_json: Path = typer.Option(Path("artifacts/runs/nie_results.json"), help="Output JSON"),
    mode: str = typer.Option("both", help="both|sn|fn"),
    # Params (matching your defaults)
    sim_threshold: float = typer.Option(0.50),
    max_depth: int = typer.Option(4),
    max_branch: int = typer.Option(12),
    topB_per_frontier: int = typer.Option(4),
    sn_fn_top_k: int = typer.Option(3),
    rank_use: str = typer.Option("max"),
    soft_node_sim: float = typer.Option(0.88),
    backtrack_budget: int = typer.Option(1),
    alias_hop_budget: int = typer.Option(1),
    depth_decay: float = typer.Option(0.92),
    min_path_len: int = typer.Option(3),
    embed_batch_size: int = typer.Option(64),
    seed: int = typer.Option(42),
):
    """Run NIE generation and save a JSON with scores, best paths, and linearized edges."""
    set_global_seeds(seed)

    Gp = _load_graph(gp_path)
    Th = _load_triples(th_json)
    Ud = set(_load_list(ud_json))
    Vd = set(_load_list(vd_json))

    emb_client = _make_client(type="embedding")
    embed_func = make_azure_embed_func(
        emb_client,
        deployment_env_var="AZURE_OPENAI_EMBED_DEP_NAME",
        batch_size=embed_batch_size,
    )

    nie = NodeImportanceEstimator(
        Gp=Gp, Ud=Ud, Vd=Vd, Th=Th, embed_func=embed_func,
        sim_threshold=sim_threshold, max_depth=max_depth, max_branch=max_branch,
        topB_per_frontier=topB_per_frontier, sn_fn_top_k=sn_fn_top_k, rank_use=rank_use,
        soft_node_sim=soft_node_sim, backtrack_budget=backtrack_budget,
        alias_hop_budget=alias_hop_budget, depth_decay=depth_decay, min_path_len=min_path_len,
    )

    if mode == "sn":
        results = nie.generate_idea_pathways_with_switch(is_sn=True)
    elif mode == "fn":
        results = nie.generate_idea_pathways_with_switch(is_sn=False)
    else:
        results = nie.generate_idea_pathways()

    # Serialize results (strip raw graph objects)
    out_items = []
    for item in results:
        entry = {
            "e": item.get("e"),
            "score": item.get("score"),
            "score_SN": item.get("score_SN"),
            "score_FN": item.get("score_FN"),
            "path": item.get("path"),
            "paths": item.get("paths", []),
        }
        if "SN_linear" in item:
            entry["SN_linear_edges"] = _edges_list(item["SN_linear"])
        if "FN_linear" in item:
            entry["FN_linear_edges"] = _edges_list(item["FN_linear"])
        out_items.append(entry)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": out_items}, indent=2, ensure_ascii=False), encoding="utf-8")
    typer.echo(f"Saved: {out_json}")

def cli():
    app()

if __name__ == "__main__":
    cli()