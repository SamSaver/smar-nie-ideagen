from __future__ import annotations
import os, json, time
import networkx as nx
from typing import List, Tuple, Dict, Set
from collections import OrderedDict, Counter, defaultdict
import numpy as np
import math

from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import typer
from pathlib import Path
import pickle

from smar_nie.nie.triple_utils import (
    get_nodes_labels, 
    nx_to_triples,
    get_all_triples,
    uniq_triples,
    get_model_vocab,
    filter_triples_to_vocab,
    filter_sets_to_vocab
)
from smar_nie.prompts.latent_triple_discoverer_prompt import _call_llm_plausibility
from smar_nie.utils.azure import make_azure_embed_func, _make_client


Triple = Tuple[str, str, str]


class LatentTripleDiscoverer:
    def __init__(
        self, 
        prompt_graph: nx.DiGraph, domain_graph: nx.MultiDiGraph, complex_model, embed_func, client,
        theta: float = 0.80,
        k_per_mask: int = 20,
        min_score: float = None,
        topk_per_rel: int = 30,
        n_clusters: int = 12
    ):
        self.Gp = prompt_graph
        self.Gd = domain_graph
        self.model = complex_model
        self.embed_func = embed_func
        self.client = client
        self.theta = theta
        self.k_per_mask = k_per_mask
        self.min_score = min_score
        self.topk_per_rel = topk_per_rel
        self.n_clusters = n_clusters

    @staticmethod
    def role_sets(G: nx.MultiDiGraph):
        heads = []
        tails = []
        for u,v,k,d in G.edges(keys=True, data=True):
            h = G.nodes[u].get("label", str(u)).strip()
            t = G.nodes[v].get("label", str(v)).strip()
            if len(h) and len(t):
                heads.append(h); tails.append(t)
        return sorted(set(heads)), sorted(set(tails))

    def psi_disambiguation(self):
        # 1) build prompt pools
        gp_nodes = sorted({self.Gp.nodes[n].get("label", str(n)).strip() for n in self.Gp.nodes()})
        #TODO: Check gp_rels output, if not coming out to be anythinf then use the below code:
        # gp_rels = sorted({(d.get("rel", "relatedto") or "relatedto").strip().lower() for _, _, d in self.Gp.edges(data=True)})
        gp_rels  = sorted({self.Gp.edges[u,v].get("rel","relatedto").strip().lower() for u,v in self.Gp.edges()})
        # 2) role-conditioned entity pools from directional Gd (NO _inv)
        Hset, Tset = self.role_sets(self.Gd)
        Rset = sorted({d.get("rel","relatedto").strip().lower() for _,_,_,d in self.Gd.edges(keys=True, data=True)})

        # 3) embed once
        e_gp_nodes = self.embed_func(gp_nodes, True); e_gp_rels = self.embed_func(gp_rels, True) if gp_rels else None
        e_H = self.embed_func(Hset, True); e_T = self.embed_func(Tset, True)
        e_R = self.embed_func(Rset, True) if Rset else None

        # 4) cosine gate with threshold
        def gate(cands, E_cands, E_refs):
            if E_cands is None or E_refs is None or len(E_cands)==0 or len(E_refs)==0:
                return set()
            sims = E_cands @ E_refs.T
            mx = sims.max(axis=1)
            return {cands[i] for i,s in enumerate(mx) if s >= self.theta}

        Ud     = gate(Hset, e_H, e_gp_nodes)         # heads -> Ud
        Vd     = gate(Tset, e_T, e_gp_nodes)         # tails -> Vd
        Gammad = gate(Rset, e_R, e_gp_rels) if e_gp_rels is not None else set()
        return Ud, Gammad, Vd

    def topk_completion(self, Gd_triples: Set[Triple],
                        Ud: Set[str], Gammad: Set[str], Vd: Set[str],
                        ents_ok: Set[str] = None,
                        rels_ok: Set[str] = None) -> List[Tuple[Triple, float, str]]:

        present = set(Gd_triples)
        cand = []

        # Intersect candidate pools with model vocab
        if ents_ok is not None and rels_ok is not None:
            Ud = {e for e in Ud if e in ents_ok}
            Vd = {e for e in Vd if e in ents_ok}
            Gammad = {r for r in Gammad if r in rels_ok}
            # Also filter base triples to model vocab
            Gd_triples = {(h,r,t) for (h,r,t) in Gd_triples
                        if (h in ents_ok) and (t in ents_ok) and (r in rels_ok)}
            present = set(Gd_triples)

        Vd_list = sorted(Vd)
        Ud_list = sorted(Ud)
        Rd_list = sorted(Gammad)

        # Tail prediction (u,r,?)
        for (u,r,v) in Gd_triples:
            if not (u in ents_ok and r in rels_ok):  # quick skip
                continue
            batch = [(u,r,t_) for t_ in Vd_list if (u,r,t_) not in present]
            if not batch:
                continue
            scores = self.model.predict(np.array(batch, dtype=object), batch_size=1024, verbose=0)
            if scores.size == 0:
                continue
            idx = np.argsort(-scores)[:self.k_per_mask]
            for j in idx:
                sc = float(scores[j])
                if (self.min_score is None) or (sc >= self.min_score):
                    cand.append((batch[j], sc, "tail"))

        # Head prediction (?,r,v)
        for (u,r,v) in Gd_triples:
            if not (v in ents_ok and r in rels_ok):
                continue
            batch = [(h_,r,v) for h_ in Ud_list if (h_,r,v) not in present]
            if not batch:
                continue
            scores = self.model.predict(np.array(batch, dtype=object), batch_size=1024, verbose=0)
            if scores.size == 0:
                continue
            idx = np.argsort(-scores)[:self.k_per_mask]
            for j in idx:
                sc = float(scores[j])
                if (self.min_score is None) or (sc >= self.min_score):
                    cand.append((batch[j], sc, "head"))

        # Relation prediction (u,?,v)
        for (u,r,v) in Gd_triples:
            if not (u in ents_ok and v in ents_ok):
                continue
            batch = [(u,r_,v) for r_ in Rd_list if (u,r_,v) not in present]
            if not batch:
                continue
            scores = self.model.predict(np.array(batch, dtype=object), batch_size=1024, verbose=0)
            if scores.size == 0:
                continue
            idx = np.argsort(-scores)[:self.k_per_mask]
            for j in idx:
                sc = float(scores[j])
                if (self.min_score is None) or (sc >= self.min_score):
                    cand.append((batch[j], sc, "rel"))

        # Dedup keep best
        best = {}
        for tr, sc, m in cand:
            if (tr not in best) or (sc > best[tr][0]):
                best[tr] = (sc, m)
        return [(tr, sc, m) for tr, (sc, m) in best.items()]

    def build_kges_prime(self, Ud, Gammad, Vd,):
        Td = uniq_triples(get_all_triples(self.Gd))
        Td_set = set(Td)

        ents_ok, rels_ok = get_model_vocab(self.model)

        # vocab‑filtered candidates
        cand = self.topk_completion(Td_set, Ud, Gammad, Vd,
                            ents_ok=ents_ok, rels_ok=rels_ok)
        return cand

    def difference_D(self, kges_prime: List[Tuple[Triple,float,str]]):
        Td = set(nx_to_triples(self.Gd))
        D = [(tr,score,mode) for (tr,score,mode) in kges_prime if tr not in Td]
        return D

    def _embed_entities_relations(self, items: List[str], typ='e') -> Dict[str, np.ndarray]:
        em = {}
        if not items: return em
        batch = self.model.get_embeddings(items, 'e' if typ=='e' else 'r')
        for i, it in enumerate(items):
            em[it] = batch[i]
        return em

    def _ensure_lookup(self, triples: List[Triple]):
        ents = sorted(set([h for h,_,t in triples] + [t for _,_,t in triples]))
        rels = sorted(set([r for _,r,_ in triples]))
        E = self._embed_entities_relations(ents, 'e')
        R = self._embed_entities_relations(rels, 'r')
        return E, R

    @staticmethod
    def _triple_vec(h,r,t,E,R):
        # ComplEx returns real-concatenated vectors already; just concat
        return np.concatenate([E[h], R[r], E[t]])

    def phi_frequency_and_cluster(self, D: List[Tuple[Triple,float,str]]):
        if not D: return []
        triples = [tr for tr,_,_ in D]
        E,R = self._ensure_lookup(triples)
        # 1) frequency
        by_rel = defaultdict(list)
        for (tr,score,mode) in D:
            h,r,t = tr
            by_rel[r].append((tr, score))
        freq_candidates = []
        for r, items in by_rel.items():
            head_counts = Counter([h for (h,_,_) in [tr for tr,_ in items]])
            tail_counts = Counter([t for (_,_,t) in [tr for tr,_ in items]])
            scored = []
            for (tr,score) in items:
                h,_,t = tr
                w = score * (1 + 0.5*math.log1p(head_counts[h])) * (1 + 0.5*math.log1p(tail_counts[t]))
                scored.append((tr, w))
            scored.sort(key=lambda x:-x[1])
            freq_candidates.extend([tr for tr,_ in scored[:self.topk_per_rel]])

        # 2) clustering
        # add this guard right before the vstack
        # TODO: Early return to be safe from failig vstack code. But it's fine for now
        # if not freq_candidates:
        #     return []
        
        X = np.vstack([self._triple_vec(h,r,t,E,R) for (h,r,t) in freq_candidates])
        if len(freq_candidates) < self.n_clusters:
            cluster_keep = list(range(len(freq_candidates)))
        else:
            km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=42)
            labels = km.fit_predict(X)

            # 2) Clustering New
            m = 5        # keep 5 triples per cluster
            cluster_keep = []
            for c in range(self.n_clusters):
                idx = np.where(labels==c)[0]
                if not len(idx): continue
                sub = X[idx]
                # distance from centroid
                d2 = np.sum((sub - km.cluster_centers_[c])**2, axis=1)
                # pick m closest items
                top_m = np.argsort(d2)[:m]
                for j in top_m:
                    cluster_keep.append( freq_candidates[ idx[j] ] )
        

        
        return uniq_triples(cluster_keep)
        # return uniq_triples(clustered)

    @staticmethod
    def _corrupt_triples(triples: List[Triple], entity_pool: List[str], seed=42) -> List[Triple]:
        rng = np.random.RandomState(seed)
        out=[]
        for (h,r,t) in triples:
            if rng.rand() < 0.5:
                # corrupt head
                h2 = rng.choice(entity_pool)
                out.append((h2,r,t))
            else:
                t2 = rng.choice(entity_pool)
                out.append((h,r,t2))
        return out

    def svm_plausibility_filter(self, Td: List[Triple], Th_cand: List[Triple]):
        if not Th_cand: return []
        # Embed training (positives: Td, negatives: corrupted Td)
        ents = sorted(set([h for h,_,t in Td] + [t for _,_,t in Td]))
        E,R = self._ensure_lookup(Td + Th_cand)
        X_pos = np.vstack([self._triple_vec(h,r,t,E,R) for (h,r,t) in Td])
        X_neg_tr = self._corrupt_triples(Td, ents, seed=11)
        X_neg = np.vstack([self._triple_vec(h,r,t,E,R) for (h,r,t) in X_neg_tr])
        y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
        X_tr = np.vstack([X_pos, X_neg])

        clf = make_pipeline(StandardScaler(with_mean=False), LinearSVC(C=1.0, class_weight='balanced', max_iter=5000, dual="auto"))
        clf.fit(X_tr, y)

        # Score Th candidates
        X_th = np.vstack([self._triple_vec(h,r,t,E,R) for (h,r,t) in Th_cand])
        y_hat = clf.predict(X_th)
        Th = [tr for tr, lab in zip(Th_cand, y_hat) if lab==1]
        return Th

    def plausibility_filter(
        self,
        triples: List[Triple],
        accept_unsure_above: float = 0.70,
        batch_size: int = 10,
        dedupe: bool = True,
    ) -> List[Triple]:
        """
        LLM-based plausibility gate for triples.
        Keep a triple if:
        - plausible==true
        - OR plausible==false but confidence is high for 'unsure' classification (we don't have an explicit unsure flag;
            use a heuristic: plausible==false AND confidence < (1 - accept_unsure_above) means likely 'unsure'; we drop by default)
        In practice: retain when plausible==true; optionally retain low-confidence 'false' if you want to be generous (disabled by default).

        Returns the filtered list of triples (same order as input, minus rejects).
        """
        client = self.client

        # Optional dedupe while preserving order
        if dedupe:
            seen = set()
            ordered = []
            for tr in triples:
                if tr not in seen:
                    seen.add(tr)
                    ordered.append(tr)
            triples = ordered

        kept: List[Triple] = []
        skipped: List[Triple] = []
        rejected: List[Triple] = []
        # Chunk large lists to stay within context budget
        for i in range(0, len(triples), batch_size):
            chunk = triples[i:i+batch_size]
            evals = _call_llm_plausibility(client, chunk, temperature=0.0, top_p=1.0)

            # Map evaluations by index defensively
            by_idx = {e.get("index"): e for e in evals if isinstance(e.get("index"), int)}
            for local_idx, tr in enumerate(chunk):
                e = by_idx.get(local_idx)
                if not e:
                    # If the LLM skipped this item, be conservative and keep it for manual review.
                    # Can flip this to "continue" if prefer stricter filtering.
                    skipped.append(tr)
                    continue
                plausible = bool(e.get("plausible", False))
                conf = float(e.get("confidence", 0.0))
                # Default policy: keep only plausible==True
                if plausible:
                    kept.append(tr)
                    # print(f"Triple Accepted: {tr}\tRationale: {e.get('rationale')}")
                else:
                    # If want to keep 'unsure' when LLM seems uncertain:
                    # Note: We don't receive an explicit 'unsure' flag; use confidence to approximate.
                    # If the model is very low confidence in "false", we could keep it.
                    # Disabled by default; uncomment to be generous:
                    #
                    # if conf < (1.0 - accept_unsure_above):
                    #     kept.append(tr)
                    rejected.append(tr)
                    # print(f"Triple Rejected: {tr}\tRationale: {e.get('rationale')}")

        return kept, skipped, rejected

    def discover_latent_triples(self):
        # Step 1: (Eq.8)
        Ud, Gammad, Vd = self.psi_disambiguation() 

        # Step 2: completion with M -> KGEs_Gd′ (Eq.9)
        kges_prime = self.build_kges_prime(Ud, Gammad, Vd)

        # Step 3: D = new − original (set difference of triples) 
        D = self.difference_D(kges_prime)

        # Step 4:frequency + clustering, then SVM plausibility (Eq.10)
        Td = nx_to_triples(self.Gd)
        Th_cand = self.phi_frequency_and_cluster(D)
        Th, skipped, rejected = self.plausibility_filter(triples=Th_cand, batch_size=50)

        return {"Ud": Ud, "Gammad": Gammad, "Vd": Vd,
                "kges_prime": kges_prime, "D": D, "Th": Th, "Th_manual_review": skipped, "Th_rejected": rejected}


# -------------------------
# CLI wrapper
# -------------------------

app = typer.Typer(help="Latent Triple Discovery CLI")

def _load_graph(path: Path):
    if path.suffix == ".graphml":
        return nx.read_graphml(path)
    else:
        with open(path, "rb") as f:
            return pickle.load(f)

def _load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)

@app.command("discover")
def cli_discover(
    gp_path: Path = typer.Option(..., help="Gp graph (GraphML or pickle)"),
    gd_path: Path = typer.Option(..., help="Gd graph (GraphML or pickle)"),
    model_path: Path = typer.Option(..., help="Pickled ComplEx model"),
    out_json: Path = typer.Option(Path("latent_triples.json"), help="Output file"),
):
    """Run your latent triple discovery end‑to‑end."""
    Gp = _load_graph(gp_path)
    Gd = _load_graph(gd_path)
    model = _load_model(model_path)

    embed_func = make_azure_embed_func(
        _make_client(type="embedding"),
        deployment_env_var="AZURE_OPENAI_EMBED_DEP_NAME",
        batch_size=64
    )
    client = _make_client()

    ltd = LatentTripleDiscoverer(
        prompt_graph=Gp,
        domain_graph=Gd,
        complex_model=model,
        embed_func=embed_func,
        client=client
    )

    result = ltd.discover_latent_triples()
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    typer.echo(f"Saved latent triples → {out_json}")

def cli():
    app()

if __name__ == "__main__":
    cli()