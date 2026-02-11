import re, math, numpy as np, networkx as nx
from typing import List, Tuple, Dict, Set
from collections import Counter, defaultdict
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

Triple = Tuple[str, str, str]

def get_nodes_labels(G):
    return [G.nodes[n].get("label", str(n)).strip() for n in G.nodes()]

def nx_to_triples(G: nx.MultiDiGraph) -> List[Triple]:
    """Deduplicate (h,r,t) keeping the highest-confidence edge."""
    best = {}
    for u, v, k, d in G.edges(keys=True, data=True):
        h = str(G.nodes[u].get("label", u)).strip()
        t = str(G.nodes[v].get("label", v)).strip()
        r = str(d.get("rel", "relatedTo")).strip().lower()
        conf = float(d.get("confidence", 0.5))
        key = (h, r, t)
        if key not in best or conf > best[key][0]:
            best[key] = (conf, key)
    triples = [tup for _, tup in best.values()]
    triples.sort(key=lambda x: (x[0], x[1], x[2]))

    return triples

# NOTE: Do not add reciprocals as it is not advised per the paper (Ud and Vd are distinct sets)
# NOTE: We will only train the ComplEx Model with reciprocal edges and not introduce them in downstream graph
def add_reciprocals_to_graph(G: nx.MultiDiGraph, suffix="_inv"):
    add_list = []
    for u,v,k,d in G.edges(keys=True, data=True):
        h = G.nodes[u].get("label", str(u)).strip()
        t = G.nodes[v].get("label", str(v)).strip()
        r = d.get("rel","relatedto").strip().lower()
        r_inv = r + suffix
        add_list.append((v, u, {"rel": r_inv, "confidence": d.get("confidence", 0.7)}))
    for (a,b,attrs) in add_list:
        if a not in G: G.add_node(a, label=a)
        if b not in G: G.add_node(b, label=b)
        G.add_edge(a, b, **attrs)

def get_all_triples(G: nx.MultiDiGraph) -> List[Triple]:
    out = []
    for u,v,k,d in G.edges(keys=True,data=True):
        h = G.nodes[u].get("label", str(u)).strip()
        t = G.nodes[v].get("label", str(v)).strip()
        r = d.get("rel", "relatedto").strip().lower()
        out.append((h,r,t))
    return out

def uniq_triples(triples: List[Triple]) -> List[Triple]:
    seen = set(); out=[]
    for tr in triples:
        if tr not in seen:
            seen.add(tr); out.append(tr)
    return out

def get_model_vocab(model):
    # raw labels the model has seen during training
    n_e = model.get_count('e')
    n_r = model.get_count('r')
    ents = model.get_indexes(list(range(n_e)), 'e', 'ind2raw')  # -> List[str]
    rels = model.get_indexes(list(range(n_r)), 'r', 'ind2raw')  # -> List[str]
    return set(ents), set(rels)

def filter_triples_to_vocab(triples, ents_ok, rels_ok):
    out = []
    for (h,r,t) in triples:
        if (h in ents_ok) and (t in ents_ok) and (r in rels_ok):
            out.append((h,r,t))
    return out

def filter_sets_to_vocab(Ud, Gammad, Vd, ents_ok, rels_ok):
    Ud_f     = {u for u in Ud if u in ents_ok}
    Vd_f     = {v for v in Vd if v in ents_ok}
    Gammad_f = {r for r in Gammad if r in rels_ok}
    return Ud_f, Gammad_f, Vd_f
