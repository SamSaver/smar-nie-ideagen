
import networkx as nx
from .text_utils import Triple
from typing import List, Union

def to_key(s: str) -> str:
    return " ".join(s.lower().split())

def add_triples(G: nx.MultiDiGraph, triples: List[Triple]):
    for tri in triples:
        u, v = to_key(tri.head), to_key(tri.tail)
        r = tri.rel.lower().strip()
        if u not in G: G.add_node(u, label=tri.head)
        if v not in G: G.add_node(v, label=tri.tail)
        G.add_edge(u, v, key=f"{r}|{tri.attrs.get('source','?')}|{tri.attrs.get('doc_id','')}",
                   rel=r, **tri.attrs)

def merge_Gp_into_Gd(Gp: nx.DiGraph) -> nx.MultiDiGraph:
    Gd = nx.MultiDiGraph()
    for n, nd in Gp.nodes(data=True):
        key = to_key(str(n))
        Gd.add_node(key, **{"label": nd.get("label", str(n))})
    for u, v, ed in Gp.edges(data=True):
        ru = to_key(str(u)); rv = to_key(str(v))
        rel = str(ed.get("rel") or ed.get("label") or "relatedTo")
        sim = float(ed.get('sim', 1)) # 1 for prompt based triples
        Gd.add_edge(ru, rv, rel=rel, source="Gp", sim=sim)
    return Gd

def print_graph(G, stringify = False):
    string = ""
    for u, v, data in G.edges(data=True):
        u_label = G.nodes[u].get('label')
        v_label = G.nodes[v].get('label')
        label = data.get("rel", "")

        if not stringify:
            print(f"({u_label})-[{label}]->({v_label})")
        string += f"({u_label})-[{label}]->({v_label})\n"

    if stringify:
        return string


# -------- CLEAN GRAPH (generic, domain-agnostic) ----------
import re
import unicodedata
import networkx as nx
from typing import Dict, Tuple, Any

_PUNCT_ONLY_RE = re.compile(r'^[\W_]+$', flags=re.UNICODE)

def _norm_text(s: str) -> str:
    """Unicode-normalize and collapse whitespace (no lowercasing here; we keep case in labels)."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _looks_bad(
    s: str,
    *,
    min_char_len: int = 2,
    min_alnum: int = 1,
    max_len: int = 120,
) -> bool:
    """Generic junk detector: empty/too short, no alphanumerics, punctuation-only, too long."""
    t = _norm_text(s)
    if len(t) < min_char_len:
        return True
    if len(t) > max_len:
        return True
    if _PUNCT_ONLY_RE.fullmatch(t):
        return True
    if sum(ch.isalnum() for ch in t) < min_alnum:
        return True
    return False

def _read_relation(data: Dict[str, Any]) -> str:
    """Robustly read relation from common keys."""
    return _norm_text(data.get("rel") or data.get("relation") or data.get("label") or "")

def _read_confidence(data: Dict[str, Any]) -> float:
    try:
        return float(data.get("confidence", 0.0))
    except Exception:
        return 0.0

def clean_graph(
    G: nx.MultiDiGraph,
    *,
    # text hygiene
    min_label_chars: int = 2,
    min_label_alnum: int = 1,
    max_label_len: int = 120,
    min_rel_chars: int = 2,
    max_rel_len: int = 60,
    # semantics
    drop_self_loops: bool = True,
    allow_self_relations = frozenset({"same_as", "equivalent_to", "alias_of", "equal"}),
    min_confidence: float = 0.0,    # set e.g. 0.5 if you want to drop low-confidence edges
    # dedup policy
    dedup_by: Tuple[str, ...] = ("u", "v", "rel"),   # group edges by these; keep best confidence
    keep_max_confidence: bool = True,
    # post
    remove_isolates: bool = True,
    return_stats: bool = False,
) -> Union[nx.MultiDiGraph, Tuple[nx.MultiDiGraph, Dict[str, int]]]:
    """
    Generic graph cleaner:
      - Removes edges with empty/junk head, tail, or relation.
      - Optionally removes self loops (unless relation is allowed).
      - Optionally removes edges below a confidence threshold.
      - Deduplicates by (u,v,rel) keeping highest confidence.
      - Removes isolated nodes after edge filtering.

    Works on nx.MultiDiGraph with nodes carrying 'label' when present.
    """
    stats = dict(
        total_edges=G.number_of_edges(),
        removed_empty=0,
        removed_junk=0,
        removed_selfloops=0,
        removed_lowconf=0,
        removed_dupes=0,
        removed_isolates=0,
        kept=0,
    )

    # Pass 1: build a candidate list of clean edges (with normalized features)
    candidates = []  # list of (u, v, k, data, norm_head, norm_rel, norm_tail)
    for u, v, k, data in G.edges(keys=True, data=True):
        # Read head/tail labels (fallback to node ids), normalize for checks
        head_label = _norm_text(G.nodes[u].get("label", u))
        tail_label = _norm_text(G.nodes[v].get("label", v))
        rel = _read_relation(data)

        # Empty checks
        if not head_label or not tail_label or not rel:
            stats["removed_empty"] += 1
            continue

        # Text hygiene checks
        if _looks_bad(head_label, min_char_len=min_label_chars, min_alnum=min_label_alnum, max_len=max_label_len) \
           or _looks_bad(tail_label, min_char_len=min_label_chars, min_alnum=min_label_alnum, max_len=max_label_len):
            stats["removed_junk"] += 1
            continue

        if _looks_bad(rel, min_char_len=min_rel_chars, min_alnum=1, max_len=max_rel_len):
            stats["removed_junk"] += 1
            continue

        # Self-loop policy
        if drop_self_loops and (u == v):
            rel_low = rel.lower()
            if rel_low not in allow_self_relations:
                stats["removed_selfloops"] += 1
                continue

        # Confidence policy
        conf = _read_confidence(data)
        if conf < min_confidence:
            stats["removed_lowconf"] += 1
            continue

        # Normalize relation back onto edge (unify key)
        data = dict(data)  # shallow copy to avoid mutating original graph
        data["rel"] = rel

        candidates.append((u, v, k, data, head_label, rel, tail_label))

    # Pass 2: deduplicate by grouping key (default: (u, v, rel))
    # Keep the edge with the highest confidence; break ties by longer rag_ctx or last-in order.
    groups: Dict[Tuple[str, str, str], Tuple[int, Tuple]] = {}
    def _group_key(u, v, rel):
        return (u, v, rel) if dedup_by == ("u","v","rel") else tuple()

    for idx, (u, v, k, data, h, r, t) in enumerate(candidates):
        key = (u, v, r) if dedup_by == ("u","v","rel") else (u, v, r)
        conf = _read_confidence(data)
        prev = groups.get(key)
        if not prev:
            groups[key] = (idx, (u, v, k, data, h, r, t, conf))
        else:
            _, (u0, v0, k0, d0, h0, r0, t0, conf0) = prev
            take_new = conf > conf0 if keep_max_confidence else False
            if conf == conf0:
                # Favor the one that carries more context (if present)
                ctx_len_new = len((data.get("rag_ctx") or "")) 
                ctx_len_old = len((d0.get("rag_ctx") or ""))
                if ctx_len_new > ctx_len_old:
                    take_new = True
            if take_new:
                groups[key] = (idx, (u, v, k, data, h, r, t, conf))

    # Build a fresh MultiDiGraph with cleaned edges
    H = nx.MultiDiGraph()
    # Re-add nodes with their labels (preserve original labels if present)
    for n, nd in G.nodes(data=True):
        lab = _norm_text(nd.get("label", n))
        if not lab:
            lab = str(n)
        H.add_node(n, **{**nd, "label": lab})

    # Add deduped edges
    for _, (_idx, (u, v, _k, data, h, r, t, conf)) in groups.items():
        # ensure nodes exist (added above) and add edge
        H.add_edge(u, v, **data)

    stats["removed_dupes"] = len(candidates) - len(groups)
    stats["kept"] = H.number_of_edges()

    # Remove isolates if requested
    if remove_isolates:
        isolates = [n for n, deg in H.degree() if deg == 0]
        H.remove_nodes_from(isolates)
        stats["removed_isolates"] = len(isolates)

    return (H, stats) if return_stats else H