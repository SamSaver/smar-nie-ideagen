# wd_boost.py
from typing import Iterable, List, Dict, Tuple
from smar_nie.domain_graph.data_connectors.wikidata_client import (
    wd_search_entity, 
    WD_SPARQL, 
    session, 
    _json_or_none
)

ALLOW_PROPS = {
    "P31","P279","P366","P361","P527","P1056","P2283","P2175","P780","P921"  # type, subclass, has part, uses, applied to, symptom, main subject
}

def wd_outgoing_allow(qid: str, limit: int = 60, lang="en") -> List[Tuple[str,str,str,Dict]]:
    sparql = f"""
    SELECT ?s ?sLabel ?prop ?propLabel ?o ?oLabel WHERE {{
      VALUES ?s {{ wd:{qid} }}
      ?s ?pdir ?o .
      FILTER(STRSTARTS(STR(?pdir), STR(wdt:)))
      BIND(STRAFTER(STR(?pdir), STR(wdt:)) AS ?pnum)
      FILTER(?pnum IN ("{'","'.join(sorted(ALLOW_PROPS))}"))
      BIND(IRI(CONCAT(STR(wikibase:), ?pnum)) AS ?prop)
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{lang},en". }}
    }} LIMIT {limit}
    """
    r = session.get(WD_SPARQL, params={"query": sparql, "format": "json"}, timeout=8)
    data = _json_or_none(r)
    out = []
    if not data: return out
    for b in data["results"]["bindings"]:
        sl = b.get("sLabel", {}).get("value","")
        pl = b.get("propLabel", {}).get("value","")
        ol = b.get("oLabel", {}).get("value","")
        out.append((sl, pl, ol, {}))
    return out

def wikidata_boost_from_labels(labels: Iterable[str], per_entity_cap=40) -> List[Tuple[str,str,str]]:
    triples = []
    seen_q = set()
    for lab in labels:
        qid = wd_search_entity(lab)
        if not qid or qid in seen_q: 
            continue
        seen_q.add(qid)
        rows = wd_outgoing_allow(qid, limit=per_entity_cap)
        for sl, pl, ol, _ in rows:
            if sl and pl and ol:
                triples.append((sl, pl.lower(), ol))
    return triples