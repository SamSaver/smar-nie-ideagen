# gp_enrich_openkg.py
from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Tuple, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
import networkx as nx
import typer
from pathlib import Path

from smar_nie.prompts.gp_enricher_prompt import _call_llm_for_batch, LLM_FILTER_SYSTEM
from smar_nie.utils.azure import _make_client, make_azure_embed_func


class GpEnricher:
    def __init__(
            self, 
            client: Optional[Any] = None, 
            emb_client: Optional[Any] = None,
            use_cache: bool = True, 
            temperature: float = 0.2,
            embed_func_override=None
        ):
        self.client = client or _make_client()
        if embed_func_override is not None:
            self._embed_texts = embed_func_override # use local embedder
        else:
            if not emb_client:
                emb_client = _make_client(type="embedding")
            self._embed_texts = make_azure_embed_func(
                emb_client,
                deployment_env_var="AZURE_OPENAI_EMBED_DEP_NAME",
                batch_size=64,
            )
        self.use_cache = use_cache
        self.temperature = float(temperature)
        self._cache: Dict[Tuple[str, float], Dict[str, Any]] = {}

    # ------------------ K_i selection (LLM) ------------------
    def select_kis_via_llm(
        self,
        triples: List[Tuple[str, str, str]],
        batch_size: int = 50,
        return_with_reasons: bool = False,
    ) -> Tuple[List[str], Optional[List[Dict[str, Any]]]]:
        """
        triples: list of (subj, pred, obj)
        returns: (unique_kis, selection_records?)  # records only if return_with_reasons=True
        """
        dict_triples = [{"subj": s or "", "pred": p or "", "obj": o or ""} for (s, p, o) in triples]
        unique_k: List[str] = []
        seen: Set[str] = set()
        records: List[Dict[str, Any]] = []

        for i in range(0, len(dict_triples), batch_size):
            batch = dict_triples[i : i + batch_size]
            out = _call_llm_for_batch(self.client, batch)
            sel = out.get("selections", [])
            for item in sel:
                k_i = (item.get("k_i") or "").strip()
                if k_i and k_i.lower() not in {"thing", "item", "entity", "concept", "idea"}:
                    if k_i not in seen:
                        seen.add(k_i)
                        unique_k.append(k_i)
                if return_with_reasons:
                    try:
                        abs_idx = i + int(item.get("index", 0))
                    except (TypeError, ValueError):
                        abs_idx = i
                    records.append(
                        {"abs_index": abs_idx, "k_i": k_i, "source": item.get("source"), "reason": item.get("reason")}
                    )
        return unique_k, (records if return_with_reasons else None)

    # ------------------ Math & pooling ------------------
    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        import math
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        return 0.0 if na == 0 or nb == 0 else dot / (na * nb)

    @staticmethod
    def _pool_triple(emb_s, emb_p, emb_o, weights=(1.0, 1.0, 1.0), l2_norm=True):
        w = np.asarray(weights, dtype=float)
        emb_s, emb_p, emb_o = np.asarray(emb_s), np.asarray(emb_p), np.asarray(emb_o)
        e = (emb_s * w[0] + emb_p * w[1] + emb_o * w[2]) / (w.sum() + 1e-9)
        if l2_norm:
            n = np.linalg.norm(e)
            if n > 0:
                e = e / n
        return e

    # ------------------ Open KG helpers ------------------
    @staticmethod
    def googlekg_search(query: str, limit: int = 3, lang: str = "en") -> List[Dict[str, Any]]:
        api_key = os.getenv("GOOGLE_KG_API_KEY")
        if not api_key:
            return []
        url = "https://kgsearch.googleapis.com/v1/entities:search"
        params = {"query": query, "key": api_key, "limit": limit, "indent": False, "languages": lang}
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return []
        data = r.json()
        return data.get("itemListElement", [])

    @staticmethod
    def _extract_wikipedia_url(kg_result: Dict[str, Any]) -> Optional[str]:
        res = kg_result.get("result", {})
        ddesc = res.get("detailedDescription", {})
        url = ddesc.get("url")
        if url and "wikipedia.org/wiki/" in url:
            return url
        return None

    @staticmethod
    def _wikipedia_to_qid(wiki_url: str, lang: str = "en") -> Optional[str]:
        WD_API = "https://www.wikidata.org/w/api.php"
        try:
            title = wiki_url.split("/wiki/")[-1]
            params = {"action": "wbgetentities", "sites": f"{lang}wiki", "titles": title, "format": "json"}
            r = requests.get(WD_API, params=params, timeout=20, headers={"User-Agent": "GpEnrich/1.0"})
            if r.status_code != 200:
                return None
            ent = r.json().get("entities", {})
            for qid, _ in ent.items():
                if qid.startswith("Q"):
                    return qid
        except Exception:
            return None
        return None

    @staticmethod
    def wd_outgoing_triples(qid: str, limit: int = 40, lang: str = "en") -> List[Tuple[str, str, str, str, str, str]]:
        """
        Returns list of (qid, s_label, p_label, o_label, p_id, o_qid)
        """
        WD_SPARQL = "https://query.wikidata.org/sparql"
        allow = ["P31", "P279", "P361", "P527", "P366", "P2283", "P2175", "P1542", "P4945"]
        prop_filter = ", ".join(f"wdt:{p}" for p in sorted(set(allow)))
        query = f"""
        PREFIX wd: <http://www.wikidata.org/entity/>
        PREFIX wdt: <http://www.wikidata.org/prop/direct/>
        PREFIX wikibase: <http://wikiba.se/ontology#>
        PREFIX bd: <http://www.bigdata.com/rdf#>

        SELECT ?s ?sLabel ?prop ?propLabel ?o ?oLabel WHERE {{
          VALUES ?s {{ wd:{qid} }}
          ?s ?pdir ?o .
          FILTER(STRSTARTS(STR(?pdir), STR(wdt:)))
          ?prop wikibase:directClaim ?pdir .
          FILTER(?pdir IN ({prop_filter}))
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{lang},en". }}
        }}
        LIMIT {limit}
        """
        headers = {"Accept": "application/sparql-results+json", "User-Agent": "GpEnrich/1.0"}
        r = requests.get(WD_SPARQL, params={"query": query}, headers=headers, timeout=60)
        if r.status_code != 200:
            return []
        rows = r.json().get("results", {}).get("bindings", [])
        out: List[Tuple[str, str, str, str, str, str]] = []
        for b in rows:
            s_label = b.get("sLabel", {}).get("value", "")
            p_label = b.get("propLabel", {}).get("value", "")
            o_label = b.get("oLabel", {}).get("value", "")
            p_uri = b.get("prop", {}).get("value", "")
            o_uri = b.get("o", {}).get("value", "")
            p_id = p_uri.split("/")[-1] if p_uri else ""
            o_qid = o_uri.split("/")[-1] if "/entity/" in o_uri else ""
            out.append((qid, s_label, p_label, o_label, p_id, o_qid))
        return out

    @staticmethod
    def dbpedia_outgoing(label: str, limit: int = 30, lang: str = "en") -> List[Tuple[str, str, str]]:
        DBPEDIA_SPARQL = "https://dbpedia.org/sparql"
        query = f"""
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?p ?pLabel ?o ?oLabel WHERE {{
          ?s rdfs:label "{label}"@{lang} .
          ?s ?p ?o .
          OPTIONAL {{ ?p rdfs:label ?pLabel . FILTER(LANG(?pLabel)="{lang}") }}
          OPTIONAL {{ ?o rdfs:label ?oLabel . FILTER(LANG(?oLabel)="{lang}") }}
          FILTER( isIRI(?o) && STRSTARTS(STR(?p), "http://dbpedia.org/ontology/") )
        }} LIMIT {limit}
        """
        headers = {"Accept": "application/sparql-results+json"}
        r = requests.get(DBPEDIA_SPARQL, params={"query": query}, headers=headers, timeout=30)
        if r.status_code != 200:
            return []
        rows = r.json().get("results", {}).get("bindings", [])
        out = []
        for b in rows:
            p_label = b.get("pLabel", {}).get("value") or b.get("p", {}).get("value", "").split("/")[-1]
            o_label = b.get("oLabel", {}).get("value") or b.get("o", {}).get("value", "")
            out.append((label, p_label, o_label))
        return out

    @staticmethod
    def _chunk(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i : i + n]

    # ------------------ LLM filter candidates ------------------
    def llm_filter_candidates(
        self,
        prompt_text: str,
        gp_triples: List[Tuple[str, str, str]],
        candidate_triples: List[Dict[str, Any]],
        model: Optional[str] = None,
        max_candidates_per_call: int = 120,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        model = model or "gpt-4o"
        accepted_all: List[Dict[str, Any]] = []
        search_keywords_all: List[str] = []

        seen_gp = set()
        gp_list = []
        for (s, p, o) in gp_triples:
            key = (s.lower(), p.lower(), o.lower())
            if key in seen_gp:
                continue
            seen_gp.add(key)
            gp_list.append({"subject": s, "predicate": p, "object": o})

        for batch in self._chunk(candidate_triples, max_candidates_per_call):
            payload = {
                "prompt": prompt_text,
                "gp_triples": gp_list,
                "candidate_triples": [
                    {
                        "subject": it.get("s", ""),
                        "predicate": it.get("p", ""),
                        "object": it.get("o", ""),
                        "source": it.get("source", ""),
                        "meta": it.get("meta", {}),
                    }
                    for it in batch
                ],
                "instructions": (
                    "Return JSON with keys {accepted: [...], rejected_count, search_keywords?}. "
                    "Each accepted item: {subject,predicate,object,source,reason,confidence}."
                ),
            }
            messages = [
                {"role": "system", "content": LLM_FILTER_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]

            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=messages,
                )
                data = json.loads(resp.choices[0].message.content)
                accepted = data.get("accepted", [])
                search_keywords = data.get("search_keywords", [])
                search_keywords_all.extend(search_keywords)
                for t in accepted:
                    s = (t.get("subject") or "").strip()
                    p = (t.get("predicate") or "").strip()
                    o = (t.get("object") or "").strip()
                    if not (s and p and o):
                        continue
                    accepted_all.append(
                        {
                            "s": s,
                            "p": p,
                            "o": o,
                            "source": t.get("source", ""),
                            "reason": t.get("reason", ""),
                            "confidence": float(t.get("confidence", 0.7)),
                        }
                    )
            except Exception as e:
                print(f"ERROR in PARSING: {e}")
                continue

        # Deduplicate accepted
        seen = set()
        deduped: List[Dict[str, Any]] = []
        for t in accepted_all:
            key = (t["s"].lower(), t["p"].lower(), t["o"].lower())
            if key in seen:
                continue
            seen.add(key)
            deduped.append(t)
        return deduped, search_keywords_all

    def _gather_candidates_parallel(self, k_list: List[str], max_entities_per_k: int, lang: str, max_workers: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Returns list of dicts: {"s": str, "p": str, "o": str, "source": "wikidata", "meta": {...}}
        """
        def task(k_i: str):
            out = []
            try:
                kg_items = self.googlekg_search(k_i, limit=max_entities_per_k, lang=lang) or []
                for it in kg_items:
                    wiki = self._extract_wikipedia_url(it)
                    if not wiki:
                        continue
                    qid = self._wikipedia_to_qid(wiki, lang=lang)
                    if not qid:
                        continue
                    wt = self.wd_outgoing_triples(qid, limit=40, lang=lang)
                    for _qid, s_label, p_label, o_label, p_id, o_qid in wt:
                        out.append({
                            "s": s_label or "",
                            "p": p_label or "",
                            "o": o_label or "",
                            "source": "wikidata",
                            "meta": {"qid": _qid, "p": p_id, "o_qid": o_qid, "wiki": wiki}
                        })
            except Exception:
                return []
            return out

        results: List[Dict[str, Any]] = []
        if not k_list:
            return results
        with ThreadPoolExecutor(max_workers=min(max_workers, len(k_list))) as ex:
            futs = [ex.submit(task, k) for k in k_list]
            for f in as_completed(futs):
                items = f.result() or []
                results.extend(items)
        # dedup (lowercased triple)
        seen = set()
        deduped = []
        for t in results:
            key = (t["s"].lower(), t["p"].lower(), t["o"].lower())
            if key in seen:
                continue
            seen.add(key); deduped.append(t)
        return deduped

    # ------------------ Enrichment (single entry) ------------------
    def enrich_gp_with_openkg(
        self,
        gp_payload: Dict[str, Any],
        gp_graph: nx.DiGraph,
        prompt_text: str,
        sim_threshold: float = 0.5,
        lang: str = "en",
        use_googlekg: bool = True,
        max_entities_per_k: int = 2,
    ) -> Dict[str, Any]:
        subs = [s["lemma"] for s in gp_payload["terms"]["subjects"]]
        preds = [p["lemma"] for p in gp_payload["terms"]["predicates"]]
        objs = [o["lemma"] for o in gp_payload["terms"]["objects"]]

        triples: List[Tuple[str, str, str]] = []
        for t in gp_payload["triples"]:
            s = subs[t["subject_index"]]
            p = preds[t["predicate_index"]]
            o = objs[t["object_index"]]
            triples.append((s, p, o))

        H = gp_graph.copy()
        added, rejected = [], []
        survivors: List[Dict[str, Any]] = []

        unique_kis, records = self.select_kis_via_llm(triples, batch_size=32, return_with_reasons=True)
        records = records or []

        # (A) Gather candidates for ALL k_i in parallel (Google KG + Wikidata)
        candidates = self._gather_candidates_parallel(unique_kis, max_entities_per_k=max_entities_per_k, lang=lang, max_workers=6)
        if not candidates:
            return {
                "graph": H, "added": [], "rejected": [], 
                "details": {"threshold": sim_threshold},
                "search_keywords": []
            }

        # (B) Precompute pooled embeddings for all prompt triples (already in your code)
        flat_prompt_parts: List[str] = []
        for s_i, p_i, o_i in triples:
            flat_prompt_parts.extend([s_i, p_i, o_i])
        flat_prompt_vecs = self._embed_texts(flat_prompt_parts)
        prompt_triple_embs = [
            self._pool_triple(*flat_prompt_vecs[i:i+3]) for i in range(0, len(flat_prompt_vecs), 3)
        ]

        # (C) Embed ALL candidate triples ONCE
        flat_texts = []
        for t in candidates:
            flat_texts.extend([t["s"], t["p"], t["o"]])
        flat_embs = self._embed_texts(flat_texts)
        cand_trip_embs = [flat_embs[i:i+3] for i in range(0, len(flat_embs), 3)]
        assert len(cand_trip_embs) == len(candidates), "Embedding/candidate count mismatch."

        # (D) Score candidates vs prompt triple set (max similarity)
        for t, (e_s, e_p, e_o) in zip(candidates, cand_trip_embs):
            cand_emb = self._pool_triple(e_s, e_p, e_o)
            sim = 0.0
            for pe in prompt_triple_embs:
                sim = max(sim, self._cosine(pe, cand_emb))
            if sim >= sim_threshold:
                survivors.append({**t, "sim": float(sim)})
            else:
                rejected.append({**t, "sim": float(sim)})

        # (E) Single LLM filter pass (unchanged)
        deployment = os.getenv("AZURE_OPENAI_LLM_DEP_NAME", "gpt-4o")
        accepted, search_keywords = self.llm_filter_candidates(
            prompt_text=prompt_text,
            gp_triples=triples,
            candidate_triples=survivors,
            model=deployment,
            max_candidates_per_call=120,
        )

        # (F) DAG merge (unchanged except reading meta from survivors list)
        seen_edges = set()
        for t in accepted:
            sl, pl, ol = t["s"], t["p"], t["o"]
            meta = next((x["meta"] for x in survivors if x["s"] == sl and x["p"] == pl and x["o"] == ol), {})
            key = ((meta.get("qid", "") or sl.lower()),
                (meta.get("p", "") or pl.lower()),
                (meta.get("o_qid", "") or ol.lower()))
            if key in seen_edges: 
                continue
            seen_edges.add(key)

            u = ("G_o", f"s:{sl.lower()}"); v = ("G_o", f"o:{ol.lower()}")
            if u not in H:
                H.add_node(u, label=sl, role="subject", source=t.get("source",""), **({"qid": meta.get("qid")} if meta else {}))
            if v not in H:
                H.add_node(v, label=ol, role="object", source=t.get("source",""), **({"o_qid": meta.get("o_qid")} if meta else {}))
            H.add_edge(u, v, rel=pl, source=t.get("source",""), sim=t.get("confidence", 0.7), **(meta or {}))
            if not nx.is_directed_acyclic_graph(H):
                H.remove_edge(u, v)
                rejected.append({"s": sl, "p": pl, "o": ol, "sim": t.get("confidence", 0.7), "reason": "cycle"})
            else:
                added.append({"s": sl, "p": pl, "o": ol, "sim": t.get("confidence", 0.7), "source": t.get("source", ""), **(meta or {})})

        return {
            "graph": H,
            "added": added,
            "rejected": rejected,
            "details": {"threshold": sim_threshold},
            "search_keywords": search_keywords,
        }


# ------------------ minimal base-graph builder ------------------
def _build_graph_from_payload(payload: Dict[str, Any]) -> nx.DiGraph:
    """Minimal base graph from payload (no cycle dropping)."""
    G = nx.DiGraph()
    subs = payload["terms"]["subjects"]
    preds = payload["terms"]["predicates"]
    objs = payload["terms"]["objects"]

    for i, s in enumerate(subs):
        G.add_node(("s", i), label=s["lemma"], role="subject", source="prompt", text=s["text"], sid=s["sentence_id"])
    for j, o in enumerate(objs):
        G.add_node(("o", j), label=o["lemma"], role="object", source="prompt", text=o["text"], sid=o["sentence_id"])

    for t in payload["triples"]:
        si, pi, oi = t["subject_index"], t["predicate_index"], t["object_index"]
        p_lemma = preds[pi]["lemma"]
        G.add_edge(("s", si), ("o", oi), rel=p_lemma, sid=t["sentence_id"])
    return G


# ------------------ Typer CLI (single command) ------------------
app = typer.Typer(help="GpEnricher CLI (single command: enrich)")

@app.command("enrich")
def cli_enrich(
    gp_payload_json: Path = typer.Option(..., exists=True, readable=True, help="Gp payload JSON (from parser)"),
    prompt_text: str = typer.Option(..., help="Original user prompt text"),
    graphml_in: Optional[Path] = typer.Option(None, help="Optional base GraphML; if omitted, build from payload"),
    out_graphml: Path = typer.Option(Path("artifacts/graphs/gp_enriched.graphml"), help="Output GraphML"),
    out_json: Path = typer.Option(Path("artifacts/runs/gp_enrich.json"), help="Output JSON (details, no graph)"),
    sim_threshold: float = typer.Option(0.5, help="Similarity threshold for candidate acceptance"),
    lang: str = typer.Option("en", help="Language for KG lookups"),
    no_googlekg: bool = typer.Option(False, help="Disable Google KG resolution"),
    max_entities_per_k: int = typer.Option(2, help="Max entities per k_i from Google KG"),
):
    """
    End-to-end OpenKG enrichment:
    payload -> (optional base graph) -> resolve -> embed -> LLM-filter -> DAG merge
    """
    payload = json.loads(gp_payload_json.read_text(encoding="utf-8"))

    if graphml_in and graphml_in.exists():
        G = nx.read_graphml(graphml_in)
        # NOTE: GraphML doesn't preserve tuple node IDs reliably; for tuple IDs prefer pickle in the future.
    else:
        G = _build_graph_from_payload(payload)

    enricher = GpEnricher()
    result = enricher.enrich_gp_with_openkg(
        gp_payload=payload,
        gp_graph=G,
        prompt_text=prompt_text,
        sim_threshold=sim_threshold,
        lang=lang,
        use_googlekg=(not no_googlekg),
        max_entities_per_k=max_entities_per_k,
    )

    out_graphml.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(result["graph"], out_graphml)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Remove the networkx object from JSON
    slim = {k: v for k, v in result.items() if k != "graph"}
    out_json.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")

    typer.echo(f"Saved GraphML: {out_graphml}")
    typer.echo(f"Saved JSON   : {out_json}")


def cli():
    app()


if __name__ == "__main__":
    cli()
