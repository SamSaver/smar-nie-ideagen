# gd_builder_ramped.py
import os, time, math
from collections import defaultdict
from typing import List
import numpy as np
import networkx as nx
from concurrent.futures import ThreadPoolExecutor

from smar_nie.domain_graph.stc import STC
from smar_nie.domain_graph.ie.triple_extractor_rule import RuleTripleExtractor
from smar_nie.domain_graph.ie.triple_extractor_llm import extract_triples_llm
from smar_nie.domain_graph.data_connectors.pubmed_client import search_pubmed_dtfs
from smar_nie.domain_graph.data_connectors.arxiv_client import search_arxiv_dtfs
from smar_nie.domain_graph.data_connectors.wikidata_client import wd_search_entity, wikidata_qids_to_wikipedia_dtfs
from smar_nie.utils.graph_utils import merge_Gp_into_Gd, add_triples, clean_graph
from smar_nie.utils.text_utils import Document, Triple
from smar_nie.domain_graph.data_connectors.wd_boost import wikidata_boost_from_labels


class BuildBudget:
    def __init__(self,
                 target_triples=2000,
                 max_minutes=8,
                 start_docs_per_kw=12,
                 max_docs_per_kw=60,
                 docs_step=12,
                 stc_top_m_start=400,
                 stc_top_m_step=200,
                 stc_top_m_max=1200,
                 llm_chunk_cap=16,
                 llm_max_triples=400,
                 # --- NEW: fetcher controls ---
                 pubmed_max_results_total=None,
                 pubmed_page_size=200,
                 pubmed_fulltext_mode="none",   # FAST: abstracts only
                 arxiv_max_results_total=None,
                 arxiv_page_size=100,
                 arxiv_min_cos_after_rerank=0.2,
                 # NEW
                 arxiv_max_keywords=8,
                 arxiv_delay_seconds=2.0,
                 arxiv_parallel_keywords=True,
                 arxiv_kw_max_workers=4):

        self.target_triples = target_triples
        self.max_minutes = max_minutes
        self.start_docs_per_kw = start_docs_per_kw
        self.max_docs_per_kw = max_docs_per_kw
        self.docs_step = docs_step
        self.stc_top_m_start = stc_top_m_start
        self.stc_top_m_step = stc_top_m_step
        self.stc_top_m_max = stc_top_m_max
        self.llm_chunk_cap = llm_chunk_cap
        self.llm_max_triples = llm_max_triples
        # --- NEW: fetcher controls ---
        self.pubmed_max_results_total = pubmed_max_results_total
        self.pubmed_page_size = pubmed_page_size
        self.pubmed_fulltext_mode = pubmed_fulltext_mode
        self.arxiv_max_results_total = arxiv_max_results_total
        self.arxiv_page_size = arxiv_page_size
        self.arxiv_min_cos_after_rerank = arxiv_min_cos_after_rerank
        self.arxiv_max_keywords = arxiv_max_keywords
        self.arxiv_delay_seconds = arxiv_delay_seconds
        self.arxiv_parallel_keywords = arxiv_parallel_keywords
        self.arxiv_kw_max_workers = arxiv_kw_max_workers



class CachedEmbedder:
    def __init__(self, embed_func):
        import hashlib
        self.embed = embed_func
        self._cache = {}
        self._h = hashlib.sha1
    def __call__(self, texts: List[str], normalize=True):
        todo, order, vecs = [], [], []
        for t in texts:
            k = self._h(t.encode("utf-8")).hexdigest()
            order.append(k)
            if k not in self._cache:
                todo.append((k, t))
        if todo:
            arr = self.embed([t for _, t in todo], normalize=normalize)
            for (k, _), v in zip(todo, arr):
                self._cache[k] = v
        for k in order:
            vecs.append(self._cache[k])
        import numpy as np
        return np.vstack(vecs)

class DomainKGBuilder:
    def __init__(self, embed_func, azure_openai_client=None, model_deployment="gpt-4o"):
        self.embed = CachedEmbedder(embed_func)
        self.azure_openai = azure_openai_client
        self.model_deployment = model_deployment
        self.budget = None

    def _collect_dtfs(self, kw_texts, per_kw, prompt_text):
        dtfs: List[Document] = []

        def _pubmed():
            return search_pubmed_dtfs(
                kw_texts,
                max_per_kw=per_kw,
                max_workers=15,
                max_retries=3,
                backoff_base=0.4,
                fulltext_mode=self.budget.pubmed_fulltext_mode,
                max_results_total=self.budget.pubmed_max_results_total,
                page_size=self.budget.pubmed_page_size,
            )

        def _arxiv():
            return search_arxiv_dtfs(
                keywords=kw_texts,
                max_results_per_query=per_kw,
                embed_func=self.embed,
                prompt_text=prompt_text,
                top_k_after_rerank=max(per_kw, 80),
                min_cos_after_rerank=self.budget.arxiv_min_cos_after_rerank,
                max_results_total=self.budget.arxiv_max_results_total,
                page_size=self.budget.arxiv_page_size,
                max_keywords=self.budget.arxiv_max_keywords,
                delay_seconds=self.budget.arxiv_delay_seconds,
                parallel_keywords=self.budget.arxiv_parallel_keywords,
                kw_max_workers=self.budget.arxiv_kw_max_workers,
            )

        # Run PubMed + arXiv in parallel
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_pub = ex.submit(_pubmed)
            f_arx = ex.submit(_arxiv)
            dtfs_pub = f_pub.result()
            dtfs_arx = f_arx.result()

        dtfs += dtfs_pub
        dtfs += dtfs_arx

        # Wikidata/Wikipedia
        # t0 = time.time()
        qids = [wd_search_entity(k) for k in kw_texts]
        # print(f"[SUB-STEP] wikidata_search_entity (For all keywords) Search DONE in {time.time()-t0:.1f}s")
        qids = [q for q in qids if q]
        # t0 = time.time()
        dtfs += wikidata_qids_to_wikipedia_dtfs(qids)
        # print(f"[SUB-STEP] Wikipedia data fetched for each entity qid in {time.time()-t0:.1f}s")
        # print(f"Wikidata/Wikipedia documents fetched: {len(dtfs)}")

        # de-dup by doc_id
        seen, out = set(), []
        for d in dtfs:
            if d.doc_id in seen:
                continue
            seen.add(d.doc_id)
            out.append(d)
        return out
    
    def build_Gd(self, Gp: nx.DiGraph, prompt_text: str, search_keywords: List[str],
                 budget: BuildBudget = BuildBudget()) -> nx.DiGraph:
        """
        One-shot build:
        - Fetch once (large per_kw = max_docs_per_kw).
        - Single STC ranking pass (large top_m).
        - Rule IE on ranked chunks.
        - LLM IE on low-coverage chunks (delta only).
        - If still below target and within time, do Wikidata boost.
        """
        self.budget = budget
        # start_t = time.time()
        Gd = merge_Gp_into_Gd(Gp)
        kw_texts = list({w.lower().strip() for w in search_keywords if w.strip()})

        # -------- ONE-SHOT FETCH (no ramping) --------
        per_kw = budget.max_docs_per_kw
        dtfs: List[Document] = self._collect_dtfs(kw_texts, per_kw, prompt_text)
        if not dtfs:
            return clean_graph(Gd)

        # -------- ONE-SHOT STC RANKING --------
        # Use a large top_m in one pass (caller will set larger values for non-quick mode)
        stc_top_m = min(budget.stc_top_m_max, max(budget.stc_top_m_start, 1500))
        stc = STC(embed_func=self.embed, block_size=3, max_sents_per_doc=220, use_fast_split=True)
        ranked_chunks = stc.rank_chunks(dtfs, prompt_text, top_m=stc_top_m)

        # -------- RULE IE --------
        rule_ie = RuleTripleExtractor()
        t0 = time.time()
        kg1 = rule_ie.extract(ranked_chunks, kw_set=set(kw_texts))
        # print(f"[SUB-STEP] Rule Based Triple Extractor DONE in {time.time()-t0:.1f}s")
        add_triples(Gd, kg1)
        if Gd.number_of_edges() >= budget.target_triples:
            # print(f"[SUB-STEP] Target hit after Rule IE: {Gd.number_of_edges()} edges")
            return clean_graph(Gd)

        # -------- LLM IE (delta / low-coverage chunks only) --------
        if self.azure_openai and ranked_chunks:

            # coverage from Rule-IE at doc level
            doc_cov = defaultdict(int)
            for t in kg1:
                did = t.attrs.get("doc_id", "")
                if did:
                    doc_cov[did] += 1

            # 1) prioritize low-coverage docs
            low_cov = [c for c in ranked_chunks if doc_cov.get(c.doc_id, 0) < 2]

            # 2) pick at most 2 chunks per doc in first sweep
            picked, per_doc = [], defaultdict(int)
            cap = budget.llm_chunk_cap

            for c in low_cov:
                if per_doc[c.doc_id] < 2:
                    picked.append(c)
                    per_doc[c.doc_id] += 1
                if len(picked) >= cap:
                    break

            # 3) fill remainder from global ranked, max 3 per doc
            if len(picked) < cap:
                for c in ranked_chunks:
                    if per_doc[c.doc_id] >= 3:
                        continue
                    if c in picked:
                        continue
                    picked.append(c)
                    per_doc[c.doc_id] += 1
                    if len(picked) >= cap:
                        break

            topN = picked

            t0 = time.time()
            kg2 = extract_triples_llm(self.azure_openai, prompt_text, topN,
                                      model_deployment=self.model_deployment)
            # print(f"[SUB-STEP] LLM based Triple Extractor DONE in {time.time()-t0:.1f}s")
            # print(f"Length of LLM based triples: {len(kg2)}")
            add_triples(Gd, kg2)

        # -------- EARLY BOOST if still below target (and within time) --------
        # elapsed_min = (time.time() - start_t)/60.0
        # if Gd.number_of_edges() < budget.target_triples and elapsed_min <= budget.max_minutes:
        #     # gather candidate node labels already in Gd
        #     node_labels = []
        #     for n, d in Gd.nodes(data=True):
        #         lab = d.get("label") or (n if isinstance(n, str) else None)
        #         if lab and len(lab) <= 80:
        #             node_labels.append(lab)
        #     node_labels = list(dict.fromkeys(node_labels))[:200]  # cap
        #     t0 = time.time()
        #     boost_triples = wikidata_boost_from_labels(node_labels, per_entity_cap=40)
        #     print(f"[SUB-STEP] WIKIDATA Label Boosting DONE in {time.time()-t0:.1f}s")
        #     print(f"Length of boost triples: {len(boost_triples)}")
        #     add_triples(Gd, [Triple(head=h,rel=r,tail=t,attrs={"source":"wikidata_boost","confidence":0.7})
        #                      for (h,r,t) in boost_triples])

        # print(f"[SUB-STEP] One-shot build summary → edges={Gd.number_of_edges()}")
        return clean_graph(Gd)

