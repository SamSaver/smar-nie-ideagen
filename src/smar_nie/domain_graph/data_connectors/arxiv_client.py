from __future__ import annotations
import time, random
from typing import List, Iterable, Optional, Callable, Set
import numpy as np
import arxiv
from concurrent.futures import ThreadPoolExecutor, as_completed

from smar_nie.utils.text_utils import Document
from smar_nie.utils.normalization import normalize



def _sleep_with_jitter(base: float):
    time.sleep(base + random.uniform(0, base/3))


def _collect_for_kw(
    q: str,
    max_results_per_query: int,
    page_size: int,
    delay_seconds: float,
    global_cap_left_fn: Callable[[], int],
) -> List[Document]:
    """Fetch arXiv docs for a single keyword using a dedicated Client (thread-safe approach)."""
    docs: List[Document] = []
    try:
        client = arxiv.Client(page_size=page_size, delay_seconds=delay_seconds, num_retries=3)
        search = arxiv.Search(
            query=q,
            max_results=max_results_per_query,
            sort_by=arxiv.SortCriterion.Relevance
        )
        for r in client.results(search):
            if global_cap_left_fn() <= 0:
                break
            arx_id = (r.entry_id or "").split("/")[-1]
            if not arx_id:
                continue
            title = (r.title or "").strip()
            abs_ = (r.summary or "").strip()
            cats = set(r.categories or [])
            docs.append(Document(
                doc_id=f"arXiv:{arx_id}",
                source="arxiv",
                url=r.entry_id,
                title=title,
                text=normalize(f"{title}\n\n{abs_}"),
                meta={"authors":[a.name for a in (r.authors or [])], "categories": list(cats)}
            ))
            if len(docs) % page_size == 0:
                # polite tiny sleep between pages; client adds delay per page already
                _sleep_with_jitter(0.1)
    except Exception:
        # transient issues; just return what we have (often none)
        return docs
    return docs


def search_arxiv_dtfs(
    keywords: Iterable[str],
    *,
    max_results_per_query: int = 60,
    embed_func: Optional[Callable[[List[str], bool], np.ndarray]] = None,
    prompt_text: Optional[str] = None,
    top_k_after_rerank: int = 40,
    min_cos_after_rerank: float = 0.0,
    # parallel/paging controls
    max_results_total: Optional[int] = None,
    page_size: int = 100,
    max_keywords: Optional[int] = 8,
    delay_seconds: float = 2.0,
    parallel_keywords: bool = True,
    kw_max_workers: int = 4,
) -> List[Document]:
    """
    Paginated, throttled arXiv fetcher with optional parallel per-keyword fetch.
    - Select top-K keywords by similarity to prompt (if available).
    - Parallelize across keywords with bounded workers; each thread uses its own Client.
    - Dedup globally; pooled rerank.
    """
    # t0 = time.time()
    kw_list = list(keywords)

    # Top-K keywords by similarity to prompt (if embed_func provided)
    if embed_func is not None and prompt_text and max_keywords:
        pv = embed_func([prompt_text], normalize=True)[0]
        kw_vecs = embed_func(kw_list, normalize=True)
        sims = (kw_vecs @ pv)
        ranked_kw = [kw for _, kw in sorted(zip(sims, kw_list), key=lambda z: z[0], reverse=True)]
        kw_list = ranked_kw[:max_keywords]
    elif max_keywords:
        kw_list = kw_list[:max_keywords]

    # Global cap tracker
    cap = [max_results_total if max_results_total is not None else 10**9]
    def cap_left():
        return cap[0]
    def dec_cap(n):
        cap[0] = max(0, cap[0] - n)

    all_docs: List[Document] = []
    seen_ids: Set[str] = set()

    if parallel_keywords and kw_list:
        # Parallel per keyword with bounded workers
        def task(q):
            # each thread collects its docs with its own client + delay
            docs = _collect_for_kw(q, max_results_per_query, page_size, delay_seconds, cap_left)
            return q, docs

        with ThreadPoolExecutor(max_workers=max(1, kw_max_workers)) as ex:
            futures = [ex.submit(task, q) for q in kw_list]
            for fut in as_completed(futures):
                q, docs = fut.result()
                for d in docs:
                    if d.doc_id in seen_ids:
                        continue
                    if cap_left() <= 0:
                        break
                    seen_ids.add(d.doc_id)
                    all_docs.append(d)
                    dec_cap(1)
                if cap_left() <= 0:
                    break
    else:
        # Sequential (previous behavior)
        for q in kw_list:
            docs = _collect_for_kw(q, max_results_per_query, page_size, delay_seconds, cap_left)
            for d in docs:
                if d.doc_id in seen_ids:
                    continue
                if cap_left() <= 0:
                    break
                seen_ids.add(d.doc_id)
                all_docs.append(d)
                dec_cap(1)
            if cap_left() <= 0:
                break

    # If no embedding or prompt, return pooled docs
    if not all_docs or embed_func is None or not prompt_text:
        # print(f"[SUB-STEP] ArXiv Fetching DONE in {time.time()-t0:.1f}s")
        # print(f"ArXiv documents fetched: {len(all_docs)}")
        return all_docs

    # Pooled rerank
    pv = embed_func([prompt_text], normalize=True)[0]
    X = embed_func([d.text for d in all_docs], normalize=True)
    sims = (X @ pv)
    ranked = [(d, float(s)) for d, s in zip(all_docs, sims)]
    ranked.sort(key=lambda z: z[1], reverse=True)
    ranked = [d for d, s in ranked if s >= min_cos_after_rerank][:top_k_after_rerank]

    # print(f"[SUB-STEP] ArXiv Fetching DONE in {time.time()-t0:.1f}s")
    # print(f"ArXiv documents fetched: {len(ranked)}")
    return ranked
