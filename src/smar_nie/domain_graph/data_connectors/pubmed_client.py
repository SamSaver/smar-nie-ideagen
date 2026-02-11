
# repos/pubmed_client.py
from metapub import PubMedFetcher, FindIt
from metapub.pubmedcentral import get_pmcid_for_otherid
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import sleep
import time
import os
from lxml import etree
from typing import Iterable, List, Set, Optional, Tuple
import random, requests, io
from smar_nie.utils.text_utils import Document
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader

from smar_nie.utils.normalization import normalize
from smar_nie.domain_graph.data_connectors.pmc_fulltext import _pmc_efetch_text


USER_AGENT = "Mozilla/5.0 (compatible; SMAR-NIE/0.1; +https://example.org)"
HTML_TIMEOUT = 12
PDF_TIMEOUT = 20
MAX_DOC_CHARS = 200_000   # cap to protect downstream embedding costs


# --- NEW: fast batched EFETCH for title+abstract (when fulltext_mode == "none") ---

EUTILS_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
NCBI_API_KEY = os.getenv("NCBI_API_KEY")  # optional, if you have one

def _efetch_abstracts_batched(pmids, batch_size=200, pause_s=0.35, retries=3, timeout=12):
    """
    Returns dict[pmid] -> (title, abstract) using batched efetch XML calls.
    Abstracts only. Very fast compared to per-PMID metapub fetch.
    """
    out = {}
    pmids = [str(p) for p in pmids if p]
    for i in range(0, len(pmids), batch_size):
        chunk = pmids[i:i+batch_size]
        params = {
            "db": "pubmed",
            "id": ",".join(chunk),
            "retmode": "xml",
        }
        if NCBI_API_KEY:
            params["api_key"] = NCBI_API_KEY

        last_err = None
        for a in range(retries):
            try:
                r = requests.get(EUTILS_EFETCH_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
                if r.status_code == 200 and r.content:
                    root = etree.fromstring(r.content)
                    for art in root.findall(".//PubmedArticle"):
                        pmid_el = art.find(".//PMID")
                        pmid = pmid_el.text.strip() if pmid_el is not None else None
                        title_el = art.find(".//ArticleTitle")
                        title = (title_el.text or "").strip() if title_el is not None else ""
                        abst_el = art.find(".//Abstract/AbstractText")
                        abstract = (abst_el.text or "").strip() if abst_el is not None else ""
                        if pmid and (title or abstract):
                            out[pmid] = (title, abstract)
                    break
                last_err = RuntimeError(f"efetch HTTP {r.status_code}")
            except Exception as e:
                last_err = e
            if a < retries - 1:
                time.sleep(pause_s)
        # polite pause between batches
        time.sleep(pause_s)
    return out

def _paged_pmids_for_query(
    fetch: PubMedFetcher,
    kw: str,
    per_kw_limit: int,
    page_size: int,
    max_retries: int = 3,
    backoff_base: float = 0.4,
):
    """
    Generator yielding PMIDs for a keyword using paginated ESearch (retstart/retmax).
    Stops at per_kw_limit or when no more results.
    """
    collected = 0
    retstart = 0
    last_err = None

    while collected < per_kw_limit:
        retmax = min(page_size, per_kw_limit - collected)
        delay = backoff_base
        for attempt in range(1, max_retries + 1):
            try:
                pmids = fetch.pmids_for_query(kw, retmax=retmax, retstart=retstart) or []
                if not pmids:
                    return
                for pmid in pmids:
                    yield str(pmid)
                n = len(pmids)
                collected += n
                retstart += n
                last_err = None
                break
            except Exception as e:
                last_err = e
                if attempt == max_retries:
                    return
                sleep(delay + random.uniform(0, delay / 2))
                delay *= 2
        # polite pause to avoid hammering E-utilities
        sleep(0.1)

def _extract_html_main_text(html_bytes: bytes) -> str:
    soup = BeautifulSoup(html_bytes, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.extract()
    # Heuristic: concatenate <article> or <main>; fallback to paragraphs
    article = soup.find(["article", "main"])
    if article:
        text = " ".join(p.get_text(separator=" ", strip=True) for p in article.find_all(["p","h1","h2","h3","li"]))
    else:
        text = " ".join(p.get_text(separator=" ", strip=True) for p in soup.find_all("p"))
    return text

def _extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join(pages)
    except Exception:
        return ""    

def _fetch_pmc_fulltext_if_available(pmid: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        pmcid = get_pmcid_for_otherid(pmid)  # example: "PMC1234567"
        if not pmcid:
            return (None, None)
        # print(f"PMCID: {pmcid}")
        text = _pmc_efetch_text(pmcid, retries=2, backoff=0.75, keep_captions=False)
        if text and len(text) > 500:  # crude sanity check
            return (text, f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/")
    except Exception:
        pass
    return (None, None)

def _fetch_fulltext_from_findit(pmid: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (fulltext, url) or (None, None) if not accessible.
    """
    try:
        src = FindIt(int(pmid))
        if not src or not src.url:
            return (None, None)
        url = src.url

        # Try HTML
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=HTML_TIMEOUT)
            ctype = r.headers.get("content-type", "").lower()
            if "text/html" in ctype or r.text.startswith("<!DOCTYPE html") or "<html" in r.text[:2048].lower():
                text = _extract_html_main_text(r.content)
                if text and len(text) > 500:
                    return (text, url)
        except Exception:
            pass

        # Try PDF if direct link or via a quick HEAD/content-type
        try:
            if not url.lower().endswith(".pdf"):
                # try to locate PDF link in the HTML page (simple heuristic)
                r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=HTML_TIMEOUT)
                soup = BeautifulSoup(r.content, "lxml")
                cand = soup.find("a", href=lambda h: isinstance(h, str) and h.lower().endswith(".pdf"))
                if cand:
                    url_pdf = cand["href"]
                    if url_pdf.startswith("/"):
                        from urllib.parse import urljoin
                        url_pdf = urljoin(url, url_pdf)
                else:
                    url_pdf = None
            else:
                url_pdf = url

            if url_pdf:
                pr = requests.get(url_pdf, headers={"User-Agent": USER_AGENT}, timeout=PDF_TIMEOUT)
                if pr.status_code == 200 and "application/pdf" in pr.headers.get("content-type","").lower():
                    text = _extract_pdf_text(pr.content)
                    if text and len(text) > 500:
                        return (text, url_pdf)
        except Exception:
            pass

        return (None, None)
    except Exception:
        return (None, None)

def search_pubmed_dtfs(
    keywords: Iterable[str],
    max_per_kw: int = 5,
    max_workers: int = 8,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    fulltext_mode: str = "none",
    # NEW:
    max_results_total: Optional[int] = 1200,
    page_size: int = 200,            # ESearch page size (safe)
    use_batched_efetch: bool = True
) -> List[Document]:
    """
    Paginated PubMed search + concurrent EFetch.
    - De-dupes PMIDs across keywords
    - Optional global cap via max_results_total
    - Bounded concurrency for article fetch
    - Optional PMC/fulltext enrichment
    """
    import time
    # t0 = time.time()
    fetch = PubMedFetcher()

    # 1) Collect & dedupe PMIDs with pagination
    all_pmids: Set[str] = set()
    for kw in keywords:
        for pmid in _paged_pmids_for_query(fetch, kw, per_kw_limit=max_per_kw,
                                           page_size=page_size,
                                           max_retries=max_retries,
                                           backoff_base=backoff_base):
            if pmid:
                all_pmids.add(pmid)
            if max_results_total is not None and len(all_pmids) >= max_results_total:
                break
        if max_results_total is not None and len(all_pmids) >= max_results_total:
            break

    if not all_pmids:
        # print(f"[SUB-STEP] Pubmed Fetching DONE in {time.time()-t0:.1f}s")
        # print(f"Pubmed documents fetched: 0")
        return []

    # 2) Concurrent article fetch with retries/backoff
    def fetch_article(pmid: str):
        delay = backoff_base
        for attempt in range(1, max_retries + 1):
            try:
                art = fetch.article_by_pmid(pmid)
                return art, None
            except Exception as e:
                if attempt == max_retries:
                    return None, e
                sleep(delay + random.uniform(0, delay / 2))
                delay *= 2

    dtfs: List[Document] = []
    if fulltext_mode == "none" and use_batched_efetch:
        # apply global cap before fetching
        pmids_list = list(all_pmids)
        if max_results_total is not None:
            pmids_list = pmids_list[:max_results_total]

        title_abs = _efetch_abstracts_batched(pmids_list, batch_size=page_size)
        for pmid, (title, abstract) in title_abs.items():
            text = normalize(f"{title}\n\n{abstract}") if (title or abstract) else ""
            if not text:
                continue
            dtfs.append(
                Document(
                    doc_id=f"PMID:{pmid}",
                    source="pubmed",
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}",
                    title=title,
                    text=text,
                    meta={"pmid": pmid, "has_fulltext": False}
                )
            )
        # print(f"[SUB-STEP] Pubmed Fetching DONE in {time.time()-t0:.1f}s")
        # print(f"Pubmed documents fetched: {len(dtfs)}")
        return dtfs
    
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fetch_article, pmid): pmid for pmid in all_pmids}
        for fut in as_completed(futures):
            pmid = futures[fut]
            art, err = fut.result()
            if not art:
                continue

            title = (art.title or "").strip()
            abstract = (art.abstract or "").strip()

            # Optional full-text step
            fulltext, src_url = (None, None)
            if fulltext_mode == "none":
                fulltext = None
            elif fulltext_mode == "pmc_only":
                fulltext, src_url = _fetch_pmc_fulltext_if_available(pmid)
            else:  # "best_effort"
                fulltext, src_url = _fetch_fulltext_from_findit(pmid)

            if fulltext:
                text = normalize(fulltext)
                url = src_url or f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"
            elif abstract:
                text = normalize(f"{title}\n\n{abstract}")
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"
            else:
                continue

            dtfs.append(
                Document(
                    doc_id=f"PMID:{pmid}",
                    source="pubmed",
                    url=url,
                    title=title,
                    text=text,
                    meta={"pmid": pmid, "has_fulltext": bool(fulltext)}
                )
            )

    # print(f"[SUB-STEP] Pubmed Fetching DONE in {time.time()-t0:.1f}s")
    # print(f"Pubmed documents fetched: {len(dtfs)}")
    return dtfs
