
# data_connectors/wikidata_client.py
import requests, time
from typing import Optional, List
from bs4 import BeautifulSoup
from smar_nie.utils.text_utils import Document
from smar_nie.utils.normalization import normalize


WD_API = "https://www.wikidata.org/w/api.php"
WD_SPARQL = "https://query.wikidata.org/sparql"
UA = "SMAR-NIE/0.1 (+https://example.org)"
TIMEOUT = 8
RETRIES = 3
BACKOFF = 0.7

session = requests.Session()
session.headers.update({"User-Agent": UA})

def _json_or_none(resp: requests.Response):
    ctype = resp.headers.get("content-type","").lower()
    if resp.status_code != 200 or ("application/json" not in ctype and "application/sparql-results+json" not in ctype):
        return None
    try:
        return resp.json()
    except Exception:
        return None

def wd_search_entity(term: str, lang: str = "en") -> Optional[str]:
    """Robust wbsearchentities with retries; returns QID or None."""
    params = {
        "action": "wbsearchentities",
        "search": term,
        "language": lang,
        "uselang": lang,
        "format": "json",
        "type": "item",
        "limit": 1,
    }
    last = None
    for a in range(RETRIES + 1):
        try:
            r = session.get(WD_API, params=params, timeout=TIMEOUT)
            data = _json_or_none(r)
            if not data:
                last = f"status={r.status_code}, ctype={r.headers.get('content-type')}"
                # backoff on 429/5xx
                if r.status_code in (429, 502, 503, 504) and a < RETRIES:
                    time.sleep(BACKOFF * (2**a))
                    continue
                return None
            hits = data.get("search", [])
            return hits[0]["id"] if hits else None
        except requests.RequestException as e:
            last = str(e)
            if a < RETRIES:
                time.sleep(BACKOFF * (2**a))
                continue
            return None

def wd_statements_as_text(qid: str, limit: int = 100, lang: str = "en") -> str:
    """SPARQL: outgoing WDT statements → 'Property: Object' lines."""
    sparql = f"""
    SELECT ?p ?pLabel ?o ?oLabel WHERE {{
      VALUES ?s {{ wd:{qid} }}
      ?s ?pdir ?o .
      FILTER(STRSTARTS(STR(?pdir), STR(wdt:)))
      BIND(STRAFTER(STR(?pdir), STR(wdt:)) AS ?pnum)
      BIND(IRI(CONCAT(STR(wikibase:), ?pnum)) AS ?p)
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{lang},en". }}
    }} LIMIT {limit}
    """
    for a in range(RETRIES + 1):
        try:
            r = session.get(WD_SPARQL, params={"query": sparql, "format": "json"},
                            timeout=TIMEOUT)
            data = _json_or_none(r)
            if not data:
                if r.status_code in (429, 502, 503, 504) and a < RETRIES:
                    time.sleep(BACKOFF * (2**a))
                    continue
                return ""
            lines = []
            for b in data["results"]["bindings"]:
                p = b.get("pLabel", {}).get("value") or b.get("p", {}).get("value", "")
                o = b.get("oLabel", {}).get("value") or b.get("o", {}).get("value", "")
                if p and o:
                    lines.append(f"{p}: {o}")
            return "\n".join(lines)
        except requests.RequestException:
            if a < RETRIES:
                time.sleep(BACKOFF * (2**a))
                continue
            return ""

def search_wikidata_dtfs(keywords: List[str], lang: str = "en") -> List[Document]:
    dtfs: List[Document] = []
    seen: set[str] = set()
    for kw in keywords:
        qid = wd_search_entity(kw, lang=lang)
        if not qid or qid in seen:
            continue
        seen.add(qid)
        text = wd_statements_as_text(qid, limit=120, lang=lang)
        if not text:
            continue
        dtfs.append(Document(
            doc_id=f"WD:{qid}",
            source="wikidata",
            url=f"https://www.wikidata.org/wiki/{qid}",
            title=kw,
            text=normalize(text),
            meta={"qid": qid}
        ))
    return dtfs


# wikipedia_from_qid.py
UA = "SMAR-NIE/0.1 (+https://example.org)"
S = requests.Session(); S.headers.update({"User-Agent": UA})
TIMEOUT, RETRIES, BACKOFF = 8, 2, 0.7

def wd_qid_to_enwiki_title(qid: str) -> Optional[str]:
    params = {"action":"wbgetentities","ids":qid,"format":"json","props":"sitelinks"}
    for a in range(RETRIES+1):
        try:
            r = S.get("https://www.wikidata.org/w/api.php", params=params, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            sl = data["entities"][qid]["sitelinks"]
            if "enwiki" in sl and "title" in sl["enwiki"]:
                return sl["enwiki"]["title"]
            return None
        except Exception:
            if a < RETRIES: time.sleep(BACKOFF*(2**a))
            else: return None

def fetch_wikipedia_plain(title: str) -> Optional[str]:
    # Plain text summary + lead sections; much cleaner than HTML
    # url = f"https://en.wikipedia.org/api/rest_v1/page/plain/{requests.utils.quote(title)}"
    url = f"https://en.wikipedia.org/wiki/{title}"

    for a in range(RETRIES+1):
        try:
            r = S.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, 'html.parser')
            heading = soup.find('h1').text if soup.find('h1') else "Heading not found"
            corpus = ''
            for p in soup.find_all('p'):
                corpus += p.text + '\n'

            corpus = heading + "\n\n" + corpus
            # Cleaning reference numbers
            for i in range(500):
                corpus = corpus.replace(f'[{i}]', '')
            corpus = corpus.strip()
            return corpus if len(corpus) > 200 else None
        except Exception:
            if a < RETRIES: time.sleep(BACKOFF*(2**a))
            else: return None

def wikidata_qids_to_wikipedia_dtfs(qids: List[str]) -> List[Document]:
    dtfs = []
    for qid in qids:
        title = wd_qid_to_enwiki_title(qid)
        if not title: continue
        text = fetch_wikipedia_plain(title)
        if not text: continue
        dtfs.append(Document(
            doc_id=f"WD:{qid}",
            source="wikipedia",
            url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            title=title,
            text=normalize(text, lowercase=False),  # keep case for biomedical tokens
            meta={"qid": qid, "site": "enwiki"}
        ))
    return dtfs
