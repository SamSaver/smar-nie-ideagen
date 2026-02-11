
# utils/pmc_fulltext.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import io
import re
import time
import html
import unicodedata
import requests
from typing import Optional, Iterable, List
from lxml import etree

EUTILS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# You may optionally set these env vars in your app and add them as params to be a good API citizen:
# NCBI_TOOL = os.getenv("NCBI_TOOL")           # e.g., "smar-nie-poc"
# NCBI_EMAIL = os.getenv("NCBI_EMAIL")         # e.g., "you@your.org"

_USER_AGENT = "Mozilla/5.0 (compatible; SMAR-NIE/0.1; +https://example.org)"
_REQ_TIMEOUT = 12  # seconds

# Tags we will DROP entirely (block removal: content and subtree)
_DROP_BLOCK_TAGS = {
    # display content that we don’t want
    "fig", "fig-group", "graphic", "media", "supplementary-material", "supplement",
    "table", "table-wrap", "table-wrap-foot", "floats-group",
    # back matter
    "back", "ref-list", "notes",
    # formulas (you may choose to keep alttext if desired; we drop)
    "disp-formula", "inline-formula", "tex-math", "mml:math", "math"
}

# Inline tags we DROP but keep their textual children (we unwrap)
_UNWRAP_INLINE_TAGS = {
    "bold", "italic", "underline", "sc", "strike",
    "sub", "sup", "monospace",
    "inline-graphic", "inline-media",
    "xref", "ext-link", "uri", "email",
    "fn", "fn-group",
    "citation", "named-content"
}

# Tags that start “sections” (we may print titles)
_SECTION_TAGS = {"sec", "abstract", "body"}

# Leaf-ish tags that contain readable text chunks
_TEXT_CONTAINER_TAGS = {"p", "title", "list-item", "caption"}


def _normalize_pmcid(pmcid: str | int) -> str:
    s = str(pmcid).strip()
    if s.lower().startswith("pmc"):
        s = s[3:]
    return f"PMC{re.sub(r'[^0-9]', '', s)}"


def _request_pmc_xml(pmcid: str, retries: int = 2, backoff: float = 0.75) -> Optional[bytes]:
    """
    Get PMC JATS XML via E-utilities efetch (db=pmc, retmode=xml).
    Retries transient errors with exponential backoff.
    """
    params = {
        "db": "pmc",
        "id": pmcid,
        "retmode": "xml",
        "rettype": "full"
        # "tool": NCBI_TOOL or None,
        # "email": NCBI_EMAIL or None,
    }
    headers = {"User-Agent": _USER_AGENT}
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(EUTILS_URL, params=params, headers=headers, timeout=_REQ_TIMEOUT)
            if r.status_code == 200 and r.content and b"<article" in r.content:
                return r.content
            # Sometimes PMC returns HTML error; treat as fail and retry
            last_err = RuntimeError(f"Bad response: {r.status_code}")
        except Exception as e:
            last_err = e
        if attempt < retries:
            time.sleep(backoff * (2 ** attempt))
    return None


def _strip_namespaces_inplace(root: etree._Element) -> None:
    """
    Convert tags to ns-free names in-place: '{ns}tag' -> 'tag'
    """
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]


def _drop_block_elements(root: etree._Element, tags: Iterable[str]) -> None:
    """
    Remove all elements whose tag is in `tags`.
    """
    tags_set = set(tags)
    to_remove = []
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag in tags_set:
            to_remove.append(el)
    for el in to_remove:
        parent = el.getparent()
        if parent is not None:
            parent.remove(el)


def _unwrap_inline_elements(root: etree._Element, tags: Iterable[str]) -> None:
    """
    Remove element tags but keep their textual children (i.e., flatten/unwrap).
    """
    tags_set = set(tags)
    to_unwrap = []
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag in tags_set:
            to_unwrap.append(el)
    for el in to_unwrap:
        parent = el.getparent()
        if parent is None:
            continue
        idx = parent.index(el)
        # move children into parent at current index
        for child in list(el):
            parent.insert(idx, child)
            idx += 1
        # merge tail text
        if el.tail:
            # append tail to previous sibling or to parent.text
            if idx - 1 > 0:
                prev = parent[idx - 1]
                prev.tail = (prev.tail or "") + el.tail
            else:
                parent.text = (parent.text or "") + el.tail
        parent.remove(el)


def _iter_text_blocks(root: etree._Element) -> List[str]:
    """
    Linearize: ABSTRACT (if present) then BODY, respecting 'sec' hierarchy.
    - Prepend titles as headings
    - Collect paragraph text
    - Skip empty strings
    """
    blocks: List[str] = []

    def _clean(t: str) -> str:
        t = html.unescape(t or "")
        t = unicodedata.normalize("NFC", t)
        # collapse whitespace
        t = re.sub(r"\s+", " ", t).strip()
        return t

    def emit_title(el: etree._Element):
        title_el = el.find(".//title")
        if title_el is not None:
            title_txt = _clean(" ".join(title_el.itertext()))
            if title_txt:
                blocks.append(title_txt)

    def emit_paragraphs(el: etree._Element):
        for p in el.findall(".//p"):
            txt = _clean(" ".join(p.itertext()))
            if txt:
                blocks.append(txt)
        # list items (if not represented as <p>)
        for li in el.findall(".//list-item"):
            txt = _clean(" ".join(li.itertext()))
            if txt:
                blocks.append("• " + txt)

    # ABSTRACT
    for ab in root.findall(".//abstract"):
        emit_title(ab)
        emit_paragraphs(ab)

    # BODY (walk sections recursively to preserve high-level order)
    def walk_sec(el: etree._Element):
        # If current node is a sec, emit its title and paragraphs before children
        if el.tag == "sec":
            emit_title(el)
            emit_paragraphs(el)
            for child in el.findall("./sec"):
                walk_sec(child)
        else:
            # Non-sec containers (e.g., 'body')
            for child in el:
                if isinstance(child.tag, str):
                    if child.tag == "sec":
                        walk_sec(child)
                    elif child.tag in _TEXT_CONTAINER_TAGS:
                        txt = _clean(" ".join(child.itertext()))
                        if txt:
                            blocks.append(txt)
                    else:
                        # descend to find paragraphs
                        for p in child.findall(".//p"):
                            txt = _clean(" ".join(p.itertext()))
                            if txt:
                                blocks.append(txt)

    body = root.find(".//body")
    if body is not None:
        walk_sec(body)

    # Final de-dup of consecutive identical blocks
    deduped: List[str] = []
    for b in blocks:
        if not deduped or b != deduped[-1]:
            deduped.append(b)
    return deduped


def _post_clean(joined: str) -> str:
    """
    Final pass: normalize punctuation spacing and collapse excessive line breaks.
    """
    # normalize dashes/quotes lightly
    joined = joined.replace("‑", "-").replace("–", "-").replace("—", "-")
    joined = joined.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    # collapse excessive blank lines
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined


def _pmc_efetch_text(pmcid: str | int,
                     retries: int = 2,
                     backoff: float = 0.75,
                     keep_captions: bool = False) -> str:
    """
    Fetches Open Access full text from PMC via E-utilities (XML/JATS) and returns clean text.

    Args:
        pmcid: PMCID string or int (e.g., "PMC1234567")
        retries: transient error retries for efetch
        backoff: backoff base seconds
        keep_captions: if True, keep figure/table captions (still drops the figure/table content)

    Returns:
        Joined plain text (string). Returns "" if not available or on error.
    """
    pmcid_norm = _normalize_pmcid(pmcid)
    xml_bytes = _request_pmc_xml(pmcid_norm, retries=retries, backoff=backoff)
    if not xml_bytes:
        return ""

    try:
        root = etree.fromstring(xml_bytes)  # type: etree._Element
    except Exception:
        return ""

    # 1) Strip namespaces → easier tag logic
    _strip_namespaces_inplace(root)

    # 2) Drop blocks we don't want
    drop_tags = set(_DROP_BLOCK_TAGS)
    if keep_captions:
        # when keeping captions, do not drop <caption>; but drop tables/figs
        drop_tags = drop_tags - {"caption"}
    _drop_block_elements(root, drop_tags)

    # 3) Unwrap inline formatting and links/crossrefs
    _unwrap_inline_elements(root, _UNWRAP_INLINE_TAGS)

    # 4) Linearize into blocks (abstract + body)
    blocks = _iter_text_blocks(root)
    if not blocks:
        return ""

    # 5) Join with blank lines between paragraphs/sections
    text = "\n\n".join(blocks)
    text = _post_clean(text)
    return text
