
# -*- coding: utf-8 -*-
"""
Utility text normalization & cleaning helpers for SMAR+NIE G_d building.
Minimal deps; optional spaCy lemmatization if a model is available.
"""

import re
import html
import unicodedata
from typing import Optional

# Optional: try to import spaCy for lemmatization (kept off by default)
try:
    import spacy  # type: ignore
    _SPACY_AVAILABLE = True
except Exception:
    _SPACY_AVAILABLE = False

# --- Character classes ---
_EMOJI_RE = re.compile(
    "["                       # broad emoji blocks
    "\U0001F300-\U0001F6FF"   # symbols & pictographs
    "\U0001F700-\U0001F77F"   # alchemical symbols
    "\U0001F780-\U0001F7FF"   # geometric shapes ext
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]",
    flags=re.UNICODE,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_WS_RE = re.compile(r"\s+")
_PUNCT_SPACES_RE = re.compile(r"\s*([,.;:!?])\s*")

# CJK block to apply language-aware spacing heuristics if desired
_CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\u3400-\u4DBF\uAC00-\uD7AF]")

# ASCII quotes normalization
_QUOTES_REPLACEMENTS = {
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "—": "-", "–": "-", "‑": "-", "−": "-"
}


def _strip_html(s: str) -> str:
    # Unescape entities first, then drop tags
    s = html.unescape(s)
    s = _HTML_TAG_RE.sub(" ", s)
    return s


def _normalize_unicode(s: str, form: str = "NFC") -> str:
    return unicodedata.normalize(form, s)


def _normalize_quotes_and_dashes(s: str) -> str:
    for k, v in _QUOTES_REPLACEMENTS.items():
        s = s.replace(k, v)
    return s


def _drop_control_chars(s: str) -> str:
    # Remove all control chars except common whitespace
    return "".join(ch for ch in s if (ch.isprintable() or ch in ("\n", "\t", "\r", " ")))


def _strip_emoji(s: str) -> str:
    return _EMOJI_RE.sub("", s)


def _collapse_whitespace(s: str) -> str:
    return _MULTI_WS_RE.sub(" ", s).strip()


def _space_punct_english(s: str) -> str:
    # Ensure single space around English punctuation
    return _PUNCT_SPACES_RE.sub(lambda m: f"{m.group(1)} ", s).strip()


def _space_punct_cjk(s: str) -> str:
    # For CJK, avoid injecting extra spaces between CJK chars,
    # but keep a space after ASCII punctuation if followed by ASCII letters/digits.
    s = re.sub(r"\s*([,.;:!?])\s*", r"\1", s)
    s = re.sub(r"([,.;:!?])([A-Za-z0-9])", r"\1 \2", s)
    return s.strip()


def _lemmatize_if_enabled(s: str, spacy_model: Optional[str]) -> str:
    if not spacy_model or not _SPACY_AVAILABLE:
        return s
    try:
        nlp = spacy.load(spacy_model, disable=["ner", "parser", "textcat"])
        doc = nlp(s)
        return " ".join(t.lemma_ if t.lemma_ else t.text for t in doc)
    except Exception:
        # Fail safe: return original on any model/load error
        return s


def normalize(
    text: str,
    *,
    lowercase: bool = True,
    unicode_form: str = "NFC",
    strip_html: bool = True,
    strip_emoji: bool = True,
    collapse_ws: bool = True,
    space_punct: bool = True,
    language_aware_spacing: bool = True,
    lemmatize: bool = False,
    spacy_model: Optional[str] = None,
) -> str:
    """
    Document-level normalization for titles/abstracts/bodies before STC.
    Leaves content semantically intact while making it consistent.

    Args:
        lowercase: lowercases ASCII letters (safe for EN; disable for case-sensitive pipelines).
        unicode_form: 'NFC'|'NFKC' recommended.
        strip_html: remove tags/entities.
        strip_emoji: drop emoji/pictographs.
        collapse_ws: collapse multiple whitespace.
        space_punct: standardize punctuation spacing (english-like).
        language_aware_spacing: keep CJK compactness rules when detected.
        lemmatize: optional lemma pass (requires spaCy model).
        spacy_model: e.g., 'en_core_web_sm' or 'ja_core_news_sm' (if lemmatize=True).

    Returns:
        Cleaned text string.
    """
    if not text:
        return ""

    s = text

    if strip_html:
        s = _strip_html(s)

    s = _normalize_unicode(s, unicode_form)
    s = _normalize_quotes_and_dashes(s)
    s = _drop_control_chars(s)

    if strip_emoji:
        s = _strip_emoji(s)

    # Avoid lowercasing if you rely on case for NER; for STC it’s fine
    if lowercase:
        s = s.lower()

    # Punctuation spacing rules
    if space_punct:
        if language_aware_spacing and _CJK_RE.search(s):
            s = _space_punct_cjk(s)
        else:
            s = _space_punct_english(s)

    if collapse_ws:
        s = _collapse_whitespace(s)

    if lemmatize:
        s = _lemmatize_if_enabled(s, spacy_model)

    return s


def clean_sentence(
    sent: str,
    *,
    lowercase: bool = False,
    strip_emoji: bool = True,
    strip_html: bool = True,
    keep_terminal_period: bool = True,
) -> str:
    """
    Sentence-level cleaning used inside STC before embedding.
    Lighter than `normalize` to preserve grammar cues for spaCy SVO.

    Args:
        lowercase: False by default to keep signal for proper nouns.
        keep_terminal_period: if False, strips trailing punctuation.

    Returns:
        Cleaned sentence string.
    """
    if not sent:
        return ""

    s = sent
    if strip_html:
        s = _strip_html(s)

    s = _normalize_unicode(s, "NFC")
    s = _normalize_quotes_and_dashes(s)
    s = _drop_control_chars(s)

    if strip_emoji:
        s = _strip_emoji(s)

    # Do NOT space punctuation aggressively here; embeddings often benefit from original punctuation
    s = _MULTI_WS_RE.sub(" ", s).strip()

    if not keep_terminal_period:
        s = re.sub(r"[.?!…]+$", "", s).strip()

    if lowercase:
        s = s.lower()

    return s
