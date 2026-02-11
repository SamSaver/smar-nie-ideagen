from dataclasses import dataclass
from typing import Dict, List

@dataclass
class Document:
    doc_id: str
    source: str   # "pubmed"|"arxiv"|"wikidata"|"url"
    url: str
    title: str
    text: str
    meta: Dict

@dataclass
class Triple:
    head: str
    rel: str
    tail: str
    attrs: Dict

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    sentences: List[str]
    sim_scores: List[float]
    weight: float
    overall_sim: float