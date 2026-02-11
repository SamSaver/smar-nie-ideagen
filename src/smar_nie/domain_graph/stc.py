# stc.py
import math, uuid, re  # <-- add re
import numpy as np
from typing import List, Dict, Optional  # <-- add Optional
from dataclasses import dataclass
from nltk.tokenize import sent_tokenize
from smar_nie.utils.text_utils import Chunk, Document
from smar_nie.utils.normalization import clean_sentence


class STC:
    def __init__(self, embed_func, block_size=5, sent_batch=128,
                 max_sents_per_doc: Optional[int] = 250,  # <-- NEW: cap sentences/doc
                 use_fast_split: bool = False):            # <-- NEW: faster splitter toggle
        """
        embed_func: Callable[[List[str], bool], np.ndarray], returns L2-normalized vectors.
        """
        self.embed = embed_func
        self.block_size = block_size
        self.sent_batch = sent_batch
        self.max_sents_per_doc = max_sents_per_doc
        self.use_fast_split = use_fast_split

    @staticmethod
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    @staticmethod
    def _fast_split(text: str) -> List[str]:
        # Light, fast splitter; keeps period/exclamation/question boundaries.
        # It’s not perfect, but ~5–10× faster than nltk in aggregate.
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    def rank_chunks(self, dtfs: List[Document], prompt_text: str, top_m=100) -> List[Chunk]:
        # import time
        # t0 = time.time()
        pvec = self.embed([prompt_text], normalize=True)[0]
        ranked: List[Chunk] = []

        for d in dtfs:
            if self.use_fast_split:
                sents = [clean_sentence(s) for s in self._fast_split(d.text) if s.strip()]
            else:
                sents = [clean_sentence(s) for s in sent_tokenize(d.text) if s.strip()]

            # --- NEW: cap sentences per doc (big STC win)
            if self.max_sents_per_doc is not None and len(sents) > self.max_sents_per_doc:
                sents = sents[: self.max_sents_per_doc]

            if not sents:
                continue

            S = self.embed(sents, normalize=True)  # shape: (num_sents, dim)

            for start in range(0, len(sents), self.block_size):
                w_sents = sents[start:start+self.block_size]
                if not w_sents:
                    continue

                w_vecs = S[start:start+len(w_sents), :]  # (w, d)
                sims = (w_vecs @ pvec)  # cosine because all normalized
                weight = float(np.sum(1.0 / (1.0 + np.exp(0.5 * sims))))  # Eq.(6)

                w_mean = np.mean(w_vecs, axis=0)
                w_norm = w_mean / (np.linalg.norm(w_mean) + 1e-12)
                overall = self._cos(pvec, w_norm)

                ranked.append(Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=d.doc_id,
                    source=d.source,
                    text=" ".join(w_sents),
                    sentences=w_sents,
                    sim_scores=list(map(float, sims)),
                    weight=weight,
                    overall_sim=float(overall)
                ))

        ranked.sort(key=lambda c: (c.overall_sim, c.weight), reverse=True)
        # print(f"[SUB-STEP] Chunk Ranking DONE in {time.time()-t0:.1f}s")
        return ranked[:top_m]