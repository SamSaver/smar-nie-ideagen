# ie/triple_extractor_rule.py
import spacy, re
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass
from smar_nie.utils.text_utils import Triple, Chunk

STOP_SUBJECTS: Set[str] = {
    "we","which","this","study","paper","trial","analysis","method","approach","here","our"
}
STOP_VERBS: Set[str] = {
    "be","have","do","show","include","represent","provide","undergo","become","consist","base"
}

# MIN_OVERALL_SIM = 0.28  # stronger gate (paper ranks top chunks first)  
MIN_OVERALL_SIM = 0.22

NUMERICY = re.compile(r"^[\d\W_]+$")               # all digits/punct
BAD_TOKS = {"[","]","(",")","{}",":",";","-", "i.", "e.", "i. e .", "i. e .,"}
MIN_ALPHA = re.compile(r"[A-Za-z]")

def _is_semantic_np(s: str) -> bool:
    s0 = s.strip().strip(",.;:()[]{}").lower()
    if not s0: return False
    if s0 in {"i", "e", "i.", "e.", "i. e ."}: return False
    if NUMERICY.match(s0): return False               # numbers/percentages only
    if not MIN_ALPHA.search(s0): return False         # needs letters
    if len(s0) <= 1: return False
    return True

class RuleTripleExtractor:
    def __init__(self, spacy_model="en_core_web_sm"):
        self.nlp = spacy.load(spacy_model, disable=["ner"])

    def _good_subject(self, span_text: str) -> bool:
        s = span_text.lower().strip()
        if not s or s in STOP_SUBJECTS: return False
        if s in {"we","which","that","this","they","it"}: return False
        return True

    def _good_object(self, span_text: str) -> bool:
        s = span_text.lower().strip()
        if not s or s in {"this","that","it","which"}: return False
        return True

    @staticmethod
    def _span_text(token) -> str:
        return " ".join(w.text for w in token.subtree).strip()

    @staticmethod
    def _conjuncts(token):
        yield token
        for c in token.conjuncts:
            yield c

    def extract(self, chunks: List[Chunk], kw_set: set, Gp_node_strings = None) -> List[Triple]:
        triples: List[Triple] = []
        gate_terms = set(t.lower() for t in (Gp_node_strings or set())) | set(kw_set)

        for ch in chunks:
            if ch.overall_sim < MIN_OVERALL_SIM:
                continue
            for sent in ch.sentences:
                s_l = sent.lower().strip()
                if s_l.startswith(("we ","in this","this study","here we","our ","which ","that ")):
                    continue

                doc = self.nlp(sent)
                root = [t for t in doc if t.dep_ == "ROOT"]
                root = root[0] if root else None

                for tok in doc:
                    if tok.pos_ != "VERB": 
                        continue
                    r = tok.lemma_.strip()
                    if not r or r in STOP_VERBS:
                        continue

                    # Collect subjects (nsubj/nsubjpass) in same clause
                    subj_tokens = [w for w in tok.lefts if w.dep_ in ("nsubj","nsubjpass")]
                    # Objects: dobj/attr/pobj; also xcomp patterns: VERB -> xcomp -> pobj
                    obj_tokens = [w for w in tok.rights if w.dep_ in ("dobj","attr","pobj")]
                    # Prepositional objects under the verb (prep -> pobj)
                    for prep in [w for w in tok.rights if w.dep_ == "prep"]:
                        obj_tokens.extend([x for x in prep.rights if x.dep_ == "pobj"])
                    # xcomp → pobj (e.g., "is used to treat disease")
                    for xc in [w for w in tok.rights if w.dep_ == "xcomp"]:
                        for prep in [w for w in xc.rights if w.dep_ == "prep"]:
                            obj_tokens.extend([x for x in prep.rights if x.dep_ == "pobj"])

                    if not subj_tokens or not obj_tokens:
                        continue

                    for s_tok in subj_tokens:
                        if not self._good_subject(s_tok.text): 
                            continue
                        for o_tok in obj_tokens:
                            if not self._good_object(o_tok.text):
                                continue

                            # prefer predicate between subject and object; if not, accept nearest-to-object
                            between = (min(s_tok.i, o_tok.i) <= tok.i <= max(s_tok.i, o_tok.i))

                            # Expand coordinations
                            for s_c in self._conjuncts(s_tok):
                                h = self._span_text(s_c)
                                if len(h.split()) > 6: 
                                    continue
                                for o_c in self._conjuncts(o_tok):
                                    t = self._span_text(o_c)
                                    if len(t.split()) > 6: 
                                        continue

                                    h = self._span_text(s_c)
                                    
                                    if not (_is_semantic_np(h) and _is_semantic_np(t)):
                                        continue

                                    ht_low = (h + " " + t).lower()
                                    if gate_terms and not any(gt in ht_low for gt in gate_terms):
                                        continue

                                    # distance heuristic (tie-breaker)
                                    dist = abs(o_c.i - tok.i)
                                    conf = 0.62 + 0.28*min(1.0, ch.overall_sim) + (0.05 if between else 0.0) - min(0.07, 0.01*dist)
                                    conf = float(max(0.5, min(conf, 0.95)))

                                    triples.append(Triple(
                                        head=h, rel=r, tail=t,
                                        attrs={"source": ch.source, "doc_id": ch.doc_id, "chunk_id": ch.chunk_id,
                                               "confidence": conf}
                                    ))
        return triples
