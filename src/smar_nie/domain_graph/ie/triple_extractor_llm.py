
# ie/triple_extractor_llm.py
import json, time
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

from smar_nie.utils.text_utils import Triple, Chunk


TRIPLE_EXTRACT_SYSTEM = """
You are a precision information-extraction agent.

GOAL
- Extract factual triples strictly supported by the provided CHUNK (not from prior knowledge).
- Each triple is (h, r, t) where r is a verb/verb-phrase in lemma/base form.

STRICT RULES
- Grounding: Use ONLY facts present in CHUNK. If uncertain, skip.
- Relevance: Prefer action/causal/functional relations (e.g., treats, targets, inhibits, causes, improves, associates_with, participates_in, used_for, part_of). Ontology meta-relations (instance of, subclass of) only if they clarify meaning.
- Span quality: Keep h and t as concise surface spans (≤ 6 tokens, no quotes).
- Normalization: r should be lemma (e.g., "treat", "inhibit", "associate_with").
- No hallucination. No paraphrase beyond the text. No aggregation across sentences unless explicitly stated.
- Deduplicate semantically identical triples.
- Aim to extract atleast 5 high-quality triples if present; fewer is OK.

OUTPUT FORMAT (JSON Lines)
- Return ONLY lines of JSON objects: {{ "h": "...", "r": "...", "t": "...", "confidence": 0.0 }}
- confidence ∈ [0,1]; use 0.9 if explicit, 0.6-0.8 if implied, 0.0-0.5 if weak (then omit such triples).

If no valid triple: output nothing.
"""


TRIPLE_EXTRACT_USER = """
PROMPT (context for relevance; do NOT extract from it):
{prompt}

CHUNK (extract ONLY from this):
{chunk}

TASK
1) Identify minimal subject (h) and object (t) spans present verbatim in CHUNK (≤ 6 tokens).
2) Choose a predicate (r) present in CHUNK; use lemma/base form.
3) Emit one JSON per line: {{ "h": "...", "r": "...", "t": "...", "confidence": float }}

CONSTRAINTS
- Do NOT include code fences or explanations.
- Do NOT output keys other than "h","r","t","confidence".
- Skip triples if they are not clearly supported by the CHUNK.
"""


FEWSHOT_USER = """
CHUNK:
"Interferon beta-1b reduces relapse rate in relapsing-remitting multiple sclerosis patients."

"""
FEWSHOT_ASSISTANT = """
{"h":"interferon beta-1b","r":"reduce","t":"relapse rate","confidence":0.9}
{"h":"interferon beta-1b","r":"treat","t":"relapsing-remitting multiple sclerosis","confidence":0.8}
""".strip()

def extract_triples_llm(azure_client, prompt_text: str, top_chunks: List[Chunk],
                        model_deployment: str, temperature=0.0,
                        max_workers=15) -> List[Triple]:
    """
    Parallel single-chunk extraction:
    - Preserves original extraction quality
    - Executes ~40 LLM calls concurrently
    - Typical speed: 7-12 seconds total
    """
    triples = []

    def process_chunk(ch: Chunk):
        messages = [
            {"role": "system", "content": TRIPLE_EXTRACT_SYSTEM},
            {"role": "user", "content": FEWSHOT_USER},
            {"role": "assistant", "content": FEWSHOT_ASSISTANT},
            {"role": "user", "content": TRIPLE_EXTRACT_USER.format(
                prompt=prompt_text.strip(),
                chunk=ch.text.strip()
            )}
        ]
        try:
            resp = azure_client.chat.completions.create(
                model=model_deployment,
                messages=messages,
                temperature=temperature
            )
            content = resp.choices[0].message.content

            local_triples = []
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    h, r, t = obj["h"].strip(), obj["r"].strip(), obj["t"].strip()
                    conf = float(obj.get("confidence", 0.7))
                    local_triples.append(Triple(
                        head=h,
                        rel=r,
                        tail=t,
                        attrs={
                            "source": "llm",
                            "doc_id": ch.doc_id,
                            "chunk_id": ch.chunk_id,
                            "confidence": conf,
                            "rag_ctx": ch.text[:4000]
                        }
                    ))
                except Exception:
                    continue
            return local_triples

        except Exception:
            return []

    # Parallel execution
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(process_chunk, ch) for ch in top_chunks]

        for fut in as_completed(futures):
            result = fut.result()
            if result:
                triples.extend(result)

    return triples