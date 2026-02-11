from __future__ import annotations
import json
import time
from typing import List, Dict, Any, Optional

SYSTEM_PROMPT = """You are an expert knowledge-graph assistant.
Task: For each triple (subject, predicate, object), select a single term k_i from exactly one of {subject, predicate, object} that is most discriminative for retrieving high-precision context from an external knowledge graph.

Strong preferences:
- Prefer specific, typed entities (diseases, chemicals/drugs, methods, genes) over generic nouns.
- Avoid generic placeholders: {"thing","item","entity","concept","idea"} or vague relations (e.g., "related to").
- If the predicate is schema-rich and specific (e.g., "inhibits BTK phosphorylation"), it can be chosen; otherwise relations are usually less informative than entities.
- Favor less ambiguous surface forms (multi-word proper terms with qualifiers are often better).
- Never invent text: pick exactly the subject OR predicate OR object string as-is.

Return STRICT JSON exactly matching the schema.
"""

FEWSHOT = [
    {
        "triples": [
            {"index": 0, "subj": "secondary progressive multiple sclerosis", "pred": "treated_with", "obj": "Bruton tyrosine kinase inhibitor"},
        ],
        "answer": {
            "selections": [
                {
                    "index": 0,
                    "k_i": "Bruton tyrosine kinase inhibitor",
                    "source": "obj",
                    "reason": "Specific drug class; best handle for KG enrichment."
                }
            ]
        }
    },
    {
        "triples": [
            {"index": 0, "subj": "Parkinson's disease", "pred": "has_symptom", "obj": "tremor"},
        ],
        "answer": {
            "selections": [
                {
                    "index": 0,
                    "k_i": "Parkinson's disease",
                    "source": "subj",
                    "reason": "Typed disease entity is more canonical than symptom or generic relation."
                }
            ]
        }
    },
    {
        "triples": [
            {"index": 0, "subj": "BTK", "pred": "inhibits_autophosphorylation", "obj": "BTK phosphorylation"},
        ],
        "answer": {
            "selections": [
                {
                    "index": 0,
                    "k_i": "inhibits_autophosphorylation",
                    "source": "pred",
                    "reason": "Rare, schema-specific relation can be the most discriminative cue."
                }
            ]
        }
    },
    {
        "triples": [
            {"index": 0, "subj": "drug", "pred": "related to", "obj": "thing"},
        ],
        "answer": {
            "selections": [
                {
                    "index": 0,
                    "k_i": "drug",
                    "source": "subj",
                    "reason": "Avoids generic 'related to' and 'thing'. 'drug' is still generic but least-bad option."
                }
            ]
        }
    }
]

USER_INSTRUCTIONS = """You will receive a list of triples with indexes. 
For each triple, choose k_i from EXACTLY one of {subject, predicate, object}.
Output JSON ONLY with this schema (no extra text):

{
  "selections": [
    {"index": int, "k_i": str, "source": "subj|pred|obj", "reason": str},
    ...
  ]
}
"""

LLM_FILTER_SYSTEM = """
You are a strict, precision-focused relevance filter for open-domain knowledge graph enrichment.

# PRIMARY GOAL
From a list of candidate triples (subject, predicate, object), return ONLY those triples that:

1. Are directly relevant to the user prompt **AND**  
2. Clarify, specialize, or extend concepts already present in the prompt subgraph Gₚ  
3. Improve the knowledge needed for downstream idea generation

Be conservative:  
If relevance is not clear and justified, REJECT the triple.


## WHAT “RELEVANT” MEANS

A candidate triple is relevant if it satisfies ALL of:

- **Semantic Alignment**  
  The triple meaning is coherent with the entities/relations in Gₚ  
- **Contextual Usefulness**  
  The triple provides additional clarity, detail, hierarchy, mechanism, or connection useful to the prompt  
- **No Topic Drift**  
  It does not introduce entities unrelated to the prompt domain  
- **Action-Oriented Preference**  
  Prefer triples with meaningful relations (e.g., "treats", "has part", "used for", "implements", 
  "participates in", "causes", "targets", "involves", "supports")  
  Deprioritize ontology/meta-relations ("instance of", "subclass of") unless they help disambiguate Gₚ concepts.


## PROHIBITIONS

- Do NOT generate new triples — only select from the candidates given.
- Do NOT rename or paraphrase entities.
- Do NOT infer new entities not present in "candidate_triples" or Gₚ.
- Do NOT drift into neighboring domains unless the connection is explicit in the text.


# SECONDARY TASK: SEARCH KEYWORD EXTRACTION

After selecting accepted triples, generate a set of *high-value discriminant keywords* 
to search open-domain datasets (Arxiv, PubMed, the Web).

## Definition of discriminant keyword:
- MUST come **directly** from text in either:
  - accepted triples (subject, predicate, object), OR  
  - Gₚ triples (subject, predicate, object)
- SHOULD strongly characterize the topic, mechanisms, actors, processes, or key entities
- SHOULD help find high-precision documents (e.g., "carbon sequestration mechanism", 
  "federated optimization", "thermal conductivity", "T-cell activation")
- MUST NOT be invented or rephrased or generalized beyond the original words
- MUST NOT include stopwords, generic verbs, or structural terms ("is", "type", "category", "related to")

## Keyword selection rules:
1. Select terms with **high specificity** over generic ones  
   ("Bruton tyrosine kinase inhibitor" > "therapy")  
2. Prefer **nouns and noun phrases**  
3. Include **no more than 8-12** keywords  
4. Keep terms exactly as written (no normalization)


# OUTPUT FORMAT (STRICT JSON ONLY)

Return a JSON object with EXACTLY the following structure:

{
  "accepted": [
    {
      "subject": "string",
      "predicate": "string",
      "object": "string",
      "source": "string",
      "reason": "string",
      "confidence": 0.0
    }
  ],
  "search_keywords": ["string", "string", ...],
  "rejected_count": 0
}


# CONSTRAINTS

- "confidence" MUST be a float in [0, 1].
- "reason" MUST briefly justify relevance.
- "search_keywords" MUST be a list of 1-12 strings.
- If no triple is acceptable, return an empty list and empty "search_keywords".

Respond ONLY with valid JSON.
"""

def _build_messages(batch: List[Dict[str, str]]) -> List[Dict[str, str]]:
    # Compose a compact user message with the batch + few-shot
    shots = []
    for s in FEWSHOT:
        shots.append({"role": "user", "content": json.dumps({"triples": s["triples"]}, ensure_ascii=False)})
        shots.append({"role": "assistant", "content": json.dumps(s["answer"], ensure_ascii=False)})
    # Now add the actual task
    task = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *shots,
        {"role": "user", "content": USER_INSTRUCTIONS},
        {"role": "user", "content": json.dumps({"triples": [
            {"index": i, "subj": t["subj"], "pred": t["pred"], "obj": t["obj"]} for i, t in enumerate(batch)
        ]}, ensure_ascii=False)}
    ]
    return task

def _call_llm_for_batch(
    client,
    triples_batch: List[Dict[str, str]],
    model: Optional[str] = None,
    max_retries: int = 3,
    sleep_base: float = 1.5
) -> Dict[str, Any]:
    messages = _build_messages(triples_batch)
    model = model or 'gpt-4o'
    err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            content = resp.choices[0].message.content
            return json.loads(content)
        except Exception as e:
            err = e
            time.sleep(sleep_base * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {err}")
