from __future__ import annotations
import json
import os
import time

SYSTEM_PROMPT = """You are a precise information extraction agent that maps a user prompt P into a prompt subgraph Gp(V,E) as defined below. Follow the rules exactly and only return JSON that matches the schema.

Definitions (faithful to the paper):
- We must build t^{tk} = {φ, α, ω} from P where:
  φ = subjects (actor-like terms), α = predicates (verbs), ω = objects
  Each term must include: {text, lemma, sentence_id, token_start, token_end}. We filter non-essential tokens.
- Triples construction (subject-conditioned nearest predicate with px subscript):
  For EACH subject s_x in φ, define its predicate candidate set P_x (predicates in the SAME sentence and within a small window around s_x).
  For EACH object o in ω in the SAME sentence as s_x, choose p* ∈ P_x that MINIMIZES |loc(o) - loc(p)| (using token indices).
  Create the triple (u, τ, v) = (s_x, p*, o). Keep at most 1 predicate per (s_x, o) pair (the nearest).
- Constraints and quality:
  * Keep role plausibility: subjects are actor-like nouns/NPs; objects are patient/theme-like nouns/NPs; predicates are verbs.
  * Prefer predicates located between the subject and the object when such exist; otherwise nearest by absolute token distance to the object.
  * Limit pairing to within the same clause (split by commas/CC if necessary) to avoid cross-clause leakage.
  * The final graph Gp must be a DAG. If you detect a cycle risk, drop the least plausible edge.
- Return both the term sets and the final triples.

Important:
- Only return JSON that matches the provided schema. No prose.
- Do not invent tokens or spans that don't exist in P.
"""

JSON_SCHEMA = {
    "name": "gp_extraction",
    "schema": {
        "type": "object",
        "properties": {
            "terms": {
                "type": "object",
                "properties": {
                    "subjects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "lemma": {"type": "string"},
                                "sentence_id": {"type": "integer"},
                                "token_start": {"type": "integer"},
                                "token_end": {"type": "integer"}
                            },
                            "required": ["text", "lemma", "sentence_id", "token_start", "token_end"],
                            "additionalProperties": False
                        }
                    },
                    "predicates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "lemma": {"type": "string"},
                                "sentence_id": {"type": "integer"},
                                "token_start": {"type": "integer"},
                                "token_end": {"type": "integer"}
                            },
                            "required": ["text", "lemma", "sentence_id", "token_start", "token_end"],
                            "additionalProperties": False
                        }
                    },
                    "objects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "lemma": {"type": "string"},
                                "sentence_id": {"type": "integer"},
                                "token_start": {"type": "integer"},
                                "token_end": {"type": "integer"}
                            },
                            "required": ["text", "lemma", "sentence_id", "token_start", "token_end"],
                            "additionalProperties": False
                        }
                    }
                },
                "required": ["subjects", "predicates", "objects"],
                "additionalProperties": False
            },
            "triples": {
                "type": "array",
                "description": "Final triples after subject-conditioned nearest-predicate selection and DAG enforcement.",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject_index": {"type": "integer"},
                        "predicate_index": {"type": "integer"},
                        "object_index": {"type": "integer"},
                        "sentence_id": {"type": "integer"}
                    },
                    "required": ["subject_index", "predicate_index", "object_index", "sentence_id"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["terms", "triples"],
        "additionalProperties": False
    },
    "strict": True
}

USER_PROMPT_TEMPLATE = """P:
{prompt}

Instructions:
1) Tokenize P into sentences and tokens with indices.
2) Build terms.subjects (φ), terms.predicates (α), terms.objects (ω) with the required fields.
3) For EACH subject s_x, define P_x as predicates in the SAME sentence and within ±5 tokens around s_x (if none, then all predicates in the same sentence).
4) For EACH object o in the SAME sentence and clause as s_x, choose p* ∈ P_x minimizing |o.start - p.start|; if multiple ties, prefer predicates located between s_x and o. Create (s_x, p*, o).
5) Drop any edge that would introduce a cycle in Gp (rare); if you must drop, choose the least plausible (largest distance).
6) Return only valid JSON per schema.
"""

def call_model(client, prompt_text: str, temperature: float = 0.2, max_retries: int = 2) -> Dict[str, Any]:
    """
    Calls GPT-4o via Azure with structured json_schema; returns parsed JSON.
    """
    deployment = os.getenv("AZURE_OPENAI_LLM_DEP_NAME", "gpt-4o")
    if not deployment:
        raise RuntimeError("Set AZURE_OPENAI_LLM_DEP_NAME to your Azure OpenAI deployment (e.g., 'gpt-4o').")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(prompt=prompt_text)}
    ]

    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=deployment,
                temperature=temperature,
                response_format={"type": "json_schema", "json_schema": JSON_SCHEMA},
                messages=messages,
            )
            content = resp.choices[0].message.content
            return json.loads(content)
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(0.75 * (attempt + 1))
                messages[0]["content"] = SYSTEM_PROMPT + "\n\nReturn strictly valid JSON matching the schema. Do not add comments or prose."
                continue
            raise RuntimeError(f"LLM call failed after retries: {last_err}") from last_err
        