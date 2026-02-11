from __future__ import annotations

from typing import List, Tuple, Dict, Any, Optional
import json
import os
import time

Triple = Tuple[str, str, str]

PLAUSIBILITY_SYSTEM_PROMPT = """
You are a precise plausibility evaluator for knowledge-graph triples.

## Task
Judge whether a triple (head, relation, tail) expresses a plausible real-world or domain-specific relationship.
Return ONLY valid JSON matching the schema. Do not write prose outside JSON.

## INTERPRETATION RULES (READ CAREFULLY — CRITICAL FOR ACCURACY)

1. RELATION SEMANTICS
   - A relation r (e.g., "treat", "cause", "serve") expresses a directional link:
         head  --r-->  tail
   - Evaluate plausibility in that direction only.

2. WEAK / GENERIC VERBS
   - Be lenient even if relations are vague (e.g., "have", "show", "provide", "receive").
   - If head and tail are conceptually related in a reasonable context, these may still be “plausible”.
   - Do NOT reject solely because the verb is rough.

3. PLAUSIBILITY DECISIONS
   - "plausible": The triple could reasonably hold given general knowledge or the provided context.
   - "implausible": The triple strongly contradicts common knowledge or is directionally wrong.
   - "unsure": Evidence is insufficient or ambiguous; prefer "unsure" over "implausible" when uncertain.

4. RATIONALE
   - Provide a short (< 25 tokens), factual explanation supporting your decision.

5. JSON ONLY.
   - Strictly obey the schema. No comments or explanations outside JSON.
"""

# --------------------------
# 2) Strict JSON schema
# --------------------------
PLAUSIBILITY_JSON_SCHEMA = {
    "name": "triple_plausibility",
    "schema": {
        "type": "object",
        "properties": {
            "evaluations": {
                "type": "array",
                "description": "List aligned with the provided triples; one item per triple.",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer", "minimum": 0},
                        "triple": {
                            "type": "object",
                            "properties": {
                                "head": {"type": "string"},
                                "relation": {"type": "string"},
                                "tail": {"type": "string"}
                            },
                            "required": ["head", "relation", "tail"],
                            "additionalProperties": False
                        },
                        "plausible": {"type": "boolean"},
                        "confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0
                        },
                        "rationale": {
                            "type": "string",
                            "description": "≤ 25 tokens.",
                            "maxLength": 300
                        }
                    },
                    "required": ["index", "triple", "plausible", "confidence", "rationale"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["evaluations"],
        "additionalProperties": False
    },
    "strict": True
}

# --------------------------
# 3) Batch caller specialized for plausibility
# --------------------------
def _call_llm_plausibility(
    client,
    triples: List[Triple],
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_retries: int = 2,
) -> List[Dict[str, Any]]:
    """
    Calls Azure OpenAI chat.completions with JSON schema for a batch of triples.
    Returns the list of evaluation dicts (index, triple, plausible, confidence, rationale).
    """
    dep = os.getenv("AZURE_OPENAI_LLM_DEP_NAME")
    if not dep:
        raise RuntimeError("Set AZURE_OPENAI_LLM_DEP_NAME to your Azure OpenAI deployment (e.g., 'gpt-4o').")

    # Prepare a compact user message with enumerated triples
    lines = []
    lines.append("\nTriples to evaluate (index, head, relation, tail):\n")
    for i, (h, r, t) in enumerate(triples):
        # Keep it short and neutral; no extra hints to avoid bias
        lines.append(f"{i}\t{h}\t{r}\t{t}")
    user_msg = "\n".join(lines)

    messages = [
        {"role": "system", "content": PLAUSIBILITY_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=dep,
                temperature=temperature,
                top_p=top_p,
                response_format={"type": "json_schema", "json_schema": PLAUSIBILITY_JSON_SCHEMA},
                messages=messages,
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            evaluations = data.get("evaluations", [])
            # Light validation: ensure indices line up
            # (If LLM dropped some, we’ll recover gracefully in the caller.)
            return evaluations
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(0.75 * (attempt + 1))
                # Nudge the model to stricter JSON if it failed
                messages[0]["content"] = PLAUSIBILITY_SYSTEM_PROMPT + \
                    "\n\nReturn strictly valid JSON matching the schema. No extra keys. No prose."
                continue
            raise RuntimeError(f"LLM plausibility call failed after retries: {last_err}") from last_err