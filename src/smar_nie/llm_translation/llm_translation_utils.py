from typing import List, Dict, Tuple, Any, Optional, Callable
import time
from openai import BadRequestError

def translate_with_azure_chat(
    client,                         # AzureOpenAI
    chat_deployment: str,           # MUST be a chat/completions deployment name (NOT embeddings)
    prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 900,
    timeout_s: float = 60.0,
    retries: int = 2
) -> str:
    """
    Robust wrapper w/ helpful error messages if the deployment is wrong.
    """
    # Quick sanity check: embeddings deployments often contain 'embed' in name.
    lowered = (chat_deployment or "").lower()
    if "embed" in lowered or "embedding" in lowered:
        raise RuntimeError(
            f"[Azure Chat] The deployment '{chat_deployment}' looks like an embeddings deployment. "
            "Use your CHAT deployment name (e.g., gpt-4o) for chat.completions."
        )

    last_err = None
    for attempt in range(retries+1):
        try:
            resp = client.chat.completions.create(
                model=chat_deployment,
                messages=[
                    {"role":"system","content":"You are an expert research assistant."},
                    {"role":"user","content":prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=0.9,
                timeout=timeout_s
            )
            return resp.choices[0].message.content
        except BadRequestError as e:
            # Azure returns "'input' is a required property" if deployment is embeddings
            msg = str(e)
            if "'input' is a required property" in msg or "input is a required property" in msg:
                raise RuntimeError(
                    "[Azure Chat] 400 BadRequest: It looks like you passed an embeddings deployment "
                    "to chat.completions. Please set AZURE_OPENAI_LLM_DEP_NAME to a CHAT deployment "
                    "(e.g., your gpt-4o deployment), not the embeddings deployment."
                ) from e
            last_err = e
        except Exception as e:
            last_err = e
        # simple backoff
        time.sleep(1.5 * (attempt+1))
    raise last_err or RuntimeError("Azure chat call failed without exception.")