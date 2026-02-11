
# utils/azure_embed.py
import os
import numpy as np
from typing import List, Callable
from openai import AzureOpenAI
from dotenv import load_dotenv
load_dotenv()

def _make_client(type="llm"):
    api_key = os.getenv("AZURE_OPENAI_API_KEY")

    if type == "llm":
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    elif type == "embedding":
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT_EMBEDDING")
        api_version = os.getenv("API_VERSION_EMBEDDING")
    else:
        raise RuntimeError(
            f"Wrong Client Type Provided: {type}. Should be among 'llm' or 'embedding'"
        )
    
    if not api_key or not endpoint:
        raise RuntimeError(
            "Missing Azure env. Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT (and optionally AZURE_OPENAI_API_VERSION)."
        )
    return AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)

def make_azure_embed_func(
    client: AzureOpenAI,
    deployment_env_var: str = "AZURE_OPENAI_EMBED_DEP_NAME",
    batch_size: int = 64
) -> Callable[[List[str], bool], np.ndarray]:
    """
    Returns a function that embeds a list of texts using Azure OpenAI embeddings.
    Output: np.ndarray of shape (n, d). L2-normalized if normalize=True.
    """
    dep = os.getenv(deployment_env_var)
    if not dep:
        raise RuntimeError(f"Missing env var {deployment_env_var} for embedding deployment name.")

    def _embed(texts: List[str], normalize: bool = True) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            resp = client.embeddings.create(model=dep, input=batch)
            vecs.extend([np.asarray(d.embedding, dtype=np.float32) for d in resp.data])

        X = np.vstack(vecs)
        if normalize:
            norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
            X = X / norms
        return X

    return _embed