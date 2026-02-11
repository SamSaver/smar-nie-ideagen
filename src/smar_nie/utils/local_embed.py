# utils/local_embed.py
import numpy as np
from typing import List, Callable, Optional

def make_st_embed_func(
    model_name: str = "multi-qa-MiniLM-L6-cos-v1",  # fast, 384d
    batch_size: int = 256,
    device: Optional[str] = None,
    normalize_out: bool = True,
) -> Callable[[List[str], bool], np.ndarray]:
    """
    Returns a sentence-transformers embedding function with L2 normalization.
    Requires: pip install sentence-transformers torch
    """
    from sentence_transformers import SentenceTransformer
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(model_name, device=dev)

    def _embed(texts: List[str], normalize: bool = True) -> np.ndarray:
        if not texts:
            # Model dim is only known after a forward pass; return shape (0,0) and let caller handle it.
            return np.zeros((0, 0), dtype=np.float32)
        X = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=(normalize and normalize_out),
            show_progress_bar=False
        ).astype(np.float32)
        if normalize and not normalize_out:
            norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
            X = X / norms
        return X

    return _embed
