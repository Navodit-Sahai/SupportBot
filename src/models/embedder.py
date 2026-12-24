"""Jina Embeddings API backend (with local SentenceTransformer fallback)."""
from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import List

import httpx
import numpy as np
from dotenv import load_dotenv

from config import MODEL
from src.models.device import resolve_device
from src.utils.logger import log_event

load_dotenv()

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
DEFAULT_JINA_EMBED_MODEL = "jina-embeddings-v3"


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    device = resolve_device()
    t0 = time.perf_counter()
    model = SentenceTransformer(
        MODEL.embedding_model,
        revision=MODEL.embedding_revision,
        device=device,
    )
    log_event(
        "embedder",
        "loaded",
        model=MODEL.embedding_model,
        device=device,
        load_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
    return model


def embed(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    api_key = os.getenv("JINA_API_KEY", "").strip()
    if api_key:
        model_name = (
            os.getenv("JINA_EMBED_MODEL", DEFAULT_JINA_EMBED_MODEL).strip()
            or DEFAULT_JINA_EMBED_MODEL
        )
        t0 = time.perf_counter()
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                JINA_EMBED_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": model_name, "input": texts, "normalized": True},
            )
            resp.raise_for_status()
            data = resp.json()["data"]

        vecs = np.asarray(
            [item["embedding"] for item in sorted(data, key=lambda d: d["index"])],
            dtype=np.float32,
        )
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = vecs / norms
        log_event(
            "embedder",
            "jina_embedded",
            model=model_name,
            count=len(texts),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        return vecs

    model = get_embedder()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
