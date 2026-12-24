"""Jina Reranker API backend (with local CrossEncoder fallback)."""
from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import List, Tuple

import httpx
import numpy as np
from dotenv import load_dotenv

from config import MODEL
from src.models.device import resolve_device
from src.utils.logger import log_event

load_dotenv()

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
DEFAULT_JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    device = resolve_device()
    t0 = time.perf_counter()
    model = CrossEncoder(
        MODEL.reranker_model,
        revision=MODEL.reranker_revision,
        device=device,
    )
    log_event(
        "reranker",
        "loaded",
        model=MODEL.reranker_model,
        device=device,
        load_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
    return model


def rerank_scores(query: str, passages: List[str]) -> np.ndarray:
    """Return raw cross-encoder logits for each (query, passage) pair."""
    if not passages:
        return np.zeros(0, dtype=np.float32)

    api_key = os.getenv("JINA_API_KEY", "").strip()
    if api_key:
        model_name = (
            os.getenv("JINA_RERANK_MODEL", DEFAULT_JINA_RERANK_MODEL).strip()
            or DEFAULT_JINA_RERANK_MODEL
        )
        t0 = time.perf_counter()
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                JINA_RERANK_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "query": query,
                    "documents": passages,
                    "top_n": len(passages),
                },
            )
            resp.raise_for_status()
            results = resp.json()["results"]

        scores = np.zeros(len(passages), dtype=np.float32)
        for item in results:
            p = float(np.clip(item["relevance_score"], 1e-5, 1.0 - 1e-5))
            scores[item["index"]] = float(np.log(p / (1.0 - p)))
        log_event(
            "reranker",
            "jina_reranked",
            model=model_name,
            count=len(passages),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        return scores

    model = get_reranker()
    pairs: List[Tuple[str, str]] = [(query, p) for p in passages]
    return np.asarray(model.predict(pairs, show_progress_bar=False), dtype=np.float32)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-x)))
