import logging
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Deque, Iterator, List

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer

app = FastAPI(title="Collivind Embedding Service")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# The search reranker. A failed load leaves embeddings up; /rerank then
# answers 503 and collivind keeps its first-stage ranking. Identity activation:
# collivind reads raw logits (bge/mxbai/gte would otherwise get a Sigmoid).
RERANK_MODEL = os.environ.get("COLLIVIND_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-12-v2")
try:
    reranker = CrossEncoder(RERANK_MODEL, max_length=256, activation_fn=torch.nn.Identity()) if RERANK_MODEL else None
except Exception as e:  # noqa: BLE001
    logging.getLogger(__name__).warning("reranker %s failed to load: %s", RERANK_MODEL, e)
    reranker = None

# Each parallel inference costs hundreds of MB, and the container has a hard
# memory limit: one runs at a time, on a small chunk.
EMBED_CHUNK = 8
RERANK_CHUNK = 16
RERANK_BUDGET = 3.0  # seconds; collivind stops waiting for a rerank after this

# First come, first served; the head of the queue is running. A plain Lock is
# not fair: a batch releasing it between chunks would win it straight back.
_turn = threading.Condition()
_queue: Deque[object] = deque()


@contextmanager
def inference(wait: bool = True) -> Iterator[None]:
    """Hold the only inference turn; with wait=False answer 429 if it is taken."""
    ticket = object()
    with _turn:
        if _queue and not wait:
            raise HTTPException(status_code=429, detail="busy")
        _queue.append(ticket)
        _turn.wait_for(lambda: _queue[0] is ticket)
    try:
        yield
    finally:
        with _turn:
            _queue.popleft()
            _turn.notify_all()


class EmbedRequest(BaseModel):
    text: str


class EmbedBatchRequest(BaseModel):
    texts: List[str]


@app.get("/health")
def health_check():
    return {"status": "ok", "dimension": model.get_sentence_embedding_dimension()}


@app.post("/embed")
def embed(request: EmbedRequest):
    with inference():
        embedding = model.encode(request.text).tolist()
    return {"embedding": embedding}


@app.post("/embed_batch")
def embed_batch(request: EmbedBatchRequest):
    embeddings: List[List[float]] = []
    for i in range(0, len(request.texts), EMBED_CHUNK):
        with inference():  # a turn per chunk, so a waiting /embed gets in between
            embeddings += model.encode(request.texts[i : i + EMBED_CHUNK]).tolist()
    return {"embeddings": embeddings}


class RerankRequest(BaseModel):
    query: str
    texts: List[str]


@app.post("/rerank")
def rerank(request: RerankRequest):
    if reranker is None:
        raise HTTPException(status_code=503, detail="no reranker loaded")
    deadline = time.monotonic() + RERANK_BUDGET
    pairs = [(request.query, t) for t in request.texts]
    scores: List[float] = []
    with inference(wait=False):
        for i in range(0, len(pairs), RERANK_CHUNK):
            if time.monotonic() >= deadline:
                raise HTTPException(status_code=503, detail="rerank took too long")
            scores += [float(x) for x in reranker.predict(pairs[i : i + RERANK_CHUNK], batch_size=RERANK_CHUNK)]
    return {"scores": scores}
