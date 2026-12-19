import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from collivind.config import EmbeddingsConfig
from collivind.exceptions import CollivindError
from collivind.storage.interfaces import EmbeddingProvider

logger = logging.getLogger(__name__)

# On the prompt path: one try, short, never the 30 s / 3-retry embed budget.
RERANK_TIMEOUT = 3.0
RERANK_BACKOFF = 60.0  # seconds without rerank after a failed call: a slow service must not tax every prompt
# Saves wait out a container restart; no new attempt starts later than this.
SAVE_RETRY_SECONDS = 60.0
MAX_RETRY_DELAY = 8.0


def _is_outage(e: Exception) -> bool:
    """The service is unreachable or broken, as opposed to rejecting this request."""
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code >= 500
    return isinstance(e, httpx.TransportError)


def _retry(fn, max_retries=3, base_delay=0.5, outage_budget=0.0):
    """Retry with exponential backoff: `max_retries` attempts, or during an
    outage for as long as the next one starts within `outage_budget` seconds.

    The budget is elapsed time, not attempts: each one can take the whole
    client timeout.
    """
    start = time.monotonic()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            attempt += 1
            delay = min(base_delay * 2 ** (attempt - 1), MAX_RETRY_DELAY)
            if outage_budget and _is_outage(e):
                give_up = time.monotonic() + delay - start > outage_budget
            else:
                give_up = attempt >= max_retries
            if give_up:
                raise
            logger.warning(f"Attempt {attempt} failed: {e}. Retrying in {delay}s...")
            time.sleep(delay)


class HttpEmbeddingProvider(EmbeddingProvider):
    def __init__(self, config: EmbeddingsConfig, rerank: bool = False):
        self.config = config
        self._dimension = config.dimension
        self.client = httpx.Client(base_url=config.service_url, timeout=30.0)
        self._rerank = rerank
        self._rerank_missing = False  # an embeddings image built before 0.19 has no /rerank
        self._rerank_off_until = 0.0  # monotonic

    @property
    def can_rerank(self) -> bool:
        return self._rerank and not self._rerank_missing and time.monotonic() >= self._rerank_off_until

    def rerank(self, query: str, texts: List[str]) -> Optional[List[float]]:
        """POST /rerank on the embeddings service; None on any problem (search keeps its ranking)."""
        if not self.can_rerank or not texts:
            return None
        try:
            resp = self.client.post("/rerank", json={"query": query, "texts": texts}, timeout=RERANK_TIMEOUT)
            if resp.status_code == 404:
                self._rerank_missing = True
                logger.warning("embeddings service has no /rerank; rebuild it with `collivind docker up`")
                return None
            if resp.status_code == 429:  # busy with another inference, not slow: ask again next time
                return None
            resp.raise_for_status()
            scores = resp.json()["scores"]
            if not isinstance(scores, list) or len(scores) != len(texts):
                return None
            return [float(x) for x in scores]
        except Exception as e:
            self._rerank_off_until = time.monotonic() + RERANK_BACKOFF
            logger.warning(f"reranker unavailable for {RERANK_BACKOFF:.0f}s, keeping first-stage ranking: {e}")
            return None

    def embed(self, text: str) -> List[float]:
        return self._embed(text, SAVE_RETRY_SECONDS)

    def embed_query(self, text: str) -> List[float]:
        """A prompt is waiting for this one: prefixed, and without the long outage budget."""
        return self._embed(self.config.query_prefix + text, 0.0)

    def _embed(self, text: str, outage_budget: float) -> List[float]:
        def _do_embed():
            resp = self.client.post("/embed", json={"text": text})
            resp.raise_for_status()
            return resp.json()["embedding"]

        try:
            return _retry(_do_embed, outage_budget=outage_budget)
        except Exception as e:
            raise CollivindError(f"Embedding failed after retries: {e}")

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        def _do_embed_batch():
            resp = self.client.post("/embed_batch", json={"texts": texts})
            resp.raise_for_status()
            return resp.json()["embeddings"]

        try:
            return _retry(_do_embed_batch, outage_budget=SAVE_RETRY_SECONDS)
        except Exception as e:
            raise CollivindError(f"Batch embedding failed after retries: {e}")

    def health_check(self) -> Dict[str, Any]:
        try:
            resp = self.client.get("/health", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                # Update dimension dynamically if service provides it
                if "dimension" in data:
                    self._dimension = data["dimension"]
                return {"status": "ok"}
            return {"status": "error", "message": f"Status {resp.status_code}"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    @property
    def dimension(self) -> int:
        return self._dimension
