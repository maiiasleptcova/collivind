"""How long the HTTP embeddings client waits out an outage.

A save must survive a container restart (~30 s); a prompt must not wait for one.
"""

from types import SimpleNamespace

import httpx
import pytest

from collivind.config import EmbeddingsConfig
from collivind.exceptions import CollivindError
from collivind.storage import embedding_service
from collivind.storage.embedding_service import HttpEmbeddingProvider

FOREVER = 10**9
SAVES = [lambda p: p.embed("a"), lambda p: p.embed_batch(["a", "b"])]


class Service:
    """Fails for `outage` fake seconds, each failed call costing `cost` of them."""

    def __init__(self, monkeypatch, outage, failure, cost=0.0):
        self.now, self.outage, self.failure, self.cost = 0.0, outage, failure, cost
        self.starts, self.bodies = [], []
        clock = SimpleNamespace(monotonic=lambda: self.now, sleep=self._advance)
        monkeypatch.setattr(embedding_service, "time", clock)
        self.provider = HttpEmbeddingProvider(EmbeddingsConfig(query_prefix="Q: "))
        self.provider.client = httpx.Client(base_url="http://x", transport=httpx.MockTransport(self._handle))

    def _advance(self, seconds):
        self.now += seconds

    def _handle(self, request):
        self.starts.append(self.now)
        self.bodies.append(request.content.decode())
        if self.now < self.outage:
            self._advance(self.cost)
            if isinstance(self.failure, int):
                return httpx.Response(self.failure)
            raise self.failure("down", request=request)
        return httpx.Response(200, json={"embedding": [1.0], "embeddings": [[1.0], [2.0]]})


@pytest.mark.parametrize("save", SAVES)
@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout, 500, 503])
def test_save_survives_a_container_restart(monkeypatch, save, failure):
    service = Service(monkeypatch, 30, failure)
    assert save(service.provider)
    assert 30 <= service.now < 40


@pytest.mark.parametrize("save", SAVES)
@pytest.mark.parametrize("cost", [0.0, 30.0])  # refused at once, or each attempt runs into the client timeout
def test_save_starts_no_attempt_after_a_minute(monkeypatch, save, cost):
    service = Service(monkeypatch, FOREVER, httpx.ReadTimeout, cost)
    with pytest.raises(CollivindError, match="after retries"):
        save(service.provider)
    assert 30 < service.starts[-1] <= 60
    gaps = [b - a for a, b in zip(service.starts, service.starts[1:])]
    assert gaps == sorted(gaps) and len(service.starts) < 20


@pytest.mark.parametrize("save", SAVES)
def test_save_does_not_repeat_a_rejected_request(monkeypatch, save):
    service = Service(monkeypatch, FOREVER, 422)
    with pytest.raises(CollivindError):
        save(service.provider)
    assert service.now <= 1.5


def test_query_keeps_its_prefix_and_short_retry(monkeypatch):
    service = Service(monkeypatch, 1, httpx.ConnectError)
    assert service.provider.embed_query("hello") == [1.0]
    assert "Q: hello" in service.bodies[-1]

    down = Service(monkeypatch, FOREVER, httpx.ConnectError)
    with pytest.raises(CollivindError):
        down.provider.embed_query("hello")
    assert down.starts == [0.0, 0.5, 1.5]
