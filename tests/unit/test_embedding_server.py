"""The embeddings container's server, loaded with stub models.

Unbounded parallel inference got the container OOM-killed 174 times in a
month; these pin the bounds. torch, fastapi and sentence_transformers live
only in the image.
"""

import importlib.util
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

SERVER = Path(__file__).parents[2] / "src/collivind/docker/templates/embedding_server.py"
WAIT = 10  # upper bound for anything that should happen; only a broken server waits it out


class HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(detail)
        self.status_code = status_code


class FastAPI:
    def __init__(self, **kwargs):
        pass

    def get(self, path):
        return lambda fn: fn

    post = get


class Model:
    """Encoder and cross-encoder in one: records call sizes, runs `hook` inside each call."""

    def __init__(self):
        self.calls, self.active, self.peak, self.hook = [], 0, 0, lambda items: None

    def _run(self, items):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            self.calls.append(items)
            self.hook(items)
        finally:
            self.active -= 1

    def encode(self, data):
        self._run(data)
        return np.array([float(len(data))] if isinstance(data, str) else [[float(len(t))] for t in data])

    def predict(self, pairs, **kwargs):
        self._run(pairs)
        return np.array([float(len(t)) for _, t in pairs])


@pytest.fixture
def served(monkeypatch):
    model = Model()
    stubs = {
        "torch": {"nn": types.SimpleNamespace(Identity=object)},
        "fastapi": {"FastAPI": FastAPI, "HTTPException": HTTPException},
        "sentence_transformers": {"SentenceTransformer": lambda *a: model, "CrossEncoder": lambda *a, **k: model},
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("embedding_server_under_test", SERVER)
    server = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, server)
    spec.loader.exec_module(server)
    return server, model


def embed(server, text):
    return server.embed(server.EmbedRequest(text=text))


def embed_batch(server, texts):
    return server.embed_batch(server.EmbedBatchRequest(texts=texts))


def rerank(server, texts):
    return server.rerank(server.RerankRequest(query="q", texts=texts))


def background(fn, *args):
    thread = threading.Thread(target=fn, args=args, daemon=True)
    thread.start()
    return thread


def queued(server, count):
    """Block until `count` requests hold or wait for a turn."""
    deadline = time.monotonic() + WAIT
    while len(server._queue) < count:
        assert time.monotonic() < deadline
        time.sleep(0.005)


TEXTS = ["x" * n for n in range(1, 51)]


def test_chunked_results_keep_order_and_shape(served):
    server, model = served
    assert embed(server, "abc") == {"embedding": [3.0]}
    model.calls.clear()
    assert embed_batch(server, TEXTS) == {"embeddings": [[float(n)] for n in range(1, 51)]}
    assert [len(c) for c in model.calls] == [8] * 6 + [2]
    model.calls.clear()
    assert rerank(server, TEXTS) == {"scores": [float(n) for n in range(1, 51)]}
    assert [len(c) for c in model.calls] == [16, 16, 16, 2]


def test_empty_lists(served):
    server, _ = served
    assert embed_batch(server, []) == {"embeddings": []}
    assert rerank(server, []) == {"scores": []}


def test_rerank_is_refused_while_an_inference_runs(served):
    server, model = served
    running, finish = threading.Event(), threading.Event()
    model.hook = lambda items: (running.set(), finish.wait(WAIT))
    thread = background(embed, server, "a")
    assert running.wait(WAIT)
    with pytest.raises(HTTPException) as refused:
        rerank(server, ["b"])
    assert refused.value.status_code == 429
    assert not finish.is_set() and model.calls == ["a"]
    finish.set()
    thread.join(WAIT)
    assert rerank(server, ["b"]) == {"scores": [1.0]}


def test_waiting_embed_goes_before_the_rest_of_a_batch(served):
    server, model = served
    running, finish = threading.Event(), threading.Event()
    model.hook = lambda items: (running.set(), finish.wait(WAIT))
    batch = background(embed_batch, server, TEXTS)
    assert running.wait(WAIT)
    single = background(embed, server, "single")
    queued(server, 2)
    finish.set()
    batch.join(WAIT)
    single.join(WAIT)
    assert model.calls.index("single") == 1
    assert len(model.calls) == 8 and model.peak == 1


def test_rerank_stops_between_chunks_after_its_budget(served, monkeypatch):
    server, model = served
    clock = [100.0]
    monkeypatch.setattr(server, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    model.hook = lambda items: clock.__setitem__(0, clock[0] + 1.6)
    with pytest.raises(HTTPException) as stopped:
        rerank(server, TEXTS)
    assert stopped.value.status_code == 503
    assert len(model.calls) == 2  # 0 s, 1.6 s; 3.2 s is over
    model.hook = lambda items: None
    assert len(rerank(server, TEXTS)["scores"]) == 50


def test_no_reranker_answers_503(served):
    server, _ = served
    server.reranker = None
    with pytest.raises(HTTPException) as missing:
        rerank(server, ["a"])
    assert missing.value.status_code == 503


@pytest.mark.parametrize("call, arg", [(embed, "a"), (embed_batch, TEXTS), (rerank, TEXTS)])
def test_a_failed_inference_frees_the_turn(served, call, arg):
    server, model = served

    def boom(items):
        raise RuntimeError("boom")

    model.hook = boom
    with pytest.raises(RuntimeError):
        call(server, arg)
    model.hook = lambda items: None
    assert rerank(server, ["a"]) == {"scores": [1.0]}  # 429 if the turn were still held
