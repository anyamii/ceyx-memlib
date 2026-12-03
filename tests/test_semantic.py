from contextlib import closing
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from ceyx.index import EnglishTokenizer, FakeEmbedder
from ceyx.pipeline import IndexedScenes, recall_scenes
from ceyx.semantic import LocalEmbedder, Semantic
from ceyx.store import Store
from examples.synthetic import NOW, OWNER, QUERY, main, seed
from integrations.relay import Relay


def test_default_demo_output(monkeypatch, capsys):
    monkeypatch.delenv("CEYX_EMBEDDER", raising=False)
    monkeypatch.delenv("CEYX_RERANKER", raising=False)
    monkeypatch.setattr(sys, "argv", ["ceyx-demo"])
    main()
    assert capsys.readouterr().out == (
        "[Ceyx Recall]\n- 2030-05-01 · Observatory telescope calibration\n[/Ceyx Recall]\n"
    )


def test_fake_vector_lane_and_persistent_cache(tmp_path, monkeypatch):
    scenes, expected = seed(tmp_path / "scenes.sqlite3")
    monkeypatch.setenv("CEYX_EMBEDDER", "fake")
    monkeypatch.setenv("CEYX_VECTOR_CACHE", str(tmp_path / "vectors.sqlite3"))
    calls = []
    embed = FakeEmbedder.embed

    def counted(self, texts):
        calls.append(list(texts))
        return embed(self, texts)

    monkeypatch.setattr(FakeEmbedder, "embed", counted)
    for _ in range(2):
        with closing(Store(":memory:", tokenizer=EnglishTokenizer())) as store:
            backend = IndexedScenes(store, scenes, OWNER, Semantic.from_env())
            backend.rebuild("0001-01-01", NOW.date().isoformat())
            rows, _ = backend.retrieve(QUERY, NOW, 5)
            assert rows[0]["id"] == expected
            debug = backend.retrieval_debug
            assert set(debug["lanes"]) == {"keyword", "vector"}
            keyword_hit = debug["lanes"]["keyword"][0]["key"]
            assert debug["scores"][str(keyword_hit)]["rrf"] > 1 / 61
    assert len(calls) == 3
    assert calls[0] == calls[2] == [QUERY]
    assert len(calls[1]) == 2


@pytest.mark.parametrize("error", [TimeoutError, URLError])
def test_embedding_api_failure_keeps_bm25(tmp_path, monkeypatch, error):
    scenes, _ = seed(tmp_path / "scenes.sqlite3")
    baseline = recall_scenes(scenes, OWNER, QUERY, NOW, semantic=Semantic())

    def fail(*args, **kwargs):
        raise error("synthetic failure")

    monkeypatch.setattr("ceyx.semantic.urlopen", fail)
    monkeypatch.setenv("CEYX_EMBEDDER", "api")
    monkeypatch.setenv("CEYX_EMBED_API_KEY", "test-credential")
    monkeypatch.setenv("CEYX_VECTOR_CACHE", "")
    result = recall_scenes(scenes, OWNER, QUERY, NOW)
    assert result.items == baseline.items
    assert Relay().deliver(result.items) == Relay().deliver(baseline.items)
    assert result.pack.debug["semantic"]["vector_fallback"]


@pytest.mark.parametrize("fail", [False, True])
def test_rerank_success_or_timeout(tmp_path, monkeypatch, fail):
    scenes, expected = seed(tmp_path / "scenes.sqlite3")
    monkeypatch.setenv("CEYX_EMBEDDER", "fake")
    baseline = recall_scenes(scenes, OWNER, QUERY, NOW)
    monkeypatch.setenv("CEYX_RERANKER", "api")
    monkeypatch.setenv("CEYX_RERANK_API_KEY", "test-credential")

    def rerank(request, *, timeout):
        assert request.full_url.endswith("/v1/rerank")
        assert len(json.loads(request.data)["documents"]) == 2
        if fail:
            raise TimeoutError
        return BytesIO(b'{"results":[{"index":1},{"index":0}]}')

    monkeypatch.setattr("ceyx.semantic.urlopen", rerank)
    result = recall_scenes(scenes, OWNER, QUERY, NOW)
    if fail:
        assert result.items == baseline.items
        assert result.pack.debug["semantic"]["rerank_fallback"]
    else:
        assert result.pack.debug["semantic"]["reranked"]
        assert result.items[1]["id"] == expected


def test_local_model_loads_lazily(monkeypatch):
    calls = []

    def model(name, **kwargs):
        calls.append(name)
        return SimpleNamespace(encode=lambda texts, **kwargs: SimpleNamespace(
            tolist=lambda: FakeEmbedder().embed(texts),
        ))

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=model))
    embedder = LocalEmbedder()
    assert not calls
    assert embedder.embed([QUERY]) == FakeEmbedder().embed([QUERY])
    assert embedder.embed([QUERY]) == FakeEmbedder().embed([QUERY])
    assert calls == ["BAAI/bge-m3"]


def test_api_embeddings_restore_input_order(monkeypatch):
    monkeypatch.setenv("CEYX_EMBEDDER", "api")
    monkeypatch.setenv("CEYX_EMBED_API_KEY", "test-credential")
    fake = FakeEmbedder()
    texts = ["telescope", "greenhouse"]

    def embeddings(request, *, timeout):
        assert request.full_url.endswith("/v1/embeddings")
        assert json.loads(request.data)["input"] == texts
        rows = [dict(index=i, embedding=vector)
                for i, vector in enumerate(fake.embed(texts))]
        return BytesIO(json.dumps({"data": rows[::-1]}).encode())

    monkeypatch.setattr("ceyx.semantic.urlopen", embeddings)
    assert Semantic.from_env().embedder.embed(texts) == fake.embed(texts)
