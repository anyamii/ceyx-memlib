"""Optional dense retrieval and reranking for the public scene pipeline."""
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from contextlib import closing
from threading import Lock
from typing import Protocol
from urllib.request import Request, urlopen

from .index import BGE_MODEL_NAME, BGE_MODEL_REVISION, BigramTokenizer, FakeEmbedder, cosine


RERANK_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
RERANK_MODEL_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


class Embedder(Protocol):
    version: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class API:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float

    def post(self, endpoint, payload):
        if not self.api_key:
            raise ValueError("missing semantic API key")
        request = Request(
            f"{self.base_url.rstrip('/')}/{endpoint}",
            data=json.dumps(dict(payload, model=self.model)).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)


class APIEmbedder:
    def __init__(self, api):
        self.api = api
        self.version = f"api-v1:{api.base_url.rstrip('/')}:{api.model}"

    def embed(self, texts):
        rows = sorted(self.api.post("embeddings", {"input": texts})["data"],
                      key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("unexpected embedding indices")
        return [row["embedding"] for row in rows]


class LocalEmbedder:
    version = f"{BGE_MODEL_NAME}@{BGE_MODEL_REVISION}:normalized"

    def __init__(self):
        self.model = None
        self.lock = Lock()

    def embed(self, texts):
        if not self.lock.acquire(blocking=False):
            raise TimeoutError
        try:
            if self.model is None:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(BGE_MODEL_NAME, revision=BGE_MODEL_REVISION,
                                                 device="cpu")
            return self.model.encode(texts, normalize_embeddings=True,
                                     show_progress_bar=False).tolist()
        finally:
            self.lock.release()


class LocalReranker:
    def __init__(self, model_name):
        self.model_name = model_name
        self.model = None
        self.lock = Lock()

    def rank(self, query, documents):
        if not documents:
            return []
        # A timed-out worker may still be loading or scoring on the CPU.
        if not self.lock.acquire(blocking=False):
            raise TimeoutError
        try:
            if self.model is None:
                from sentence_transformers import CrossEncoder

                revision = RERANK_MODEL_REVISION if self.model_name == RERANK_MODEL_NAME else None
                self.model = CrossEncoder(self.model_name, revision=revision, device="cpu")
            scores = self.model.predict([(query, document) for document in documents],
                                        show_progress_bar=False)
            if len(scores) != len(documents) or not all(map(math.isfinite, scores)):
                raise ValueError("invalid rerank scores")
            return sorted(range(len(documents)), key=scores.__getitem__, reverse=True)
        finally:
            self.lock.release()



@lru_cache(maxsize=1)
def local_embedder():
    return LocalEmbedder()


@lru_cache(maxsize=4)
def local_reranker(model):
    return LocalReranker(model)


def vectors(embedder, texts, dimension=None):
    result = embedder.embed(texts)
    if len(result) != len(texts):
        raise ValueError("unexpected embedding count")
    for vector in result:
        if dimension is None:
            dimension = len(vector)
        if not dimension or len(vector) != dimension or not all(map(math.isfinite, vector)):
            raise ValueError("invalid embedding vector")
    return result


@dataclass
class Semantic:
    embedder: Embedder | None = None
    reranker: API | LocalReranker | None = None
    cache: Path | None = None
    timeout: float = 2

    @classmethod
    def from_env(cls):
        mode = os.getenv("CEYX_EMBEDDER", "")
        rerank = os.getenv("CEYX_RERANKER", "")
        if not mode and not rerank:
            return cls()
        if mode not in ("", "api", "local", "fake") or rerank not in ("", "api", "local"):
            raise ValueError("invalid CEYX_EMBEDDER or CEYX_RERANKER")
        timeout = float(os.getenv("CEYX_SEMANTIC_TIMEOUT", "2"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("CEYX_SEMANTIC_TIMEOUT must be positive and finite")
        base = os.getenv("CEYX_EMBED_BASE_URL", "https://api.siliconflow.cn/v1")
        key = os.getenv("CEYX_EMBED_API_KEY") or os.getenv("SILICONFLOW_API_KEY", "")
        embedder = None
        if mode == "api":
            embedder = APIEmbedder(API(base, os.getenv("CEYX_EMBED_MODEL", BGE_MODEL_NAME),
                                       key, timeout))
        elif mode == "local":
            embedder = local_embedder()
        elif mode == "fake":
            embedder = FakeEmbedder(BigramTokenizer())
        reranker = None
        if rerank == "local":
            reranker = local_reranker(os.getenv("CEYX_RERANK_MODEL", RERANK_MODEL_NAME))
        elif rerank == "api":
            reranker = API(os.getenv("CEYX_RERANK_BASE_URL", base),
                           os.getenv("CEYX_RERANK_MODEL", RERANK_MODEL_NAME),
                           os.getenv("CEYX_RERANK_API_KEY") or key, timeout)
        default_cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        default_cache = str(default_cache / "ceyx" / "vectors.sqlite3")
        cache = os.getenv("CEYX_VECTOR_CACHE", default_cache if mode in ("api", "local") else "")
        return cls(embedder, reranker, Path(cache) if cache else None, timeout)

    def similarities(self, query, texts, scope):
        query_vector, = vectors(self.embedder, [query])
        if self.cache is None:
            documents = self._embed_documents(texts, len(query_vector))
        else:
            try:
                documents = self._cached_documents(texts, scope, len(query_vector))
            except (OSError, sqlite3.Error):
                documents = self._embed_documents(texts, len(query_vector))
        return [cosine(query_vector, vector) for vector in documents]

    def _embed_documents(self, texts, dimension):
        return [vector for i in range(0, len(texts), 32)
                for vector in vectors(self.embedder, texts[i:i + 32], dimension)]

    def _cached_documents(self, texts, scope, dimension):
        keys = [hashlib.sha256(json.dumps(
            [scope, self.embedder.version, text], ensure_ascii=False,
        ).encode()).hexdigest() for text in texts]
        self.cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cache.touch(mode=0o600)
        with closing(sqlite3.connect(self.cache, timeout=self.timeout)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value TEXT)")
            found = {}
            missing = {}
            for key, text in zip(keys, texts):
                row = db.execute("SELECT value FROM vectors WHERE key=?", (key,)).fetchone()
                try:
                    vector = json.loads(row[0]) if row else []
                    valid = isinstance(vector, list) and len(vector) == dimension and all(
                        type(value) in (int, float) and math.isfinite(value) for value in vector
                    )
                except (ValueError, OverflowError):
                    valid = False
                if valid:
                    found[key] = vector
                else:
                    missing[key] = text
            if missing:
                fresh = self._embed_documents(list(missing.values()), dimension)
                found.update(zip(missing, fresh))
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                               ((key, json.dumps(found[key])) for key in missing))
        return [found[key] for key in keys]

    def rerank(self, query, documents):
        if isinstance(self.reranker, LocalReranker):
            return self.reranker.rank(query, documents)
        rows = self.reranker.post("rerank", {"query": query, "documents": documents,
                                            "top_n": len(documents),
                                            "return_documents": False})["results"]
        order = [row["index"] for row in rows]
        if sorted(order) != list(range(len(documents))):
            raise ValueError("unexpected rerank indices")
        return order
