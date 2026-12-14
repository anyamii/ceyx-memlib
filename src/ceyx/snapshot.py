"""Load a self-contained corpus and its row-aligned dense index."""
import json
from types import SimpleNamespace

from .index import BigramTokenizer

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_snapshot(directory, *, dimensions):
    import numpy as np

    corpus = read_json(directory / "corpus.json")
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    return snapshot_data(corpus, vectors, read_json(directory / "summaries.json"),
                         read_json(directory / "domains.json"),
                         read_json(directory / "quota.json"), dimensions=dimensions)


def validate_vectors(vectors, *, rows, dimensions):
    if vectors.shape != (rows, dimensions):
        raise ValueError("snapshot corpus IDs or vector shape invalid")


def snapshot_data(corpus, vectors, summaries, domains, quota, *, dimensions):
    """Validate and assemble disk-backed or synthetic snapshot inputs."""
    by = {row["id"]: row for row in corpus}
    if len(by) != len(corpus):
        raise ValueError("snapshot corpus IDs or vector shape invalid")
    validate_vectors(vectors, rows=len(corpus), dimensions=dimensions)
    engine = SimpleNamespace(c=corpus, v=vectors, by=by, tok=BigramTokenizer(),
                             ix={ident: i for i, ident in enumerate(by)})
    return engine, summaries, domains, quota
