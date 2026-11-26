import numpy as np

from src.rag.vector_store import VectorStore


def _unit(v):
    v = np.array(v, dtype="float32")
    return v / np.linalg.norm(v)


def test_search_returns_closest():
    vecs = np.stack([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    store = VectorStore(3)
    store.add(vecs, [{"text": "a"}, {"text": "b"}, {"text": "c"}])
    res = store.search(_unit([0.9, 0.1, 0]), k=1)
    assert res[0][0]["text"] == "a"


def test_save_and_load(tmp_path):
    vecs = np.stack([_unit([1, 0]), _unit([0, 1])])
    store = VectorStore(2)
    store.add(vecs, [{"text": "x"}, {"text": "y"}])
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.search(_unit([0, 1]), k=1)[0][0]["text"] == "y"
