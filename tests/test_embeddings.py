"""Unit tests for the embedding helpers and index/model bookkeeping.

No model download: the embedding dimension is monkeypatched, and the input
limit helper is tested on a stand-in object.
"""

import types

import faiss
import numpy as np
import pytest

from app.embeddings import index_store
from app.embeddings.encoder import _cap_max_seq_length, count_truncated


def test_cap_lowers_the_model_limit():
    model = types.SimpleNamespace(max_seq_length=8192)
    _cap_max_seq_length(model, 2048)
    assert model.max_seq_length == 2048


def test_cap_never_raises_the_model_limit():
    model = types.SimpleNamespace(max_seq_length=256)
    _cap_max_seq_length(model, 8192)
    assert model.max_seq_length == 256


def test_count_truncated_counts_only_texts_over_the_limit():
    assert count_truncated([100, 256, 257, 5000], limit=256) == 2


@pytest.fixture
def index_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(index_store, "FAISS_INDEX_PATH", tmp_path / "job_desc.index")
    monkeypatch.setattr(index_store, "FAISS_INDEX_META_PATH", tmp_path / "job_desc.index.meta.json")
    monkeypatch.setattr(index_store, "EMBEDDING_MODEL_NAME", "model-a")
    monkeypatch.setattr(index_store, "embedding_dimension", lambda: 4)
    return tmp_path


def _saved_index(dim=4):
    index = faiss.IndexFlatIP(dim)
    index.add(np.ones((1, dim), dtype=np.float32))
    index_store.save_index(index)


def test_creates_empty_index_with_model_dimension(index_paths):
    index = index_store.load_or_create_index()
    assert index.d == 4 and index.ntotal == 0


def test_round_trips_index_built_with_same_model(index_paths):
    _saved_index()
    assert index_store.load_or_create_index().ntotal == 1


def test_refuses_index_built_with_another_model(index_paths, monkeypatch):
    _saved_index()
    monkeypatch.setattr(index_store, "EMBEDDING_MODEL_NAME", "model-b")
    with pytest.raises(index_store.IndexModelMismatchError, match="--rebuild"):
        index_store.load_or_create_index()


def test_refuses_legacy_index_with_wrong_dimension(index_paths):
    # A pre-existing MiniLM index (dim 384, no meta file) must not be searched.
    faiss.write_index(faiss.IndexFlatIP(384), str(index_paths / "job_desc.index"))
    with pytest.raises(index_store.IndexModelMismatchError):
        index_store.load_or_create_index()
