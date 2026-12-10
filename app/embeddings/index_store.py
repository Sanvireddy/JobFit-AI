"""Load and persist the FAISS index for job description vectors.

Next to the index, a small JSON file records which embedding model built it.
Searching an index built by a different model would compare vectors from two
unrelated spaces (or crash on a dimension mismatch), so that case raises
``IndexModelMismatchError`` with the rebuild command instead.
"""

import json
import logging

import faiss

from app.config import EMBEDDING_MODEL_NAME, FAISS_INDEX_META_PATH, FAISS_INDEX_PATH

logger = logging.getLogger(__name__)

REBUILD_COMMAND = "python -m app.ingestion.build_index --rebuild"


class IndexModelMismatchError(RuntimeError):
    """The saved index was built with a different embedding model."""


def embedding_dimension() -> int:
    # Imported lazily so this module stays importable without torch installed.
    from app.embeddings.encoder import embedding_dimension as model_dimension

    return model_dimension()


def _read_meta() -> dict:
    if not FAISS_INDEX_META_PATH.exists():
        return {}
    try:
        return json.loads(FAISS_INDEX_META_PATH.read_text())
    except (OSError, ValueError):
        logger.warning("Could not read %s; treating index model as unknown", FAISS_INDEX_META_PATH)
        return {}


def create_empty_index() -> faiss.Index:
    """A fresh inner-product flat index sized for the configured model.

    Inner product over L2-normalized vectors is cosine similarity.
    """
    return faiss.IndexFlatIP(embedding_dimension())


def load_or_create_index() -> faiss.Index:
    """Read the index from disk, or start a fresh one.

    Raises ``IndexModelMismatchError`` if the saved index was built with a
    different embedding model or has a different vector size.
    """
    if not FAISS_INDEX_PATH.exists():
        return create_empty_index()
    try:
        index = faiss.read_index(str(FAISS_INDEX_PATH))
    except Exception:
        logger.exception("Failed to read FAISS index at %s; creating a new one", FAISS_INDEX_PATH)
        return create_empty_index()

    built_with = _read_meta().get("model")
    dimension = embedding_dimension()
    if index.d != dimension or (built_with and built_with != EMBEDDING_MODEL_NAME):
        raise IndexModelMismatchError(
            f"FAISS index at {FAISS_INDEX_PATH} was built with "
            f"{built_with or 'an unknown model'} (dim={index.d}), but the configured "
            f"model is {EMBEDDING_MODEL_NAME} (dim={dimension}). Rebuild it with: {REBUILD_COMMAND}"
        )
    return index


def save_index(index: faiss.Index) -> None:
    FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    FAISS_INDEX_META_PATH.write_text(
        json.dumps({"model": EMBEDDING_MODEL_NAME, "dimension": index.d}, indent=2)
    )
    logger.info(
        "Saved FAISS index (%d vectors, model=%s) to %s",
        index.ntotal,
        EMBEDDING_MODEL_NAME,
        FAISS_INDEX_PATH,
    )
