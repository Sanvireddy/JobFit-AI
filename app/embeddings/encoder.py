"""Text embedding via sentence-transformers.

The model is loaded lazily and cached. Loading it at import time (as the old
``embeddings.py`` did) pulled torch into every process that merely imported
the module — including test runs and the agent's import graph.
"""

import logging
from functools import lru_cache

import numpy as np

from app.config import EMBEDDING_MAX_TOKENS, EMBEDDING_MODEL_NAME
from app.observability import add_trace_metadata, traceable

logger = logging.getLogger(__name__)


def _cap_max_seq_length(model, limit: int) -> None:
    """Lower the model's input limit to ``limit`` tokens; never raise it.

    Raising it past what the model was trained for would break position
    embeddings, so the model's own limit always wins.
    """
    model.max_seq_length = min(limit, model.max_seq_length)


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    _cap_max_seq_length(model, EMBEDDING_MAX_TOKENS)
    logger.info(
        "Loaded embedding model %s (dim=%d, max_seq_length=%d tokens)",
        EMBEDDING_MODEL_NAME,
        model.get_sentence_embedding_dimension(),
        model.max_seq_length,
    )
    return model


def embedding_dimension() -> int:
    """Vector size of the configured embedding model."""
    return get_embedding_model().get_sentence_embedding_dimension()


def count_truncated(token_counts: list, limit: int) -> int:
    """Number of texts whose token count is above ``limit``."""
    return sum(1 for count in token_counts if count > limit)


def _token_counts(model, texts: list) -> list:
    encoded = model.tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]


@traceable(run_type="embedding", name="embed_texts")
def embed_texts(texts: list) -> np.ndarray:
    """Encode texts into L2-normalized float32 vectors (rows).

    Texts longer than the model's input limit are truncated by the model;
    they are counted and logged so truncation is never silent.
    """
    model = get_embedding_model()
    limit = model.max_seq_length
    truncated = count_truncated(_token_counts(model, texts), limit)
    if truncated:
        logger.warning(
            "%d of %d texts exceed %d tokens and will be truncated by %s",
            truncated,
            len(texts),
            limit,
            EMBEDDING_MODEL_NAME,
        )
    add_trace_metadata(
        embedding_model=EMBEDDING_MODEL_NAME,
        num_texts=len(texts),
        max_seq_length=limit,
        truncated_texts=truncated,
    )
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.asarray(embeddings, dtype=np.float32)
