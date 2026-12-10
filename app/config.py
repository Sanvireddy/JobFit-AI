"""Central configuration for JobFit-AI.

All filesystem paths are anchored to the repository root so every entrypoint
works regardless of the current working directory. Model names can be
overridden through environment variables without touching code.
"""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# --- Storage ---------------------------------------------------------------
DB_PATH = ROOT_DIR / "jobs.db"
FAISS_INDEX_PATH = ROOT_DIR / "job_desc.index"
OUTPUT_DIR = ROOT_DIR / "outputs"

# --- Prompts ---------------------------------------------------------------
EXTRACTION_PROMPT_PATH = ROOT_DIR / "app" / "llm" / "prompts" / "extraction_prompt.txt"

# --- Models ----------------------------------------------------------------
# Sentence-transformers model used for job/resume embeddings.
# bge-m3 reads up to 8,192 tokens and is multilingual (English and German JDs).
# The previous default, all-MiniLM-L6-v2, silently truncated input at 256 word
# pieces, so it only saw roughly the first fifth of a typical job description.
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")

# Upper bound on tokens the embedding model reads per text; longer text is
# truncated (and logged). It can only lower the model's own limit, never raise it.
EMBEDDING_MAX_TOKENS = int(os.environ.get("EMBEDDING_MAX_TOKENS", "8192"))

# The vector dimension is read from the loaded model, not hard-coded, so
# swapping EMBEDDING_MODEL cannot leave a mismatched index behind.
FAISS_INDEX_META_PATH = ROOT_DIR / "job_desc.index.meta.json"

# Local Ollama model used for structured metadata extraction.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# Groq-hosted model that powers the agent loop (must support tool calling).
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
