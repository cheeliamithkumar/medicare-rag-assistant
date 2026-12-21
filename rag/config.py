"""Settings for the whole project. Change values here or with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SOURCES_FILE = DATA_DIR / "sources.json"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
INDEX_DIR = PROCESSED_DIR / "index"

# Chunking: size and overlap are counted in words.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "120"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))

# Retrieval
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "dense")  # bm25 | dense | hybrid (dense scored best in eval/)
TOP_K = int(os.getenv("TOP_K", "5"))
# Below this cosine score (dense mode), the best passage is too weak and the answer is "not found".
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.65"))
# An answer needs at least this share of sentences matched to a source, or it is treated as "not found".
MIN_SUPPORTED = float(os.getenv("MIN_SUPPORTED", "0.5"))

# LLM backend: "ollama", "openai" (any OpenAI-compatible API), "huggingface" (small local model, no setup)
# or "offline" (no LLM; quotes the best passage)
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
