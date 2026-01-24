# ==================== app/models/enums.py ====================
from enum import Enum

class LLMProvider(str, Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"
    KIMI = "kimi"
    OLLAMA = "ollama"  # Local LLM

class VectorStoreType(str, Enum):
    CHROMA = "chroma"
    FAISS = "faiss"

class EmbeddingModel(str, Enum):
    MINILM = "sentence-transformers/all-MiniLM-L6-v2"
    MPNET = "sentence-transformers/all-mpnet-base-v2"

