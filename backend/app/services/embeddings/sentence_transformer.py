
# ==================== app/services/embeddings/sentence_transformer.py ====================
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from .base import BaseEmbedding
from app.core.exceptions import EmbeddingException
import logging

logger = logging.getLogger("voice_agent.embeddings")

class SentenceTransformerEmbedding(BaseEmbedding):
    """Sentence Transformer embedding implementation"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            self.model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise EmbeddingException(f"Failed to load model: {str(e)}")
    
    async def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for single text"""
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise EmbeddingException(str(e))
    
    async def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts"""
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return list(embeddings)
        except Exception as e:
            logger.error(f"Batch embedding generation failed: {e}")
            raise EmbeddingException(str(e))
    
    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()
