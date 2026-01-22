# ==================== app/services/embeddings/base.py ====================
from abc import ABC, abstractmethod
from typing import List
import numpy as np

class BaseEmbedding(ABC):
    """Abstract base class for embedding models"""
    
    @abstractmethod
    async def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        pass
    
    @abstractmethod
    async def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts"""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding dimension"""
        pass