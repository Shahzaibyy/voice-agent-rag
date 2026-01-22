
# ==================== app/services/vectorstore/base.py ====================
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

class BaseVectorStore(ABC):
    """Abstract base class for vector stores"""
    
    @abstractmethod
    async def add_texts(
        self,
        texts: List[str],
        embeddings: List[np.ndarray],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add texts with embeddings to the store"""
        pass
    
    @abstractmethod
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors"""
        pass
    
    @abstractmethod
    async def delete(self, ids: List[str]) -> bool:
        """Delete vectors by IDs"""
        pass
    
    @abstractmethod
    async def clear(self) -> bool:
        """Clear all vectors"""
        pass
    
    @abstractmethod
    def count(self) -> int:
        """Return total number of vectors"""
        pass