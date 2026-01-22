# ==================== app/services/vectorstore/chroma_store.py ====================
import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any, Optional
import numpy as np
from .base import BaseVectorStore
from app.core.exceptions import VectorStoreException
import logging
import uuid

logger = logging.getLogger("voice_agent.vectorstore")

class ChromaVectorStore(BaseVectorStore):
    """ChromaDB implementation of vector store"""
    
    def __init__(self, persist_directory: str, collection_name: str = "sunmarke_docs"):
        try:
            self.client = chromadb.PersistentClient(
                path=persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"ChromaDB initialized at {persist_directory}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise VectorStoreException(str(e))
    
    async def add_texts(
        self,
        texts: List[str],
        embeddings: List[np.ndarray],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add texts with embeddings"""
        try:
            ids = [str(uuid.uuid4()) for _ in texts]
            
            self.collection.add(
                documents=texts,
                embeddings=[emb.tolist() for emb in embeddings],
                metadatas=metadatas or [{}] * len(texts),
                ids=ids
            )
            logger.info(f"Added {len(texts)} documents to ChromaDB")
            return ids
        except Exception as e:
            logger.error(f"Failed to add texts: {e}")
            raise VectorStoreException(str(e))
    
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors"""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=filter
            )
            
            search_results = []
            for i in range(len(results['documents'][0])):
                search_results.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
            
            return search_results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise VectorStoreException(str(e))
    
    async def delete(self, ids: List[str]) -> bool:
        """Delete vectors by IDs"""
        try:
            self.collection.delete(ids=ids)
            return True
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return False
    
    async def clear(self) -> bool:
        """Clear all vectors"""
        try:
            self.client.delete_collection(self.collection.name)
            self.collection = self.client.create_collection(
                name=self.collection.name,
                metadata={"hnsw:space": "cosine"}
            )
            return True
        except Exception as e:
            logger.error(f"Clear failed: {e}")
            return False
    
    def count(self) -> int:
        """Return total number of vectors"""
        return self.collection.count()


