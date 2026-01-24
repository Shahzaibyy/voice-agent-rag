# ==================== app/services/vectorstore/chroma_store.py ====================
import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any, Optional
import numpy as np
from .base import BaseVectorStore
from app.core.exceptions import VectorStoreException
from app.config.settings import Settings
import logging
import uuid

logger = logging.getLogger("voice_agent.vectorstore")

class ChromaVectorStore(BaseVectorStore):
    """ChromaDB implementation of vector store with support for Chroma Cloud and local storage"""
    
    def __init__(
        self,
        settings: Settings,
        collection_name: str = "sunmarke_docs"
    ):
        """
        Initialize ChromaDB vector store with automatic fallback to local storage.
        
        Best practices:
        - Try Chroma Cloud first if credentials are provided
        - Automatically fallback to local storage on Cloud failure
        - Provide clear error messages and logging
        """
        self.settings = settings
        self.collection_name = collection_name
        self._use_cloud = False
        
        # Try Chroma Cloud first if credentials are provided
        if settings.use_chroma_cloud:
            try:
                logger.info("Attempting to initialize ChromaDB Cloud client...")
                self.client = chromadb.CloudClient(
                    api_key=settings.CHROMA_API_KEY,
                    tenant=settings.CHROMA_TENANT,
                    database=settings.CHROMA_DATABASE
                )
                # Test connection by trying to list collections (lightweight operation)
                try:
                    _ = self.client.list_collections()
                    self._use_cloud = True
                    logger.info(
                        f"✅ ChromaDB Cloud initialized successfully - "
                        f"Tenant: {settings.CHROMA_TENANT}, Database: {settings.CHROMA_DATABASE}"
                    )
                except Exception as test_error:
                    # Connection test failed, fallback to local
                    raise test_error
            except Exception as cloud_error:
                error_msg = str(cloud_error)
                logger.warning(
                    f"⚠️ ChromaDB Cloud initialization failed: {error_msg}. "
                    f"Falling back to local persistent storage."
                )
                
                # Check if it's a known API version issue
                if "v1 API is deprecated" in error_msg or "410" in error_msg or "Gone" in error_msg:
                    logger.warning(
                        "ChromaDB Cloud API v1 is deprecated or tenant not found. "
                        "Please update your ChromaDB client version or verify your Cloud credentials. "
                        "Using local storage as fallback."
                    )
                elif "Could not connect to tenant" in error_msg:
                    logger.warning(
                        f"ChromaDB Cloud tenant '{settings.CHROMA_TENANT}' not found or invalid. "
                        "Please verify your Cloud credentials. Using local storage as fallback."
                    )
                
                # Fallback to local storage
                self._initialize_local_storage(settings)
        else:
            # Use local storage directly
            logger.info("Chroma Cloud credentials not provided. Using local persistent storage.")
            self._initialize_local_storage(settings)
        
        # Initialize collection
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Collection '{collection_name}' ready (mode: {'Cloud' if self._use_cloud else 'Local'})")
        except Exception as e:
            logger.error(f"Failed to create/get collection '{collection_name}': {e}")
            raise VectorStoreException(f"Failed to initialize collection: {str(e)}")
    
    def _initialize_local_storage(self, settings: Settings) -> None:
        """Initialize local persistent ChromaDB storage"""
        try:
            logger.info(f"Initializing ChromaDB local persistent client at {settings.CHROMA_PERSIST_DIR}...")
            self.client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            logger.info(f"✅ ChromaDB local storage initialized at {settings.CHROMA_PERSIST_DIR}")
        except Exception as e:
            logger.error(f"Failed to initialize local ChromaDB storage: {e}")
            raise VectorStoreException(
                f"Failed to initialize ChromaDB local storage: {str(e)}. "
                f"Please check write permissions for {settings.CHROMA_PERSIST_DIR}"
            )
    
    async def add_texts(
        self,
        texts: List[str],
        embeddings: List[np.ndarray],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add texts with embeddings to the vector store.
        
        Best practices:
        - Validates input before processing
        - Handles empty lists gracefully
        - Provides clear error messages
        """
        # Validate inputs
        if not texts or len(texts) == 0:
            logger.warning("Attempted to add empty texts list. Skipping.")
            return []
        
        if not embeddings or len(embeddings) == 0:
            logger.warning("Attempted to add empty embeddings list. Skipping.")
            return []
        
        if len(texts) != len(embeddings):
            raise VectorStoreException(
                f"Mismatch between texts ({len(texts)}) and embeddings ({len(embeddings)}) counts"
            )
        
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
        """Clear all vectors from the collection"""
        try:
            collection_name = self.collection.name
            # Delete existing collection if it exists
            try:
                self.client.delete_collection(collection_name)
            except Exception:
                # Collection might not exist, which is fine
                pass
            
            # Recreate the collection
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Cleared collection '{collection_name}'")
            return True
        except Exception as e:
            logger.error(f"Clear failed: {e}")
            return False
    
    def count(self) -> int:
        """Return total number of vectors"""
        return self.collection.count()


