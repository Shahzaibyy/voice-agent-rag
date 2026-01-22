
# ==================== app/services/rag/retriever.py ====================
from typing import List, Dict
import numpy as np
from app.services.embeddings.base import BaseEmbedding
from app.services.vectorstore.base import BaseVectorStore
import logging

logger = logging.getLogger("voice_agent.retriever")

class RAGRetriever:
    """RAG retrieval component"""
    
    def __init__(
        self,
        embedding_service: BaseEmbedding,
        vector_store: BaseVectorStore,
        top_k: int = 5
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = top_k
    
    async def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        """Retrieve relevant documents for query"""
        k = top_k or self.top_k
        
        # Generate query embedding
        query_embedding = await self.embedding_service.embed_text(query)
        
        # Search vector store
        results = await self.vector_store.search(query_embedding, top_k=k)
        
        logger.info(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
        return results
    
    def format_context(self, results: List[Dict]) -> str:
        """Format retrieved chunks into context string"""
        context_parts = []
        
        for i, result in enumerate(results, 1):
            text = result['text']
            context_parts.append(f"[Chunk {i}]\n{text}\n")
        
        return "\n".join(context_parts)
