# ==================== app/services/rag/retriever.py ====================
"""
RAG Retriever - Handles document retrieval and context formatting.

Best Practices:
- Prioritizes efficient context formatting to minimize token usage
- Implements intelligent truncation to prevent hitting LLM token limits
- Provides clear logging for debugging and optimization
- Maintains code clarity and modularity
"""

from typing import List, Dict
import logging

logger = logging.getLogger("voice_agent.retriever")

# Constants for context formatting
CHARS_PER_TOKEN = 4  # Rough estimate: 1 token ≈ 4 characters
CHUNK_HEADER_OVERHEAD = 12  # "[Chunk N]\n" overhead per chunk


class RAGRetriever:
    """
    RAG retrieval component for document retrieval and context formatting.
    
    This class handles:
    1. Query embedding generation
    2. Vector store similarity search
    3. Intelligent context formatting with size limits
    """
    
    def __init__(
        self,
        embedding_service,
        vector_store,
        top_k: int = 3
    ):
        """
        Initialize RAG Retriever.
        
        Args:
            embedding_service: Service for generating query embeddings
            vector_store: Vector store for similarity search
            top_k: Number of top chunks to retrieve (default: 3, reduced for cost)
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = top_k
        logger.info(f"RAG Retriever initialized with top_k={top_k}")
    
    async def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        """
        Retrieve relevant document chunks for a query.
        
        Args:
            query: User query string
            top_k: Override default number of results to retrieve
            
        Returns:
            List of retrieved chunks with metadata
        """
        k = top_k or self.top_k
        
        # Generate query embedding
        query_embedding = await self.embedding_service.embed_text(query)
        
        # Search vector store for similar chunks
        results = await self.vector_store.search(query_embedding, top_k=k)
        
        logger.info(
            f"Retrieved {len(results)} chunks for query: '{query[:30]}...' "
            f"(top_k={k})"
        )
        return results
    
    def format_context(
        self,
        results: List[Dict],
        max_context_tokens: int = 1200,
        max_chunk_length: int = 400
    ) -> str:
        """
        Format retrieved chunks into context string with intelligent truncation.
        
        This method implements best practices for cost optimization:
        1. Limits total context size to prevent hitting token limits
        2. Truncates individual chunks if too long
        3. Prioritizes earlier (more relevant) chunks
        4. Provides detailed logging
        
        Args:
            results: List of retrieved chunks
            max_context_tokens: Maximum tokens for total context
            max_chunk_length: Maximum characters per individual chunk
            
        Returns:
            Formatted context string ready for LLM
        """
        if not results:
            logger.warning("No results to format into context")
            return ""
        
        context_parts = []
        total_chars = 0
        max_total_chars = max_context_tokens * CHARS_PER_TOKEN
        
        logger.debug(
            f"Starting context formatting: "
            f"max_tokens={max_context_tokens}, "
            f"max_chars={max_total_chars}, "
            f"chunks_to_process={len(results)}"
        )
        
        for i, result in enumerate(results, 1):
            text = result['text']
            
            # Truncate individual chunk if too long
            if len(text) > max_chunk_length:
                text = text[:max_chunk_length]
                logger.debug(f"Chunk {i}: Truncated to {max_chunk_length} chars")
            
            # Format chunk with header
            chunk_text = f"[Chunk {i}]\n{text}\n"
            chunk_chars = len(chunk_text)
            
            # Check if adding this chunk would exceed total limit
            if total_chars + chunk_chars > max_total_chars:
                remaining_chars = max_total_chars - total_chars
                
                # Try to fit partial chunk if enough space
                if remaining_chars > CHUNK_HEADER_OVERHEAD + 50:
                    header = f"[Chunk {i}]\n"
                    available_text_chars = remaining_chars - len(header)
                    partial_text = text[:available_text_chars]
                    context_parts.append(f"{header}{partial_text}...")
                    total_chars += len(header) + len(partial_text) + 3
                
                logger.info(
                    f"Context limit reached at chunk {i}. "
                    f"Included {len(context_parts)} chunks, "
                    f"{total_chars} chars (~{total_chars // CHARS_PER_TOKEN} tokens)"
                )
                break
            
            context_parts.append(chunk_text)
            total_chars += chunk_chars
        
        formatted_context = "".join(context_parts)
        estimated_tokens = len(formatted_context) // CHARS_PER_TOKEN
        
        logger.info(
            f"✅ Context formatted: {len(context_parts)} chunks, "
            f"{len(formatted_context)} chars (~{estimated_tokens} tokens estimated)"
        )
        
        return formatted_context
