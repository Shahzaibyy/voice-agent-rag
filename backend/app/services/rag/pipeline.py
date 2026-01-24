# ==================== app/services/rag/pipeline.py ====================
from typing import List, Dict, Any
import asyncio
import time
from app.services.llm.factory import LLMFactory
from app.models.enums import LLMProvider
from .retriever import RAGRetriever
import logging

logger = logging.getLogger("voice_agent.rag_pipeline")

class RAGPipeline:
    """Complete RAG pipeline with configurable LLM support"""
    
    def __init__(
        self,
        retriever: RAGRetriever,
        llm_provider: str,
        api_key: str,
        model_name: str = None,
        max_tokens: int = 1024,
        requests_per_minute: int = 10,
        min_delay_between_requests: float = 0.1,
        max_context_tokens: int = 2000,
        max_chunk_length: int = 500
    ):
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.max_context_tokens = max_context_tokens
        self.max_chunk_length = max_chunk_length
        
        # Map provider string to enum
        provider_map = {
            "openai": LLMProvider.OPENAI,
            "deepseek": LLMProvider.DEEPSEEK,
            "gemini": LLMProvider.GEMINI,
            "kimi": LLMProvider.KIMI,
            "ollama": LLMProvider.OLLAMA
        }
        
        provider_enum = provider_map.get(llm_provider.lower())
        if not provider_enum:
            raise ValueError(f"Unknown LLM provider: {llm_provider}")
        
        # Get default model name if not provided
        if not model_name:
            model_defaults = {
                "openai": "gpt-4o-mini",  # Use gpt-4o-mini (better quality, lower cost)
                "deepseek": "deepseek-chat",
                "gemini": "gemini-pro",
                "kimi": "moonshot-v1-8k",
                "ollama": "mistral"  # Default Ollama model
            }
            model_name = model_defaults.get(llm_provider.lower(), "mistral")
        
        # Initialize LLM client with rate limiting
        self.llm_client = LLMFactory.create_client(
            provider_enum,
            api_key,
            model_name=model_name,
            max_tokens=max_tokens,
            requests_per_minute=requests_per_minute,
            min_delay_between_requests=min_delay_between_requests
        )
        logger.info(f"RAG Pipeline initialized with {llm_provider.upper()} LLM client (model: {model_name})")
    
    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process query through complete RAG pipeline"""
        start_time = time.time()
        
        # Step 1: Retrieve relevant chunks
        retrieved_docs = await self.retriever.retrieve(query)
        context = self.retriever.format_context(
            retrieved_docs,
            max_context_tokens=self.max_context_tokens,
            max_chunk_length=self.max_chunk_length
        )
        
        # Step 2: Generate response from LLM
        logger.info(f"Calling {self.llm_provider.upper()} LLM for query: {query[:50]}...")
        
        try:
            response = await self.llm_client.generate_with_timing(query, context)
            processed_responses = [response]
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            processed_responses = [{
                "model": self.llm_provider.lower(),
                "text": "",
                "response_time": 0,
                "success": False,
                "error": str(e)
            }]
        
        total_time = time.time() - start_time
        
        return {
            "query": query,
            "responses": processed_responses,
            "retrieved_chunks": len(retrieved_docs),
            "total_time": round(total_time, 2)
        }
