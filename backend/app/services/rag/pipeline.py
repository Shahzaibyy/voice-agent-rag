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
    """Complete RAG pipeline with multi-model support"""
    
    def __init__(
        self,
        retriever: RAGRetriever,
        gemini_key: str,
        deepseek_key: str,
        kimi_key: str,
        max_tokens: int = 1024
    ):
        self.retriever = retriever
        
        # Initialize all LLM clients
        self.llm_clients = {
            "gemini": LLMFactory.create_client(
                LLMProvider.GEMINI, gemini_key, max_tokens=max_tokens
            ),
            "deepseek": LLMFactory.create_client(
                LLMProvider.DEEPSEEK, deepseek_key, max_tokens=max_tokens
            ),
            "kimi": LLMFactory.create_client(
                LLMProvider.KIMI, kimi_key, max_tokens=max_tokens
            )
        }
        logger.info("RAG Pipeline initialized with all 3 LLM clients")
    
    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process query through complete RAG pipeline"""
        start_time = time.time()
        
        # Step 1: Retrieve relevant chunks
        retrieved_docs = await self.retriever.retrieve(query)
        context = self.retriever.format_context(retrieved_docs)
        
        # Step 2: Generate responses from all models in parallel
        logger.info(f"Calling all 3 LLMs in parallel for query: {query[:50]}...")
        
        tasks = [
            client.generate_with_timing(query, context)
            for client in self.llm_clients.values()
        ]
        
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process responses
        processed_responses = []
        for response in responses:
            if isinstance(response, Exception):
                logger.error(f"LLM call failed: {response}")
                processed_responses.append({
                    "model": "unknown",
                    "text": "",
                    "response_time": 0,
                    "success": False,
                    "error": str(response)
                })
            else:
                processed_responses.append(response)
        
        total_time = time.time() - start_time
        
        return {
            "query": query,
            "responses": processed_responses,
            "retrieved_chunks": len(retrieved_docs),
            "total_time": round(total_time, 2)
        }
