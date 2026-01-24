# ==================== app/services/llm/base.py ====================
from abc import ABC, abstractmethod
from typing import Dict, Any
import time
import logging

logger = logging.getLogger("voice_agent.llm.base")

class BaseLLMClient(ABC):
    """Base class for LLM clients"""
    
    def __init__(self, api_key: str, model_name: str, max_tokens: int = 1024):
        """
        Initialize LLM client
        
        Args:
            api_key: API key for the LLM service
            model_name: Name of the model to use
            max_tokens: Maximum tokens to generate
        """
        self.api_key = api_key
        self.model_name = model_name
        self.max_tokens = max_tokens
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build concise prompt with context for RAG.
        
        Optimized for cost: Minimizes unnecessary tokens while maintaining clarity.
        
        Args:
            query: User query
            context: Retrieved context from vector store
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""Based on the context below, answer the question. If not found, say so.

Context:
{context}
Question: {query}
Answer:"""
        return prompt
    
    @abstractmethod
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """
        Generate response from LLM
        
        Args:
            query: User query
            context: Retrieved context
            **kwargs: Additional parameters (temperature, etc.)
            
        Returns:
            Generated response text
        """
        pass
    
    async def generate_with_timing(
        self, 
        query: str, 
        context: str, 
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate response with timing information
        
        Args:
            query: User query
            context: Retrieved context
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with response, timing, and metadata
        """
        start_time = time.time()
        
        try:
            text = await self.generate(query, context, **kwargs)
            response_time = time.time() - start_time
            
            return {
                "model": self.model_name,
                "text": text,
                "response_time": round(response_time, 2),
                "success": True,
                "error": None
            }
        except Exception as e:
            response_time = time.time() - start_time
            logger.error(f"LLM generation failed: {e}")
            
            return {
                "model": self.model_name,
                "text": "",
                "response_time": round(response_time, 2),
                "success": False,
                "error": str(e)
            }
