# ==================== app/services/llm/ollama_client.py ====================
"""Ollama Local LLM client"""

import logging
from typing import Dict, Any
import ollama

from .base import BaseLLMClient
from app.core.exceptions import LLMException

logger = logging.getLogger("voice_agent.llm.ollama")


class OllamaClient(BaseLLMClient):
    """
    Ollama Local LLM client.
    
    Connects to a local Ollama instance running on port 11434.
    Perfect for offline inference with GPU support on Mac/Linux.
    
    Best practices:
    - Low latency (local inference)
    - GPU acceleration on Mac (Metal) and Linux (CUDA)
    - No API keys or internet required
    - Perfect for voice agents
    """
    
    def __init__(
        self,
        api_key: str = None,  # Not needed for Ollama, but kept for consistency
        model_name: str = "mistral",  # Default to mistral (good balance)
        max_tokens: int = 1024,
        base_url: str = "http://localhost:11434",
        requests_per_minute: int = 100,  # Local, so can be higher
        min_delay_between_requests: float = 0.01
    ):
        super().__init__(api_key or "ollama-local", model_name, max_tokens)
        self.base_url = base_url
        self.ollama_client = ollama.Client(host=base_url)
        
        logger.info(
            f"✅ Initialized Ollama client with model: {model_name}, "
            f"base_url: {base_url}"
        )
    
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """
        Generate response from local Ollama LLM.
        
        Best practices:
        - Local inference (no API calls)
        - Fast response times (GPU accelerated)
        - No internet required
        """
        prompt = self._build_prompt(query, context)
        
        # Log what we're sending
        logger.info("=" * 80)
        logger.info("📤 SENDING TO OLLAMA:")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Base URL: {self.base_url}")
        logger.info(f"  Query Length: {len(query)} chars")
        logger.info(f"  Context Length: {len(context)} chars")
        logger.info(f"  Prompt Length: {len(prompt)} chars (~{len(prompt) // 4} tokens estimated)")
        logger.info(f"  Prompt Preview (first 300 chars):\n{prompt[:300]}...")
        logger.info("=" * 80)
        
        try:
            # Call Ollama API
            response = self.ollama_client.generate(
                model=self.model_name,
                prompt=prompt,
                stream=False,
                options={
                    "num_predict": self.max_tokens,
                    "temperature": kwargs.get('temperature', 0.7),
                    "top_k": 40,
                    "top_p": 0.9,
                }
            )
            
            # Extract response
            if response and response.get('response'):
                response_text = response['response'].strip()
                
                # Log response info
                logger.info("📥 OLLAMA RESPONSE:")
                logger.info(f"  Status: Success")
                logger.info(f"  Response Length: {len(response_text)} chars")
                logger.info(f"  Generation Time: {response.get('eval_duration', 0) / 1e9:.2f}s")
                if response.get('eval_count'):
                    logger.info(f"  Tokens Generated: {response['eval_count']}")
                logger.info("=" * 80)
                
                return response_text
            else:
                raise LLMException("Ollama returned empty response", model="ollama")
                
        except ollama.ResponseError as e:
            error_msg = str(e)
            logger.error(f"Ollama API error: {error_msg}")
            
            if "pull" in error_msg.lower():
                raise LLMException(
                    f"Model '{self.model_name}' not found. "
                    f"Pull it with: docker exec ollama ollama pull {self.model_name}",
                    model="ollama"
                )
            else:
                raise LLMException(f"Ollama generation failed: {error_msg}", model="ollama")
        
        except ConnectionError as e:
            error_msg = f"Cannot connect to Ollama at {self.base_url}. Is it running?"
            logger.error(error_msg)
            logger.error("Start Ollama with: docker run -d -p 11434:11434 --name ollama ollama/ollama")
            raise LLMException(error_msg, model="ollama")
        
        except Exception as e:
            error_msg = f"Ollama unexpected error: {str(e)}"
            logger.error(error_msg)
            raise LLMException(error_msg, model="ollama")
