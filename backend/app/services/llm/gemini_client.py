# ==================== app/services/llm/gemini_client.py ====================
import google.generativeai as genai
from .base import BaseLLMClient
from app.core.exceptions import LLMException
from app.utils.rate_limiter import get_openai_rate_limiter
import logging
import asyncio

logger = logging.getLogger("voice_agent.llm.gemini")

class GeminiClient(BaseLLMClient):
    """
    Google Gemini LLM client with rate limiting and error handling.
    
    Best practices:
    - Client-side rate limiting to prevent hitting API limits
    - Proper error handling for Gemini-specific errors
    - Context truncation support
    """
    
    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-pro",
        max_tokens: int = 1024,
        requests_per_minute: int = 50,
        min_delay_between_requests: float = 0.05
    ):
        super().__init__(api_key, model_name, max_tokens)
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        
        # Initialize rate limiter (shared instance, reuse OpenAI limiter logic)
        self.rate_limiter = get_openai_rate_limiter(
            requests_per_minute=requests_per_minute,
            min_delay=min_delay_between_requests
        )
        
        logger.info(
            f"Initialized Gemini client with model: {model_name}, "
            f"rate limit: {requests_per_minute} req/min, "
            f"min delay: {min_delay_between_requests}s"
        )
    
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """
        Generate response from Gemini with rate limiting.
        
        Best practices:
        - Client-side rate limiting
        - Proper error handling
        - Context-aware responses
        """
        prompt = self._build_prompt(query, context)
        
        # Log what we're sending
        logger.info("=" * 80)
        logger.info("📤 SENDING TO GEMINI API:")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Max Tokens: {self.max_tokens}")
        logger.info(f"  Temperature: {kwargs.get('temperature', 0.7)}")
        logger.info(f"  Query Length: {len(query)} chars")
        logger.info(f"  Context Length: {len(context)} chars")
        logger.info(f"  Prompt Length: {len(prompt)} chars (~{len(prompt) // 4} tokens estimated)")
        logger.info(f"  Full Prompt Preview (first 500 chars):\n{prompt[:500]}...")
        logger.info("=" * 80)
        
        # CRITICAL: Acquire rate limiter before making request
        logger.debug("Acquiring rate limiter before Gemini API request...")
        await self.rate_limiter.acquire()
        logger.debug("Rate limiter acquired. Making Gemini API request...")
        
        try:
            generation_config = genai.types.GenerationConfig(
                max_output_tokens=self.max_tokens,
                temperature=kwargs.get('temperature', 0.7)
            )
            
            response = await self.model.generate_content_async(
                prompt,
                generation_config=generation_config
            )
            
            # Log response info
            response_text = response.text
            logger.info("📥 GEMINI API RESPONSE:")
            logger.info(f"  Status: Success")
            logger.info(f"  Response Length: {len(response_text)} chars")
            if hasattr(response, 'usage_metadata'):
                usage = response.usage_metadata
                logger.info(f"  Tokens Used: {getattr(usage, 'prompt_token_count', 'N/A')} prompt + {getattr(usage, 'candidates_token_count', 'N/A')} completion")
            logger.info("=" * 80)
            
            return response_text
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Gemini API error: {error_msg}")
            
            # Handle specific Gemini errors
            if "429" in error_msg or "quota" in error_msg.lower() or "rate limit" in error_msg.lower():
                raise LLMException(
                    f"Gemini API rate limit exceeded: {error_msg}. "
                    "Please wait before making more requests.",
                    model="gemini"
                )
            elif "401" in error_msg or "unauthorized" in error_msg.lower():
                raise LLMException(
                    f"Gemini API authentication failed: {error_msg}. "
                    "Please verify your GEMINI_API_KEY.",
                    model="gemini"
                )
            elif "400" in error_msg or "bad request" in error_msg.lower():
                raise LLMException(
                    f"Gemini API bad request: {error_msg}. "
                    "Please check your prompt and parameters.",
                    model="gemini"
                )
            else:
                raise LLMException(f"Gemini generation failed: {error_msg}", model="gemini")


