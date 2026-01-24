# ==================== app/services/llm/openai_client.py ====================
import httpx
import asyncio
from .base import BaseLLMClient
from app.core.exceptions import LLMException
from app.utils.rate_limiter import get_openai_rate_limiter
import logging

logger = logging.getLogger("voice_agent.llm.openai")

class OpenAIClient(BaseLLMClient):
    """
    OpenAI (ChatGPT) LLM client with rate limiting and retry logic.
    
    Best practices implemented:
    - Client-side rate limiting to prevent hitting API limits
    - Exponential backoff retry for 429 errors
    - Respects Retry-After header
    - Minimum delay between requests
    - Request queuing
    """
    
    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-3.5-turbo",
        max_tokens: int = 1024,
        requests_per_minute: int = 10,
        min_delay_between_requests: float = 0.1
    ):
        super().__init__(api_key, model_name, max_tokens)
        self.base_url = "https://api.openai.com/v1"
        self.max_retries = 3  # Maximum retry attempts for rate limits
        self.base_retry_delay = 2.0  # Base delay in seconds (increased for better backoff)
        
        # Initialize rate limiter (shared instance)
        self.rate_limiter = get_openai_rate_limiter(
            requests_per_minute=requests_per_minute,
            min_delay=min_delay_between_requests
        )
        
        logger.info(
            f"Initialized OpenAI client with model: {model_name}, "
            f"rate limit: {requests_per_minute} req/min, "
            f"min delay: {min_delay_between_requests}s"
        )
    
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """
        Generate response from OpenAI with rate limiting and automatic retry.
        
        Best practices:
        - Client-side rate limiting to prevent hitting limits
        - Retries 429 errors with exponential backoff
        - Respects Retry-After header if provided
        - Minimum delay between requests
        - Handles other errors gracefully
        """
        prompt = self._build_prompt(query, context)
        
        headers = {
            "Authorization": f"Bearer {self.api_key[:20]}...",  # Log partial key for security
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": kwargs.get('temperature', 0.7)
        }
        
        # Log what we're sending to OpenAI API (for debugging)
        logger.info("=" * 80)
        logger.info("📤 SENDING TO OPENAI API:")
        logger.info(f"  Endpoint: {self.base_url}/chat/completions")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Max Tokens: {self.max_tokens}")
        logger.info(f"  Temperature: {payload['temperature']}")
        logger.info(f"  Query Length: {len(query)} chars")
        logger.info(f"  Context Length: {len(context)} chars")
        logger.info(f"  Prompt Length: {len(prompt)} chars (~{len(prompt) // 4} tokens estimated)")
        logger.info(f"  Full Prompt Preview (first 500 chars):\n{prompt[:500]}...")
        logger.info("=" * 80)
        
        # Actual headers for API call (full key)
        api_headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # CRITICAL: Acquire rate limiter before making request
        # This prevents hitting rate limits proactively
        logger.debug("Acquiring rate limiter before OpenAI API request...")
        await self.rate_limiter.acquire()
        logger.debug("Rate limiter acquired. Making OpenAI API request...")
        
        # Retry logic for rate limits
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=api_headers
                    )
                    
                    # Log response info
                    logger.info("📥 OPENAI API RESPONSE:")
                    logger.info(f"  Status Code: {response.status_code}")
                    if response.status_code == 200:
                        response_data = response.json()
                        usage = response_data.get('usage', {})
                        logger.info(f"  Tokens Used: {usage.get('prompt_tokens', 'N/A')} prompt + {usage.get('completion_tokens', 'N/A')} completion = {usage.get('total_tokens', 'N/A')} total")
                        logger.info(f"  Response Length: {len(response_data.get('choices', [{}])[0].get('message', {}).get('content', ''))} chars")
                    logger.info("=" * 80)
                    
                    # Handle 429 Rate Limit with retry
                    if response.status_code == 429:
                        # Check for Retry-After header
                        retry_after = response.headers.get('Retry-After')
                        if retry_after:
                            try:
                                wait_time = float(retry_after)
                                logger.warning(
                                    f"Rate limit hit. Retry-After header says wait {wait_time}s. "
                                    f"Attempt {attempt + 1}/{self.max_retries}"
                                )
                                await asyncio.sleep(wait_time)
                                continue  # Retry
                            except ValueError:
                                pass
                        
                        # Exponential backoff: 2s, 4s, 8s (increased for better backoff)
                        wait_time = self.base_retry_delay * (2 ** attempt)
                        
                        if attempt < self.max_retries - 1:
                            logger.warning(
                                f"Rate limit exceeded (429). Retrying in {wait_time:.1f}s "
                                f"(attempt {attempt + 1}/{self.max_retries}). "
                                f"Consider increasing rate limiter settings."
                            )
                            await asyncio.sleep(wait_time)
                            # Re-acquire rate limiter after backoff
                            await self.rate_limiter.acquire()
                            continue  # Retry
                        else:
                            # Last attempt failed
                            error_msg = (
                                f"OpenAI API rate limit exceeded after {self.max_retries} retries. "
                                "Please wait a few minutes before making more requests. "
                                "Check your rate limits at https://platform.openai.com/account/rate-limits"
                            )
                            logger.error(error_msg)
                            raise LLMException(error_msg, model="openai")
                    
                    # Handle other specific HTTP errors
                    elif response.status_code == 402:
                        error_msg = (
                            "OpenAI API returned 402 Payment Required. "
                            "Your API key may have no credits or your account needs payment. "
                            "Please check your OpenAI account balance and billing status at https://platform.openai.com/"
                        )
                        logger.error(error_msg)
                        raise LLMException(error_msg, model="openai")
                    elif response.status_code == 401:
                        error_msg = (
                            "OpenAI API returned 401 Unauthorized. "
                            "Your API key may be invalid or expired. "
                            "Please verify your OPENAI_API_KEY in the environment variables."
                        )
                        logger.error(error_msg)
                        raise LLMException(error_msg, model="openai")
                    elif response.status_code == 500:
                        error_msg = (
                            "OpenAI API returned 500 Internal Server Error. "
                            "OpenAI's servers are experiencing issues. Please try again later."
                        )
                        logger.error(error_msg)
                        raise LLMException(error_msg, model="openai")
                    elif response.status_code == 503:
                        # Service unavailable - retry with backoff
                        if attempt < self.max_retries - 1:
                            wait_time = self.base_retry_delay * (2 ** attempt)
                            logger.warning(
                                f"OpenAI API unavailable (503). Retrying in {wait_time:.1f}s "
                                f"(attempt {attempt + 1}/{self.max_retries})"
                            )
                            await asyncio.sleep(wait_time)
                            continue
                        else:
                            error_msg = (
                                "OpenAI API is currently unavailable. "
                                "Please try again in a few moments."
                            )
                            logger.error(error_msg)
                            raise LLMException(error_msg, model="openai")
                    
                    # Success - return the response
                    response.raise_for_status()
                    result = response.json()
                    return result['choices'][0]['message']['content']
                    
            except httpx.HTTPStatusError as e:
                # Already handled above, but catch any unexpected status codes
                if e.response.status_code == 429 and attempt < self.max_retries - 1:
                    continue  # Will be handled by retry logic above
                error_msg = f"OpenAI API HTTP error {e.response.status_code}: {str(e)}"
                logger.error(error_msg)
                last_exception = LLMException(error_msg, model="openai")
                if attempt == self.max_retries - 1:
                    raise last_exception
                    
            except httpx.RequestError as e:
                # Network errors - retry with backoff
                if attempt < self.max_retries - 1:
                    wait_time = self.base_retry_delay * (2 ** attempt)
                    logger.warning(
                        f"OpenAI API request failed (network error). Retrying in {wait_time:.1f}s "
                        f"(attempt {attempt + 1}/{self.max_retries}): {str(e)}"
                    )
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    error_msg = f"OpenAI API request failed after {self.max_retries} retries: {str(e)}. Please check your internet connection."
                    logger.error(error_msg)
                    raise LLMException(error_msg, model="openai")
                    
            except LLMException:
                # Re-raise LLM exceptions (already handled)
                raise
                
            except Exception as e:
                # Unexpected errors
                error_msg = f"OpenAI API unexpected error: {str(e)}"
                logger.error(error_msg)
                last_exception = LLMException(error_msg, model="openai")
                if attempt == self.max_retries - 1:
                    raise last_exception
        
        # If we get here, all retries failed
        if last_exception:
            raise last_exception
        else:
            raise LLMException("OpenAI API request failed after all retries", model="openai")
