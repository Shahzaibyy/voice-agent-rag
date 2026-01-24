# ==================== app/services/llm/deepseek_client.py ====================
import httpx
from .base import BaseLLMClient
from app.core.exceptions import LLMException
import logging

logger = logging.getLogger("voice_agent.llm.deepseek")

class DeepSeekClient(BaseLLMClient):
    """DeepSeek LLM client"""
    
    def __init__(self, api_key: str, model_name: str = "deepseek-chat", max_tokens: int = 1024):
        super().__init__(api_key, model_name, max_tokens)
        self.base_url = "https://api.deepseek.com/v1"
        logger.info(f"Initialized DeepSeek client with model: {model_name}")
    
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """Generate response from DeepSeek"""
        try:
            prompt = self._build_prompt(query, context)
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": kwargs.get('temperature', 0.7)
            }
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers
                )
                
                # Handle specific HTTP errors with clear messages
                if response.status_code == 402:
                    error_msg = (
                        "DeepSeek API returned 402 Payment Required. "
                        "Your API key may have no credits or your account needs payment. "
                        "Please check your DeepSeek account balance and billing status."
                    )
                    logger.error(error_msg)
                    raise LLMException(error_msg, model="deepseek")
                elif response.status_code == 401:
                    error_msg = (
                        "DeepSeek API returned 401 Unauthorized. "
                        "Your API key may be invalid or expired. "
                        "Please verify your DEEPSEEK_API_KEY in the environment variables."
                    )
                    logger.error(error_msg)
                    raise LLMException(error_msg, model="deepseek")
                elif response.status_code == 429:
                    error_msg = (
                        "DeepSeek API returned 429 Too Many Requests. "
                        "Rate limit exceeded. Please wait before making more requests."
                    )
                    logger.error(error_msg)
                    raise LLMException(error_msg, model="deepseek")
                
                response.raise_for_status()
                
                result = response.json()
                return result['choices'][0]['message']['content']
                
        except httpx.HTTPStatusError as e:
            error_msg = f"DeepSeek API HTTP error {e.response.status_code}: {str(e)}"
            logger.error(error_msg)
            raise LLMException(error_msg, model="deepseek")
        except httpx.RequestError as e:
            error_msg = f"DeepSeek API request failed: {str(e)}. Please check your internet connection."
            logger.error(error_msg)
            raise LLMException(error_msg, model="deepseek")
        except Exception as e:
            error_msg = f"DeepSeek API error: {str(e)}"
            logger.error(error_msg)
            raise LLMException(error_msg, model="deepseek")


