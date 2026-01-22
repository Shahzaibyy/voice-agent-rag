
# ==================== app/services/llm/kimi_client.py ====================
import httpx
from .base import BaseLLMClient
from app.core.exceptions import LLMException
import logging

logger = logging.getLogger("voice_agent.llm.kimi")

class KimiClient(BaseLLMClient):
    """Kimi (Moonshot AI) LLM client"""
    
    def __init__(self, api_key: str, model_name: str = "moonshot-v1-8k", max_tokens: int = 1024):
        super().__init__(api_key, model_name, max_tokens)
        self.base_url = "https://api.moonshot.cn/v1"
        logger.info(f"Initialized Kimi client with model: {model_name}")
    
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """Generate response from Kimi"""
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
                response.raise_for_status()
                
                result = response.json()
                return result['choices'][0]['message']['content']
                
        except Exception as e:
            logger.error(f"Kimi API error: {e}")
            raise LLMException(f"Kimi generation failed: {str(e)}", model="kimi")

