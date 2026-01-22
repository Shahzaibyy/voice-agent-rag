# ==================== app/services/llm/gemini_client.py ====================
import google.generativeai as genai
from .base import BaseLLMClient
from app.core.exceptions import LLMException
import logging

logger = logging.getLogger("voice_agent.llm.gemini")

class GeminiClient(BaseLLMClient):
    """Google Gemini LLM client"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-pro", max_tokens: int = 1024):
        super().__init__(api_key, model_name, max_tokens)
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        logger.info(f"Initialized Gemini client with model: {model_name}")
    
    async def generate(self, query: str, context: str, **kwargs) -> str:
        """Generate response from Gemini"""
        try:
            prompt = self._build_prompt(query, context)
            
            generation_config = genai.types.GenerationConfig(
                max_output_tokens=self.max_tokens,
                temperature=kwargs.get('temperature', 0.7)
            )
            
            response = await self.model.generate_content_async(
                prompt,
                generation_config=generation_config
            )
            
            return response.text
            
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raise LLMException(f"Gemini generation failed: {str(e)}", model="gemini")


