# ==================== app/services/llm/factory.py ====================
from .base import BaseLLMClient
from .gemini_client import GeminiClient
from .deepseek_client import DeepSeekClient
from .kimi_client import KimiClient
from app.models.enums import LLMProvider

class LLMFactory:
    """Factory for creating LLM clients"""
    
    @staticmethod
    def create_client(
        provider: LLMProvider,
        api_key: str,
        model_name: str = None,
        max_tokens: int = 1024
    ) -> BaseLLMClient:
        """Create LLM client based on provider"""
        
        if provider == LLMProvider.GEMINI:
            return GeminiClient(api_key, model_name or "gemini-pro", max_tokens)
        elif provider == LLMProvider.DEEPSEEK:
            return DeepSeekClient(api_key, model_name or "deepseek-chat", max_tokens)
        elif provider == LLMProvider.KIMI:
            return KimiClient(api_key, model_name or "moonshot-v1-8k", max_tokens)
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")