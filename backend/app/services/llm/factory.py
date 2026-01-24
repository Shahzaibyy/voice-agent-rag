# ==================== app/services/llm/factory.py ====================
from typing import TYPE_CHECKING
from app.models.enums import LLMProvider

if TYPE_CHECKING:
    from .base import BaseLLMClient

class LLMFactory:
    """Factory for creating LLM clients with lazy imports"""
    
    @staticmethod
    def create_client(
        provider: LLMProvider,
        api_key: str,
        model_name: str = None,
        max_tokens: int = 1024,
        requests_per_minute: int = 10,
        min_delay_between_requests: float = 0.1
    ) -> "BaseLLMClient":
        """
        Create LLM client based on provider.
        Uses lazy imports to avoid loading unused dependencies.
        
        Args:
            provider: LLM provider enum
            api_key: API key for the provider
            model_name: Model name (optional)
            max_tokens: Maximum tokens to generate
            requests_per_minute: Rate limit for client-side throttling
            min_delay_between_requests: Minimum delay between requests in seconds
        """
        if provider == LLMProvider.OPENAI:
            # Lazy import - only import when actually needed
            from .openai_client import OpenAIClient
            return OpenAIClient(
                api_key,
                model_name or "gpt-3.5-turbo",
                max_tokens,
                requests_per_minute=requests_per_minute,
                min_delay_between_requests=min_delay_between_requests
            )
        elif provider == LLMProvider.GEMINI:
            # Lazy import - only import when actually needed
            from .gemini_client import GeminiClient
            return GeminiClient(
                api_key,
                model_name or "gemini-pro",
                max_tokens,
                requests_per_minute=requests_per_minute,
                min_delay_between_requests=min_delay_between_requests
            )
        elif provider == LLMProvider.DEEPSEEK:
            # Lazy import - only import when actually needed
            from .deepseek_client import DeepSeekClient
            return DeepSeekClient(api_key, model_name or "deepseek-chat", max_tokens)
        elif provider == LLMProvider.KIMI:
            # Lazy import - only import when actually needed
            from .kimi_client import KimiClient
            return KimiClient(api_key, model_name or "moonshot-v1-8k", max_tokens)
        elif provider == LLMProvider.OLLAMA:
            # Lazy import - only import when actually needed
            from .ollama_client import OllamaClient
            return OllamaClient(
                api_key,
                model_name or "mistral",
                max_tokens,
                requests_per_minute=requests_per_minute,
                min_delay_between_requests=min_delay_between_requests
            )
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")