# ==================== app/config/settings.py ====================
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Voice Agent RAG"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # API Keys - LLM (OpenAI is primary, others optional)
    OPENAI_API_KEY: Optional[str] = None
    DEEPSEEK_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    KIMI_API_KEY: Optional[str] = None
    
    # LLM Provider Selection (defaults to OpenAI if available, else DeepSeek)
    LLM_PROVIDER: str = "openai"  # Options: openai, deepseek, gemini, kimi
    LLM_MODEL: Optional[str] = "gpt-4o-mini"  # Model name override (e.g., "gpt-4", "gpt-4o-mini")
    
    # API Keys - Speech-to-Text (AssemblyAI/Whisper)
    ASSEMBLYAI_API_KEY: str
    
    # API Keys - Text-to-Speech (optional)
    GOOGLE_TTS_CREDENTIALS: str = ""
    
    # Vector Store - ChromaDB
    # Use Chroma Cloud if API key is provided, otherwise use local persistent storage
    CHROMA_API_KEY: Optional[str] = None
    CHROMA_TENANT: Optional[str] = None
    CHROMA_DATABASE: Optional[str] = None
    CHROMA_PERSIST_DIR: str = "./data/vectorstore"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # RAG Configuration - Optimized for Cost and Performance
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 128
    TOP_K_RESULTS: int = 3  # Number of chunks to retrieve (reduced from 5 to minimize context)
    MAX_CONTEXT_TOKENS: int = 1200  # Maximum tokens for context (reduced from 2000, ~4800 chars)
    MAX_CHUNK_LENGTH: int = 400  # Maximum characters per chunk (truncate if longer)
    
    # LLM Configuration
    MAX_TOKENS: int = 1024
    TEMPERATURE: float = 0.7
    REQUEST_TIMEOUT: int = 30
    
    # CORS
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]
    
    # Rate Limiting (Client-side throttling to prevent hitting API limits)
    # For paid accounts: Tier 1 = 60 RPM, Tier 2 = 500 RPM, Tier 3 = 5000 RPM
    # Set this to 80% of your actual limit to leave buffer
    RATE_LIMIT_PER_MINUTE: int = 50  # Default: 50 RPM (safe for Tier 1 paid accounts)
    MIN_DELAY_BETWEEN_REQUESTS: float = 0.05  # Minimum seconds between requests (prevents burst)
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    @property
    def use_chroma_cloud(self) -> bool:
        """Check if Chroma Cloud credentials are provided"""
        return all([
            self.CHROMA_API_KEY,
            self.CHROMA_TENANT,
            self.CHROMA_DATABASE
        ])
    
    def get_llm_provider_key(self) -> tuple[str, str]:
        """
        Get the LLM provider and API key based on configuration.
        Returns (provider_name, api_key)
        
        Priority:
        1. If LLM_PROVIDER is explicitly set, use that provider (require its API key)
        2. Otherwise, auto-detect: OpenAI first (if available), then others
        """
        import logging
        logger = logging.getLogger("voice_agent.config")
        
        provider_lower = self.LLM_PROVIDER.lower()
        
        # If LLM_PROVIDER is explicitly set, enforce it (don't fall back to others)
        if provider_lower == "openai":
            if self.OPENAI_API_KEY:
                logger.info(f"Using OpenAI (explicitly configured via LLM_PROVIDER={self.LLM_PROVIDER})")
                return ("openai", self.OPENAI_API_KEY)
            else:
                error_msg = (
                    "LLM_PROVIDER is set to 'openai' but OPENAI_API_KEY is not set. "
                    "Please set OPENAI_API_KEY in your environment variables."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
        elif provider_lower == "deepseek":
            if self.DEEPSEEK_API_KEY:
                logger.info(f"Using DeepSeek (explicitly configured via LLM_PROVIDER={self.LLM_PROVIDER})")
                return ("deepseek", self.DEEPSEEK_API_KEY)
            else:
                error_msg = (
                    "LLM_PROVIDER is set to 'deepseek' but DEEPSEEK_API_KEY is not set. "
                    "Please set DEEPSEEK_API_KEY in your environment variables."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
        elif provider_lower == "gemini":
            if self.GEMINI_API_KEY:
                logger.info(f"Using Gemini (explicitly configured via LLM_PROVIDER={self.LLM_PROVIDER})")
                return ("gemini", self.GEMINI_API_KEY)
            else:
                error_msg = (
                    "LLM_PROVIDER is set to 'gemini' but GEMINI_API_KEY is not set. "
                    "Please set GEMINI_API_KEY in your environment variables."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
        elif provider_lower == "kimi":
            if self.KIMI_API_KEY:
                logger.info(f"Using Kimi (explicitly configured via LLM_PROVIDER={self.LLM_PROVIDER})")
                return ("kimi", self.KIMI_API_KEY)
            else:
                error_msg = (
                    "LLM_PROVIDER is set to 'kimi' but KIMI_API_KEY is not set. "
                    "Please set KIMI_API_KEY in your environment variables."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
        elif provider_lower == "ollama":
            logger.info(f"✅ Using Ollama (explicitly configured via LLM_PROVIDER={self.LLM_PROVIDER})")
            logger.info("Make sure Ollama is running: docker run -d -p 11434:11434 --name ollama ollama/ollama")
            return ("ollama", "ollama-local")  # No API key needed for local Ollama
        
        # Auto-detect: prioritize OpenAI, then others
        logger.info("Auto-detecting LLM provider (LLM_PROVIDER not explicitly set)...")
        if self.OPENAI_API_KEY:
            logger.info("✅ Found OPENAI_API_KEY - using OpenAI")
            return ("openai", self.OPENAI_API_KEY)
        elif self.DEEPSEEK_API_KEY:
            logger.info("✅ Found DEEPSEEK_API_KEY - using DeepSeek")
            return ("deepseek", self.DEEPSEEK_API_KEY)
        elif self.GEMINI_API_KEY:
            logger.info("✅ Found GEMINI_API_KEY - using Gemini")
            return ("gemini", self.GEMINI_API_KEY)
        elif self.KIMI_API_KEY:
            logger.info("✅ Found KIMI_API_KEY - using Kimi")
            return ("kimi", self.KIMI_API_KEY)
        else:
            error_msg = (
                "No LLM API key found. Please set one of the following in environment variables: "
                "OPENAI_API_KEY, DEEPSEEK_API_KEY, GEMINI_API_KEY, or KIMI_API_KEY. "
                "Or set LLM_PROVIDER to specify which provider to use."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)


@lru_cache()
def get_settings() -> Settings:
    return Settings()