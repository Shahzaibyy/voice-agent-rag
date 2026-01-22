# ==================== app/config/settings.py ====================
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Voice Agent RAG"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # API Keys
    GEMINI_API_KEY: str
    DEEPSEEK_API_KEY: str
    KIMI_API_KEY: str
    GOOGLE_TTS_CREDENTIALS: str = ""
    
    # Vector Store
    CHROMA_PERSIST_DIR: str = "./data/vectorstore"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # RAG Configuration
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 128
    TOP_K_RESULTS: int = 5
    
    # LLM Configuration
    MAX_TOKENS: int = 1024
    TEMPERATURE: float = 0.7
    REQUEST_TIMEOUT: int = 30
    
    # CORS
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]
    
    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 10
    
    class Config:
        env_file = ".env"
        case_sensitive = True

@lru_cache()
def get_settings() -> Settings:
    return Settings()