
# ==================== app/core/exceptions.py ====================
class BaseAPIException(Exception):
    """Base exception for all API errors"""
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)

class ScrapingException(BaseAPIException):
    """Raised when web scraping fails"""
    def __init__(self, message: str = "Failed to scrape website"):
        super().__init__(message, 500)

class EmbeddingException(BaseAPIException):
    """Raised when embedding generation fails"""
    def __init__(self, message: str = "Failed to generate embeddings"):
        super().__init__(message, 500)

class VectorStoreException(BaseAPIException):
    """Raised when vector store operation fails"""
    def __init__(self, message: str = "Vector store operation failed"):
        super().__init__(message, 500)

class LLMException(BaseAPIException):
    """Raised when LLM call fails"""
    def __init__(self, message: str = "LLM request failed", model: str = "unknown"):
        self.model = model
        super().__init__(f"{message} (model: {model})", 500)

class OutOfScopeException(BaseAPIException):
    """Raised when query is out of knowledge base scope"""
    def __init__(self, message: str = "Query is outside knowledge base"):
        super().__init__(message, 400)
