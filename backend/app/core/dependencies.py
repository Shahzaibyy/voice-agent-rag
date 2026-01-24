"""
FastAPI Dependencies Module

This module centralizes all dependency injection functions following FastAPI best practices:
- Singleton pattern for expensive services (RAG pipeline, embeddings, vector store, etc.)
- Thread-safe initialization
- Proper error handling and logging
- Type hints and comprehensive documentation
- Reusable across all endpoints

Best Practices:
1. Use dependency injection for all services
2. Initialize expensive services once (singleton pattern)
3. Handle errors gracefully with appropriate exceptions
4. Log initialization and errors for debugging
5. Support dynamic reinitialization when configuration changes
"""

from functools import lru_cache
from typing import Optional
import logging
import threading

from fastapi import Depends

from app.config.settings import Settings, get_settings
from app.services.rag.pipeline import RAGPipeline
from app.services.rag.retriever import RAGRetriever
from app.services.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.services.vectorstore.chroma_store import ChromaVectorStore
from app.services.speech.assemblyai_stt import AssemblyAISTT
from app.services.speech.assemblyai_tts import AssemblyAITTS
from app.services.rag.chunker import TextChunker
from app.core.exceptions import (
    LLMException,
    VectorStoreException,
    EmbeddingException,
    BaseAPIException
)

logger = logging.getLogger("voice_agent.core.dependencies")

# Thread-safe singleton instances
_lock = threading.Lock()
_rag_pipeline: Optional[RAGPipeline] = None
_embedding_service: Optional[SentenceTransformerEmbedding] = None
_vector_store: Optional[ChromaVectorStore] = None
_stt_service: Optional[AssemblyAISTT] = None
_tts_service: Optional[AssemblyAITTS] = None
_chunker: Optional[TextChunker] = None


# ============================================================================
# Settings Dependency
# ============================================================================

def get_settings_dependency() -> Settings:
    """
    Dependency to get application settings.
    
    This is a convenience wrapper around get_settings() for consistency.
    The @lru_cache decorator on get_settings() ensures settings are loaded once.
    
    Returns:
        Settings: Application configuration object
        
    Example:
        ```python
        @router.get("/example")
        async def example_endpoint(settings: Settings = Depends(get_settings_dependency)):
            return {"app_name": settings.APP_NAME}
        ```
    """
    return get_settings()


# ============================================================================
# Embedding Service Dependency
# ============================================================================

def get_embedding_service(
    settings: Settings = Depends(get_settings_dependency)
) -> SentenceTransformerEmbedding:
    """
    Dependency to get embedding service (singleton).
    
    The embedding model is expensive to load, so we initialize it once
    and reuse the same instance across all requests.
    
    Args:
        settings: Application settings
        
    Returns:
        SentenceTransformerEmbedding: Initialized embedding service
        
    Raises:
        EmbeddingException: If embedding model fails to load
        
    Example:
        ```python
        @router.post("/embed")
        async def embed_text(
            text: str,
            embedding_service: SentenceTransformerEmbedding = Depends(get_embedding_service)
        ):
            embedding = await embedding_service.embed_text(text)
            return {"embedding": embedding.tolist()}
        ```
    """
    global _embedding_service
    
    if _embedding_service is None:
        with _lock:
            # Double-check pattern to prevent race conditions
            if _embedding_service is None:
                try:
                    logger.info(f"Initializing embedding service with model: {settings.EMBEDDING_MODEL}")
                    _embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
                    logger.info("✅ Embedding service initialized successfully")
                except Exception as e:
                    logger.error(f"Failed to initialize embedding service: {e}")
                    raise EmbeddingException(f"Failed to initialize embedding service: {str(e)}")
    
    return _embedding_service


# ============================================================================
# Vector Store Dependency
# ============================================================================

def get_vector_store(
    settings: Settings = Depends(get_settings_dependency)
) -> ChromaVectorStore:
    """
    Dependency to get vector store (singleton).
    
    The vector store connection is expensive to establish, so we initialize
    it once and reuse the same instance across all requests.
    
    Args:
        settings: Application settings
        
    Returns:
        ChromaVectorStore: Initialized vector store
        
    Raises:
        VectorStoreException: If vector store fails to initialize
        
    Example:
        ```python
        @router.get("/search")
        async def search_vectors(
            query: str,
            vector_store: ChromaVectorStore = Depends(get_vector_store),
            embedding_service: SentenceTransformerEmbedding = Depends(get_embedding_service)
        ):
            query_embedding = await embedding_service.embed_text(query)
            results = await vector_store.search(query_embedding, top_k=5)
            return results
        ```
    """
    global _vector_store
    
    if _vector_store is None:
        with _lock:
            # Double-check pattern to prevent race conditions
            if _vector_store is None:
                try:
                    logger.info("Initializing vector store...")
                    _vector_store = ChromaVectorStore(settings)
                    logger.info("✅ Vector store initialized successfully")
                except Exception as e:
                    logger.error(f"Failed to initialize vector store: {e}")
                    raise VectorStoreException(f"Failed to initialize vector store: {str(e)}")
    
    return _vector_store


# ============================================================================
# Text Chunker Dependency
# ============================================================================

def get_chunker(
    settings: Settings = Depends(get_settings_dependency)
) -> TextChunker:
    """
    Dependency to get text chunker.
    
    The chunker is lightweight, but we use a singleton pattern for consistency
    and to ensure all chunks use the same configuration.
    
    Args:
        settings: Application settings
        
    Returns:
        TextChunker: Initialized text chunker with configured chunk size and overlap
        
    Example:
        ```python
        @router.post("/chunk")
        async def chunk_text(
            text: str,
            chunker: TextChunker = Depends(get_chunker)
        ):
            chunks = chunker.chunk_text(text, metadata={"source": "api"})
            return {"chunks": chunks}
        ```
    """
    global _chunker
    
    if _chunker is None:
        with _lock:
            if _chunker is None:
                logger.info(
                    f"Initializing text chunker "
                    f"(chunk_size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})"
                )
                _chunker = TextChunker(
                    chunk_size=settings.CHUNK_SIZE,
                    overlap=settings.CHUNK_OVERLAP
                )
                logger.info("✅ Text chunker initialized successfully")
    
    return _chunker


# ============================================================================
# RAG Pipeline Dependency
# ============================================================================

def get_rag_pipeline(
    settings: Settings = Depends(get_settings_dependency),
    embedding_service: SentenceTransformerEmbedding = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store)
) -> RAGPipeline:
    """
    Dependency to get RAG pipeline (singleton with dynamic reinitialization).
    
    The RAG pipeline is expensive to initialize, so we use a singleton pattern.
    However, it can be reinitialized if the LLM provider changes (e.g., API key updated).
    
    Args:
        settings: Application settings
        embedding_service: Embedding service dependency
        vector_store: Vector store dependency
        
    Returns:
        RAGPipeline: Initialized RAG pipeline with configured LLM
        
    Raises:
        LLMException: If LLM client fails to initialize
        ValueError: If LLM provider or API key is invalid
        
    Example:
        ```python
        @router.post("/query")
        async def query(
            request: QueryRequest,
            pipeline: RAGPipeline = Depends(get_rag_pipeline)
        ):
            result = await pipeline.process_query(request.query)
            return result
        ```
    """
    global _rag_pipeline
    
    # Get current LLM provider and key
    try:
        llm_provider, api_key = settings.get_llm_provider_key()
    except ValueError as e:
        logger.error(f"LLM provider configuration error: {e}")
        raise
    
    model_name = settings.LLM_MODEL
    
    # Check if we need to reinitialize (provider changed or pipeline not initialized)
    if _rag_pipeline is None or _rag_pipeline.llm_provider != llm_provider:
        with _lock:
            # Double-check pattern to prevent race conditions
            if _rag_pipeline is None or _rag_pipeline.llm_provider != llm_provider:
                if _rag_pipeline is not None:
                    logger.info(
                        f"LLM provider changed from {_rag_pipeline.llm_provider} to {llm_provider}. "
                        f"Reinitializing RAG pipeline..."
                    )
                else:
                    logger.info("Initializing RAG pipeline...")
                
                try:
                    # Initialize retriever
                    retriever = RAGRetriever(
                        embedding_service=embedding_service,
                        vector_store=vector_store,
                        top_k=settings.TOP_K_RESULTS
                    )
                    
                    # Initialize RAG pipeline with configured LLM and rate limiting
                    _rag_pipeline = RAGPipeline(
                        retriever=retriever,
                        llm_provider=llm_provider,
                        api_key=api_key,
                        model_name=model_name,
                        max_tokens=settings.MAX_TOKENS,
                        requests_per_minute=settings.RATE_LIMIT_PER_MINUTE,
                        min_delay_between_requests=settings.MIN_DELAY_BETWEEN_REQUESTS,
                        max_context_tokens=settings.MAX_CONTEXT_TOKENS,
                        max_chunk_length=settings.MAX_CHUNK_LENGTH
                    )
                    
                    logger.info(
                        f"✅ RAG pipeline initialized successfully "
                        f"(provider: {llm_provider}, model: {model_name})"
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize RAG pipeline: {e}")
                    raise LLMException(f"Failed to initialize RAG pipeline: {str(e)}")
    
    return _rag_pipeline


# ============================================================================
# Speech-to-Text Service Dependency
# ============================================================================

def get_stt_service(
    settings: Settings = Depends(get_settings_dependency)
) -> AssemblyAISTT:
    """
    Dependency to get Speech-to-Text service (singleton).
    
    The STT service is initialized once and reused across all requests.
    
    Args:
        settings: Application settings
        
    Returns:
        AssemblyAISTT: Initialized STT service
        
    Raises:
        BaseAPIException: If STT service fails to initialize
        
    Example:
        ```python
        @router.post("/transcribe")
        async def transcribe_audio(
            audio_data: str,
            stt: AssemblyAISTT = Depends(get_stt_service)
        ):
            text = await stt.transcribe_base64(audio_data)
            return {"text": text}
        ```
    """
    global _stt_service
    
    if _stt_service is None:
        with _lock:
            # Double-check pattern to prevent race conditions
            if _stt_service is None:
                try:
                    if not settings.ASSEMBLYAI_API_KEY:
                        raise ValueError("ASSEMBLYAI_API_KEY is required for STT service")
                    
                    logger.info("Initializing AssemblyAI STT service...")
                    _stt_service = AssemblyAISTT(settings.ASSEMBLYAI_API_KEY)
                    logger.info("✅ STT service initialized successfully")
                except Exception as e:
                    logger.error(f"Failed to initialize STT service: {e}")
                    raise BaseAPIException(f"Failed to initialize STT service: {str(e)}", 500)
    
    return _stt_service


# ============================================================================
# Text-to-Speech Service Dependency
# ============================================================================

def get_tts_service(
    settings: Settings = Depends(get_settings_dependency)
) -> AssemblyAITTS:
    """
    Dependency to get Text-to-Speech service (singleton).
    
    The TTS service is initialized once and reused across all requests.
    
    Args:
        settings: Application settings
        
    Returns:
        AssemblyAITTS: Initialized TTS service
        
    Raises:
        BaseAPIException: If TTS service fails to initialize
        
    Example:
        ```python
        @router.post("/synthesize")
        async def synthesize_speech(
            text: str,
            tts: AssemblyAITTS = Depends(get_tts_service)
        ):
            filename, audio_bytes = await tts.synthesize(text)
            return {"audio": base64.b64encode(audio_bytes).decode()}
        ```
    """
    global _tts_service
    
    if _tts_service is None:
        with _lock:
            # Double-check pattern to prevent race conditions
            if _tts_service is None:
                try:
                    if not settings.ASSEMBLYAI_API_KEY:
                        raise ValueError("ASSEMBLYAI_API_KEY is required for TTS service")
                    
                    logger.info("Initializing AssemblyAI TTS service...")
                    _tts_service = AssemblyAITTS(settings.ASSEMBLYAI_API_KEY)
                    logger.info("✅ TTS service initialized successfully")
                except Exception as e:
                    logger.error(f"Failed to initialize TTS service: {e}")
                    raise BaseAPIException(f"Failed to initialize TTS service: {str(e)}", 500)
    
    return _tts_service


# ============================================================================
# Utility Functions
# ============================================================================

def reset_dependencies() -> None:
    """
    Reset all singleton dependencies.
    
    This is useful for testing or when configuration changes require
    reinitialization of all services.
    
    Warning: This should only be used in testing or during configuration updates.
    In production, dependencies should be reinitialized automatically when needed.
    
    Example:
        ```python
        # In tests
        reset_dependencies()
        # Now all services will be reinitialized on next request
        ```
    """
    global _rag_pipeline, _embedding_service, _vector_store, _stt_service, _tts_service, _chunker
    
    with _lock:
        logger.info("Resetting all dependencies...")
        _rag_pipeline = None
        _embedding_service = None
        _vector_store = None
        _stt_service = None
        _tts_service = None
        _chunker = None
        logger.info("✅ All dependencies reset")


def get_dependency_status() -> dict:
    """
    Get the status of all dependencies.
    
    Useful for health checks and debugging.
    
    Returns:
        dict: Status of all dependencies with initialization state
        
    Example:
        ```python
        @router.get("/dependencies/status")
        async def dependency_status():
            return get_dependency_status()
        ```
    """
    return {
        "rag_pipeline": _rag_pipeline is not None,
        "embedding_service": _embedding_service is not None,
        "vector_store": _vector_store is not None,
        "stt_service": _stt_service is not None,
        "tts_service": _tts_service is not None,
        "chunker": _chunker is not None,
        "rag_pipeline_provider": _rag_pipeline.llm_provider if _rag_pipeline else None,
    }
