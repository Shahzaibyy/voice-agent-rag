# ==================== app/api/v1/endpoints/query.py ====================
from fastapi import APIRouter, Depends, HTTPException
from typing import Optional
import logging

from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag.pipeline import RAGPipeline
from app.services.rag.retriever import RAGRetriever
from app.services.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.services.vectorstore.chroma_store import ChromaVectorStore
from app.config.settings import Settings, get_settings

router = APIRouter()
logger = logging.getLogger("voice_agent.api.query")

# Global instances (initialized once)
_rag_pipeline: Optional[RAGPipeline] = None

def get_rag_pipeline(settings: Settings = Depends(get_settings)) -> RAGPipeline:
    """Dependency to get RAG pipeline"""
    global _rag_pipeline
    
    if _rag_pipeline is None:
        logger.info("Initializing RAG pipeline...")
        
        # Initialize components
        embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
        vector_store = ChromaVectorStore(settings.CHROMA_PERSIST_DIR)
        retriever = RAGRetriever(embedding_service, vector_store, settings.TOP_K_RESULTS)
        
        # Initialize RAG pipeline with all LLM clients
        _rag_pipeline = RAGPipeline(
            retriever=retriever,
            gemini_key=settings.GEMINI_API_KEY,
            deepseek_key=settings.DEEPSEEK_API_KEY,
            kimi_key=settings.KIMI_API_KEY,
            max_tokens=settings.MAX_TOKENS
        )
        
        logger.info("RAG pipeline initialized successfully")
    
    return _rag_pipeline


@router.post("/", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """
    Process a query through the RAG pipeline.
    Returns responses from all 3 LLM models.
    """
    try:
        logger.info(f"Processing query: {request.query[:50]}...")
        
        # Process query through RAG pipeline
        result = await pipeline.process_query(request.query)
        
        # Check if at least one model succeeded
        successful_responses = [r for r in result['responses'] if r['success']]
        
        if not successful_responses:
            raise HTTPException(
                status_code=500,
                detail="All LLM models failed to generate responses"
            )
        
        return QueryResponse(**result)
        
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/test")
async def test_query(
    q: str = "What curriculum does Sunmarke School follow?",
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """Test endpoint with a sample query"""
    result = await pipeline.process_query(q)
    return result