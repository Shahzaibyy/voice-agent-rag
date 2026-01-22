# ==================== app/main.py ====================
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from app.config.settings import get_settings
from app.core.logging import setup_logging
from app.api.v1.router import api_router

# Setup logging
logger = setup_logging()
settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle management"""
    logger.info("Starting Voice Agent RAG application...")
    yield
    logger.info("Shutting down Voice Agent RAG application...")

# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": settings.APP_NAME,
        "version": settings.VERSION,
        "docs": "/docs"
    }


# ==================== app/api/v1/router.py ====================
from fastapi import APIRouter
from app.api.v1.endpoints import health, query, scrape

api_router = APIRouter()

api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(query.router, prefix="/query", tags=["query"])
api_router.include_router(scrape.router, prefix="/scrape", tags=["scrape"])


# ==================== app/api/v1/endpoints/health.py ====================
from fastapi import APIRouter, Depends
from app.models.schemas import HealthResponse
from app.config.settings import Settings, get_settings
from datetime import datetime

router = APIRouter()

@router.get("/", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)):
    """Health check endpoint"""
    
    services = {
        "gemini": bool(settings.GEMINI_API_KEY),
        "deepseek": bool(settings.DEEPSEEK_API_KEY),
        "kimi": bool(settings.KIMI_API_KEY),
        "vector_store": True,  # Check if we can connect
    }
    
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        services=services
    )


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


# ==================== app/api/v1/endpoints/scrape.py ====================
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
import logging

from app.models.schemas import ScrapingRequest, ScrapingResponse
from app.services.scraper.sunmarke_scraper import SunmarkeScraper
from app.services.rag.chunker import TextChunker
from app.services.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.services.vectorstore.chroma_store import ChromaVectorStore
from app.config.settings import Settings, get_settings

router = APIRouter()
logger = logging.getLogger("voice_agent.api.scrape")

async def scrape_and_index_task(url: str, max_pages: int, settings: Settings):
    """Background task to scrape and index website"""
    try:
        logger.info(f"Starting scraping task for {url}")
        
        # Initialize services
        scraper = SunmarkeScraper()
        chunker = TextChunker(
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP
        )
        embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
        vector_store = ChromaVectorStore(settings.CHROMA_PERSIST_DIR)
        
        # Clear existing data
        await vector_store.clear()
        logger.info("Cleared existing vector store")
        
        # Scrape website
        pages = await scraper.scrape(url, max_pages)
        logger.info(f"Scraped {len(pages)} pages")
        
        # Process and chunk all pages
        all_chunks = []
        for page in pages:
            chunks = chunker.chunk_text(
                page['text'],
                metadata={
                    'url': page['url'],
                    'title': page['title'],
                    'section': page['section']
                }
            )
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks")
        
        # Generate embeddings and store
        texts = [chunk['text'] for chunk in all_chunks]
        metadatas = [chunk['metadata'] for chunk in all_chunks]
        
        embeddings = await embedding_service.embed_texts(texts)
        await vector_store.add_texts(texts, embeddings, metadatas)
        
        logger.info(f"Successfully indexed {len(all_chunks)} chunks")
        
    except Exception as e:
        logger.error(f"Scraping task failed: {e}")
        raise


@router.post("/", response_model=ScrapingResponse)
async def scrape_website(
    request: ScrapingRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings)
):
    """
    Scrape a website and index its content.
    This runs as a background task.
    """
    try:
        # Add scraping task to background
        background_tasks.add_task(
            scrape_and_index_task,
            request.url,
            request.max_pages,
            settings
        )
        
        return ScrapingResponse(
            success=True,
            pages_scraped=0,  # Will be updated in background
            chunks_created=0,
            message=f"Scraping started for {request.url}. This will run in the background."
        )
        
    except Exception as e:
        logger.error(f"Failed to start scraping: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
async def scraping_status(settings: Settings = Depends(get_settings)):
    """Get scraping/indexing status"""
    try:
        vector_store = ChromaVectorStore(settings.CHROMA_PERSIST_DIR)
        count = vector_store.count()
        
        return {
            "indexed_chunks": count,
            "status": "ready" if count > 0 else "empty"
        }
    except Exception as e:
        logger.error(f"Failed to get status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== requirements.txt ====================
"""
fastapi==0.109.0
uvicorn[standard]==0.27.0
pydantic==2.5.3
pydantic-settings==2.1.0

# LLM Clients
google-generativeai==0.3.2
openai==1.10.0
httpx==0.26.0

# Embeddings & Vector Store
sentence-transformers==2.3.1
chromadb==0.4.22
numpy==1.26.3

# Web Scraping
beautifulsoup4==4.12.3
lxml==5.1.0

# Text-to-Speech (optional)
google-cloud-texttospeech==2.16.0

# Utilities
python-multipart==0.0.6
python-jose[cryptography]==3.3.0
python-dotenv==1.0.0
aiofiles==23.2.1

# Testing
pytest==7.4.4
pytest-asyncio==0.23.3
httpx==0.26.0
"""

# ==================== .env.example ====================
"""
# Application
APP_NAME=Voice Agent RAG
VERSION=1.0.0
DEBUG=False

# API Keys
GEMINI_API_KEY=your_gemini_key_here
DEEPSEEK_API_KEY=your_deepseek_key_here
KIMI_API_KEY=your_kimi_key_here
GOOGLE_TTS_CREDENTIALS=path/to/credentials.json

# Vector Store
CHROMA_PERSIST_DIR=./data/vectorstore
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# RAG Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=128
TOP_K_RESULTS=5

# LLM Configuration
MAX_TOKENS=1024
TEMPERATURE=0.7
REQUEST_TIMEOUT=30

# CORS
ALLOWED_ORIGINS=["http://localhost:3000","http://localhost:5173"]

# Rate Limiting
RATE_LIMIT_PER_MINUTE=10
"""