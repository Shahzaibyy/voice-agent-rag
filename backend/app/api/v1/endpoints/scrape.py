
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
