# ==================== app/api/v1/endpoints/scrape.py ====================
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
import logging
import json

from app.models.schemas import (
    ScrapingRequest, ScrapingResponse,
    JsonIngestionRequest, JsonIngestionResponse
)
from app.services.scraper.sunmarke_scraper import SunmarkeScraper
from app.services.scraper.json_processor import JsonContentProcessor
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
        vector_store = ChromaVectorStore(settings)
        
        # Clear existing data
        await vector_store.clear()
        logger.info("Cleared existing vector store")
        
        # Scrape website
        pages = await scraper.scrape(url, max_pages)
        logger.info(f"Scraped {len(pages)} pages")
        
        # Validate that we have pages
        if not pages or len(pages) == 0:
            logger.warning(
                f"No pages were scraped from {url}. "
                f"This could be due to: 403 Forbidden errors, content filtering, or website protection. "
                f"Please check the scraper logs for details."
            )
            return  # Exit gracefully without error
        
        # Process and chunk all pages
        all_chunks = []
        for page in pages:
            # Validate page has text content
            if not page.get('text') or len(page.get('text', '').strip()) < 10:
                logger.debug(f"Skipping page {page.get('url')} - insufficient text content")
                continue
                
            chunks = chunker.chunk_text(
                page['text'],
                metadata={
                    'url': page['url'],
                    'title': page.get('title', 'Untitled'),
                    'section': page.get('section', 'general')
                }
            )
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks")
        
        # Validate that we have chunks to index
        if not all_chunks or len(all_chunks) == 0:
            logger.warning(
                f"No chunks were created from {len(pages)} pages. "
                f"Pages may have insufficient content or were filtered out."
            )
            return  # Exit gracefully without error
        
        # Generate embeddings and store
        texts = [chunk['text'] for chunk in all_chunks]
        metadatas = [chunk['metadata'] for chunk in all_chunks]
        
        # Validate texts before generating embeddings
        if not texts or len(texts) == 0:
            logger.warning("No texts to embed. Skipping indexing.")
            return
        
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
        vector_store = ChromaVectorStore(settings)
        count = vector_store.count()
        
        return {
            "indexed_chunks": count,
            "status": "ready" if count > 0 else "empty"
        }
    except Exception as e:
        logger.error(f"Failed to get status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def ingest_json_task(
    json_content: dict,
    settings: Settings,
    source_url: str = None
):
    """Background task to process JSON and index content"""
    try:
        logger.info("Starting JSON ingestion task")
        
        # Initialize services
        processor = JsonContentProcessor()
        chunker = TextChunker(
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP
        )
        embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
        vector_store = ChromaVectorStore(settings)
        
        # Process JSON content
        processed = processor.process_json_content(json_content)
        
        if not processed['text'] or len(processed['text'].strip()) < 50:
            logger.warning("Processed JSON has insufficient text content")
            return
        
        metadata = processed['metadata']
        if source_url:
            metadata['url'] = source_url
        
        # Chunk the text
        chunks = chunker.chunk_text(
            processed['text'],
            metadata={
                'url': metadata.get('url', ''),
                'title': metadata.get('title', 'Untitled'),
                'section': 'json_ingestion',
                'source': 'json_file'
            }
        )
        
        logger.info(f"Created {len(chunks)} chunks from JSON content")
        
        if not chunks or len(chunks) == 0:
            logger.warning("No chunks created from JSON content")
            return
        
        # Generate embeddings and store
        texts = [chunk['text'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        embeddings = await embedding_service.embed_texts(texts)
        await vector_store.add_texts(texts, embeddings, metadatas)
        
        logger.info(f"Successfully indexed {len(chunks)} chunks from JSON")
        
    except Exception as e:
        logger.error(f"JSON ingestion task failed: {e}")
        raise


@router.post("/ingest-json", response_model=JsonIngestionResponse)
async def ingest_json(
    request: JsonIngestionRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings)
):
    """
    Ingest content from a JSON file (scraped website data).
    Accepts either file_path or json_content in request body.
    """
    try:
        json_content = None
        source_url = None
        
        # Handle file path
        if request.file_path:
            processor = JsonContentProcessor()
            processed = processor.process_json_file(request.file_path)
            # Create a mock JSON structure for processing
            json_content = {
                'data': {'markdown': processed['text']},
                'metadata': processed['metadata']
            }
            source_url = processed['metadata'].get('url')
        
        # Handle direct JSON content
        elif request.json_content:
            json_content = request.json_content
            if 'metadata' in json_content:
                source_url = json_content['metadata'].get('url')
        
        else:
            raise HTTPException(
                status_code=400,
                detail="Either 'file_path' or 'json_content' must be provided"
            )
        
        # Add ingestion task to background
        background_tasks.add_task(
            ingest_json_task,
            json_content,
            settings,
            source_url
        )
        
        return JsonIngestionResponse(
            success=True,
            chunks_created=0,  # Will be updated in background
            source_url=source_url,
            message="JSON ingestion started. This will run in the background."
        )
        
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"File not found: {request.file_path}")
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {str(e)}")
    except Exception as e:
        logger.error(f"Failed to start JSON ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))
