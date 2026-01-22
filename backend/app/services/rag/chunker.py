# ==================== app/services/rag/chunker.py ====================
from typing import List, Dict
import re

class TextChunker:
    """Smart text chunking with overlap"""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """Split text into overlapping chunks"""
        # Clean text
        text = self._clean_text(text)
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'metadata': metadata or {}
                })
                
                # Start new chunk with overlap
                overlap_sentences = self._get_overlap_sentences(current_chunk)
                current_chunk = overlap_sentences
                current_length = sum(len(s.split()) for s in current_chunk)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'metadata': metadata or {}
            })
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\:\;]', '', text)
        return text.strip()
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _get_overlap_sentences(self, sentences: List[str]) -> List[str]:
        """Get sentences for overlap"""
        overlap_words = 0
        overlap_sentences = []
        
        for sentence in reversed(sentences):
            sentence_words = len(sentence.split())
            if overlap_words + sentence_words > self.overlap:
                break
            overlap_sentences.insert(0, sentence)
            overlap_words += sentence_words
        
        return overlap_sentences


# ==================== app/services/rag/retriever.py ====================
from typing import List, Dict
import numpy as np
from app.services.embeddings.base import BaseEmbedding
from app.services.vectorstore.base import BaseVectorStore
import logging

logger = logging.getLogger("voice_agent.retriever")

class RAGRetriever:
    """RAG retrieval component"""
    
    def __init__(
        self,
        embedding_service: BaseEmbedding,
        vector_store: BaseVectorStore,
        top_k: int = 5
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = top_k
    
    async def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        """Retrieve relevant documents for query"""
        k = top_k or self.top_k
        
        # Generate query embedding
        query_embedding = await self.embedding_service.embed_text(query)
        
        # Search vector store
        results = await self.vector_store.search(query_embedding, top_k=k)
        
        logger.info(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
        return results
    
    def format_context(self, results: List[Dict]) -> str:
        """Format retrieved chunks into context string"""
        context_parts = []
        
        for i, result in enumerate(results, 1):
            text = result['text']
            context_parts.append(f"[Chunk {i}]\n{text}\n")
        
        return "\n".join(context_parts)


# ==================== app/services/rag/pipeline.py ====================
from typing import List, Dict, Any
import asyncio
import time
from app.services.llm.factory import LLMFactory
from app.models.enums import LLMProvider
from .retriever import RAGRetriever
import logging

logger = logging.getLogger("voice_agent.rag_pipeline")

class RAGPipeline:
    """Complete RAG pipeline with multi-model support"""
    
    def __init__(
        self,
        retriever: RAGRetriever,
        gemini_key: str,
        deepseek_key: str,
        kimi_key: str,
        max_tokens: int = 1024
    ):
        self.retriever = retriever
        
        # Initialize all LLM clients
        self.llm_clients = {
            "gemini": LLMFactory.create_client(
                LLMProvider.GEMINI, gemini_key, max_tokens=max_tokens
            ),
            "deepseek": LLMFactory.create_client(
                LLMProvider.DEEPSEEK, deepseek_key, max_tokens=max_tokens
            ),
            "kimi": LLMFactory.create_client(
                LLMProvider.KIMI, kimi_key, max_tokens=max_tokens
            )
        }
        logger.info("RAG Pipeline initialized with all 3 LLM clients")
    
    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process query through complete RAG pipeline"""
        start_time = time.time()
        
        # Step 1: Retrieve relevant chunks
        retrieved_docs = await self.retriever.retrieve(query)
        context = self.retriever.format_context(retrieved_docs)
        
        # Step 2: Generate responses from all models in parallel
        logger.info(f"Calling all 3 LLMs in parallel for query: {query[:50]}...")
        
        tasks = [
            client.generate_with_timing(query, context)
            for client in self.llm_clients.values()
        ]
        
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process responses
        processed_responses = []
        for response in responses:
            if isinstance(response, Exception):
                logger.error(f"LLM call failed: {response}")
                processed_responses.append({
                    "model": "unknown",
                    "text": "",
                    "response_time": 0,
                    "success": False,
                    "error": str(response)
                })
            else:
                processed_responses.append(response)
        
        total_time = time.time() - start_time
        
        return {
            "query": query,
            "responses": processed_responses,
            "retrieved_chunks": len(retrieved_docs),
            "total_time": round(total_time, 2)
        }


# ==================== app/services/scraper/base.py ====================
from abc import ABC, abstractmethod
from typing import List, Dict

class BaseScraper(ABC):
    """Abstract base class for web scrapers"""
    
    @abstractmethod
    async def scrape(self, url: str, max_pages: int = 50) -> List[Dict]:
        """Scrape website and return structured content"""
        pass
    
    @abstractmethod
    def _extract_text(self, html: str) -> str:
        """Extract clean text from HTML"""
        pass


# ==================== app/services/scraper/sunmarke_scraper.py ====================
from bs4 import BeautifulSoup
import httpx
from typing import List, Dict, Set
from urllib.parse import urljoin, urlparse
import asyncio
from .base import BaseScraper
from app.core.exceptions import ScrapingException
import logging

logger = logging.getLogger("voice_agent.scraper")

class SunmarkeScraper(BaseScraper):
    """Scraper specifically for Sunmarke School website"""
    
    def __init__(self):
        self.visited_urls: Set[str] = set()
        self.base_domain = "sunmarke.com"
    
    async def scrape(self, url: str, max_pages: int = 50) -> List[Dict]:
        """Scrape Sunmarke website"""
        logger.info(f"Starting scrape of {url} (max {max_pages} pages)")
        
        pages_data = []
        urls_to_visit = [url]
        
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            while urls_to_visit and len(pages_data) < max_pages:
                current_url = urls_to_visit.pop(0)
                
                if current_url in self.visited_urls:
                    continue
                
                try:
                    page_data = await self._scrape_page(client, current_url)
                    if page_data:
                        pages_data.append(page_data)
                        self.visited_urls.add(current_url)
                        
                        # Add new URLs to visit
                        new_urls = page_data.get('links', [])
                        urls_to_visit.extend([
                            u for u in new_urls 
                            if u not in self.visited_urls and len(pages_data) < max_pages
                        ])
                    
                    # Be polite - rate limiting
                    await asyncio.sleep(0.5)
                    
                except Exception as e:
                    logger.warning(f"Failed to scrape {current_url}: {e}")
                    continue
        
        logger.info(f"Scraped {len(pages_data)} pages successfully")
        return pages_data
    
    async def _scrape_page(self, client: httpx.AsyncClient, url: str) -> Dict:
        """Scrape a single page"""
        try:
            response = await client.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract text content
            text = self._extract_text(response.text)
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else ""
            
            # Extract links for further crawling
            links = self._extract_links(soup, url)
            
            # Determine section/category from URL
            section = self._categorize_url(url)
            
            return {
                'url': url,
                'title': title_text,
                'text': text,
                'section': section,
                'links': links
            }
            
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            raise ScrapingException(f"Failed to scrape {url}")
    
    def _extract_text(self, html: str) -> str:
        """Extract clean text from HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        # Get text
        text = soup.get_text()
        
        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract all valid links from page"""
        links = []
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(base_url, href)
            
            # Only keep links from same domain
            if self._is_valid_url(full_url):
                links.append(full_url)
        
        return list(set(links))  # Remove duplicates
    
    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid for scraping"""
        parsed = urlparse(url)
        
        # Must be from same domain
        if self.base_domain not in parsed.netloc:
            return False
        
        # Skip certain file types
        excluded_extensions = ['.pdf', '.jpg', '.png', '.gif', '.zip']
        if any(url.lower().endswith(ext) for ext in excluded_extensions):
            return False
        
        return True
    
    def _categorize_url(self, url: str) -> str:
        """Categorize URL based on path"""
        url_lower = url.lower()
        
        if 'admission' in url_lower:
            return 'admissions'
        elif 'curriculum' in url_lower or 'academic' in url_lower:
            return 'curriculum'
        elif 'fee' in url_lower or 'tuition' in url_lower:
            return 'fees'
        elif 'facilit' in url_lower:
            return 'facilities'
        elif 'about' in url_lower:
            return 'about'
        else:
            return 'general'