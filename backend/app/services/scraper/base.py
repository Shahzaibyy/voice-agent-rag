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
