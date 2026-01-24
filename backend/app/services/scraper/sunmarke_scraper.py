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
        """Scrape Sunmarke website with proper headers and error handling"""
        logger.info(f"Starting scrape of {url} (max {max_pages} pages)")
        
        pages_data = []
        urls_to_visit = [url]
        
        # Browser-like headers to avoid 403 Forbidden errors
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0',
        }
        
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers=headers,
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
        ) as client:
            while urls_to_visit and len(pages_data) < max_pages:
                current_url = urls_to_visit.pop(0)
                
                if current_url in self.visited_urls:
                    continue
                
                try:
                    logger.debug(f"Scraping: {current_url}")
                    page_data = await self._scrape_page(client, current_url)
                    
                    if page_data:
                        text_length = len(page_data.get('text', '').strip())
                        if text_length > 0:
                            pages_data.append(page_data)
                            self.visited_urls.add(current_url)
                            logger.info(
                                f"✅ Scraped page {len(pages_data)}/{max_pages}: "
                                f"{page_data.get('title', 'Untitled')[:50]} "
                                f"({text_length} chars, {len(page_data.get('links', []))} links)"
                            )
                            
                            # Add new URLs to visit (prioritize important pages)
                            new_urls = page_data.get('links', [])
                            # Filter and prioritize URLs
                            prioritized_urls = self._prioritize_urls(new_urls)
                            urls_to_visit.extend([
                                u for u in prioritized_urls 
                                if u not in self.visited_urls and len(pages_data) < max_pages
                            ])
                        else:
                            logger.debug(f"Page {current_url} has no text content. Skipping...")
                    else:
                        logger.debug(f"Page {current_url} returned None. Skipping...")
                    
                    # Be polite - rate limiting (longer delay to avoid detection)
                    await asyncio.sleep(1.0)
                    
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 403:
                        logger.warning(
                            f"403 Forbidden for {current_url}. "
                            f"This page may be protected or require authentication. Skipping..."
                        )
                    elif e.response.status_code == 404:
                        logger.debug(f"404 Not Found for {current_url}. Skipping...")
                    else:
                        logger.warning(f"HTTP {e.response.status_code} for {current_url}: {e}")
                    continue
                except Exception as e:
                    logger.warning(f"Failed to scrape {current_url}: {e}")
                    continue
        
        logger.info(f"Scraped {len(pages_data)} pages successfully")
        return pages_data
    
    async def _scrape_page(self, client: httpx.AsyncClient, url: str) -> Dict:
        """Scrape a single page with retry logic"""
        max_retries = 2
        retry_delay = 2.0
        
        for attempt in range(max_retries):
            try:
                response = await client.get(url)
                response.raise_for_status()
                
                # Check if we got actual content
                if not response.text or len(response.text) < 50:
                    logger.debug(f"Page {url} returned minimal HTML content ({len(response.text) if response.text else 0} chars). Skipping...")
                    return None
                
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Extract text content
                text = self._extract_text(response.text)
                
                # Relaxed validation - accept pages with at least 20 characters
                # (some pages like contact pages might have less content)
                if len(text.strip()) < 20:
                    logger.debug(f"Page {url} has insufficient text content ({len(text.strip())} chars). Skipping...")
                    return None
                
                # Extract title
                title = soup.find('title')
                title_text = title.get_text().strip() if title else ""
                
                # Extract meta description if available
                meta_desc = soup.find('meta', attrs={'name': 'description'})
                description = meta_desc.get('content', '').strip() if meta_desc else ""
                
                # Extract links for further crawling
                links = self._extract_links(soup, url)
                
                # Determine section/category from URL
                section = self._categorize_url(url)
                
                return {
                    'url': url,
                    'title': title_text,
                    'description': description,
                    'text': text,
                    'section': section,
                    'links': links
                }
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 403:
                    # Don't retry 403 errors
                    logger.warning(f"403 Forbidden for {url}. Skipping...")
                    return None
                elif attempt < max_retries - 1:
                    logger.warning(f"HTTP error for {url}, retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(retry_delay)
                    continue
                else:
                    raise
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Error scraping {url}, retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(retry_delay)
                    continue
                else:
                    logger.error(f"Error scraping {url} after {max_retries} attempts: {e}")
                    raise ScrapingException(f"Failed to scrape {url} after {max_retries} attempts")
        
        return None
    
    def _extract_text(self, html: str) -> str:
        """Extract clean text from HTML with better content prioritization"""
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header', 'iframe', 'noscript']):
            element.decompose()
        
        # Prioritize main content areas (common patterns for educational websites)
        main_content = None
        
        # Try to find main content containers
        content_selectors = [
            'main', 'article', 
            '.main-content', '.content', '.page-content',
            '#main-content', '#content', '#page-content',
            '.entry-content', '.post-content',
            'div[role="main"]'
        ]
        
        for selector in content_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        # If no main content found, use body but exclude common non-content areas
        if not main_content:
            main_content = soup.find('body')
            if main_content:
                # Remove common non-content sections
                for element in main_content.find_all(['nav', 'footer', 'header', 'aside']):
                    element.decompose()
        
        if main_content:
            text = main_content.get_text()
        else:
            text = soup.get_text()
        
        # Clean up text - remove excessive whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        # Remove common website noise
        noise_patterns = [
            'Cookie', 'Privacy Policy', 'Terms & Conditions',
            'Skip to content', 'Menu', 'Close menu'
        ]
        for pattern in noise_patterns:
            text = text.replace(pattern, '')
        
        return text.strip()
    
    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract all valid links from page with prioritization"""
        links = []
        
        # Prioritize main navigation and content links
        priority_selectors = [
            'nav a[href]',
            'main a[href]',
            'article a[href]',
            '.menu a[href]',
            '.navigation a[href]',
            '.content a[href]'
        ]
        
        # First, get priority links
        priority_links = set()
        for selector in priority_selectors:
            for link in soup.select(selector):
                href = link.get('href', '')
                if href:
                    full_url = urljoin(base_url, href)
                    if self._is_valid_url(full_url):
                        priority_links.add(full_url)
        
        # Then get all other links
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(base_url, href)
            
            if self._is_valid_url(full_url):
                links.append(full_url)
        
        # Combine and deduplicate (priority links first)
        all_links = list(priority_links) + [l for l in links if l not in priority_links]
        return list(set(all_links))  # Remove duplicates
    
    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid for scraping"""
        parsed = urlparse(url)
        
        # Must be from same domain
        if self.base_domain not in parsed.netloc:
            return False
        
        # Skip certain file types
        excluded_extensions = ['.pdf', '.jpg', '.jpeg', '.png', '.gif', '.zip', '.doc', '.docx', '.xls', '.xlsx', '.csv']
        if any(url.lower().endswith(ext) for ext in excluded_extensions):
            return False
        
        # Skip common non-content URLs
        excluded_paths = [
            '/wp-admin', '/wp-content', '/wp-includes',
            '/admin', '/login', '/logout', '/register',
            '/search', '/tag/', '/category/',
            '/feed', '/rss', '/sitemap',
            '/signature-programmes/enterprise-mini-mba-programme',  # 403 error
            '/admissions/re-enrol-online',  # 403 error
            '/about/inspection-reports',  # 403 error
            '/about/academic-results',  # 403 error
            '/terms-and-conditions',  # 403 error
            '#', 'javascript:', 'mailto:', 'tel:'
        ]
        
        url_lower = url.lower()
        if any(excluded in url_lower for excluded in excluded_paths):
            return False
        
        # Skip URLs with fragments only
        if parsed.path == '' and parsed.query == '' and parsed.fragment:
            return False
        
        return True
    
    def _prioritize_urls(self, urls: List[str]) -> List[str]:
        """Prioritize URLs based on importance for knowledge base"""
        priority_keywords = [
            'curriculum', 'academic', 'programme', 'program',
            'admission', 'enroll', 'apply',
            'about', 'learning', 'education',
            'facilities', 'campus',
            'fees', 'tuition'
        ]
        
        prioritized = []
        regular = []
        
        for url in urls:
            url_lower = url.lower()
            if any(keyword in url_lower for keyword in priority_keywords):
                prioritized.append(url)
            else:
                regular.append(url)
        
        # Return prioritized URLs first, then regular ones
        return prioritized + regular
    
    def _categorize_url(self, url: str) -> str:
        """Categorize URL based on path - enhanced for Sunmarke website"""
        url_lower = url.lower()
        
        # Admissions
        if any(keyword in url_lower for keyword in ['admission', 'enroll', 'apply', 'application']):
            return 'admissions'
        
        # Curriculum & Academics
        elif any(keyword in url_lower for keyword in ['curriculum', 'academic', 'programme', 'program', 'subject', 'learning']):
            return 'curriculum'
        
        # Fees & Financial
        elif any(keyword in url_lower for keyword in ['fee', 'tuition', 'payment', 'cost', 'pricing']):
            return 'fees'
        
        # Facilities
        elif any(keyword in url_lower for keyword in ['facilit', 'campus', 'building', 'infrastructure', 'sport', 'library', 'lab']):
            return 'facilities'
        
        # About & General Info
        elif any(keyword in url_lower for keyword in ['about', 'history', 'mission', 'vision', 'values', 'philosophy']):
            return 'about'
        
        # Student Life
        elif any(keyword in url_lower for keyword in ['student', 'life', 'activity', 'event', 'club', 'society']):
            return 'student_life'
        
        # News & Updates
        elif any(keyword in url_lower for keyword in ['news', 'blog', 'update', 'announcement', 'event']):
            return 'news'
        
        # Contact
        elif any(keyword in url_lower for keyword in ['contact', 'location', 'address', 'phone', 'email']):
            return 'contact'
        
        else:
            return 'general'
