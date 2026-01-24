# ==================== app/services/scraper/json_processor.py ====================
"""
Utility to process JSON files containing scraped website content
and extract clean text from markdown for RAG ingestion
"""
import json
import re
import logging
from typing import Dict, List, Optional
from pathlib import Path

logger = logging.getLogger("voice_agent.json_processor")


class JsonContentProcessor:
    """Process JSON files with scraped content and extract clean text"""
    
    @staticmethod
    def load_json(file_path: str) -> Dict:
        """Load JSON from file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load JSON file {file_path}: {e}")
            raise
    
    @staticmethod
    def extract_markdown(json_data: Dict) -> str:
        """Extract markdown content from JSON structure"""
        try:
            # Try different possible structures
            if 'data' in json_data and 'markdown' in json_data['data']:
                return json_data['data']['markdown']
            elif 'markdown' in json_data:
                return json_data['markdown']
            elif 'content' in json_data:
                return json_data['content']
            else:
                logger.warning("No markdown field found in JSON. Trying to extract from text fields...")
                # Try to find any text content
                for key in ['text', 'html', 'body', 'content']:
                    if key in json_data:
                        return str(json_data[key])
                raise ValueError("No markdown or text content found in JSON")
        except Exception as e:
            logger.error(f"Failed to extract markdown: {e}")
            raise
    
    @staticmethod
    def extract_metadata(json_data: Dict) -> Dict:
        """Extract metadata from JSON"""
        metadata = {}
        
        # Extract from metadata field
        if 'metadata' in json_data:
            meta = json_data['metadata']
            metadata['url'] = meta.get('url') or meta.get('sourceURL') or meta.get('tec-api-origin', '')
            metadata['title'] = meta.get('title') or meta.get('ogTitle') or meta.get('og:title', '')
            metadata['description'] = meta.get('description') or meta.get('ogDescription') or meta.get('og:description', '')
        
        # Fallback to top-level fields
        if not metadata.get('url'):
            metadata['url'] = json_data.get('url') or json_data.get('sourceURL', '')
        if not metadata.get('title'):
            metadata['title'] = json_data.get('title', 'Untitled')
        
        return metadata
    
    @staticmethod
    def clean_markdown(markdown: str) -> str:
        """
        Clean markdown content to extract only meaningful text.
        Removes images, links, navigation, and other noise.
        """
        if not markdown:
            return ""
        
        # Remove image references (markdown and HTML)
        markdown = re.sub(r'!\[.*?\]\([^\)]+\)', '', markdown)  # Markdown images
        markdown = re.sub(r'<img[^>]*>', '', markdown)  # HTML images
        markdown = re.sub(r'!\[.*?\]\(<Base64-Image-Removed>\)', '', markdown)  # Base64 images
        
        # Remove markdown links but keep the text
        markdown = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', markdown)  # [text](url) -> text
        
        # Remove HTML tags but keep content
        markdown = re.sub(r'<[^>]+>', '', markdown)
        
        # Remove navigation/menu items (lines starting with - [)
        lines = markdown.split('\n')
        cleaned_lines = []
        skip_next = False
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # Skip navigation links
            if re.match(r'^- \[.*?\]\(https?://', line):
                continue
            
            # Skip standalone links
            if re.match(r'^https?://', line):
                continue
            
            # Skip social media share buttons
            if any(keyword in line.lower() for keyword in ['facebook', 'twitter', 'pinterest', 'share']):
                continue
            
            # Skip empty lines and separators
            if not line or line in ['-', '|', '❮', '❯', '<', '>']:
                continue
            
            # Skip pagination
            if re.match(r'^\d+$', line) or re.match(r'^\[\d+\]', line):
                continue
            
            # Keep meaningful content
            if len(line) > 3:  # Minimum meaningful line length
                cleaned_lines.append(line)
        
        # Join and clean up
        text = ' '.join(cleaned_lines)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common noise patterns
        noise_patterns = [
            'Base64-Image-Removed',
            'Posted:',
            'YouTube player',
            'left arrow',
            'right arrow',
            'Facebook',
            'Twitter',
            'Pinterest',
            'VLE Login',
            'Apply',
            'Visit',
            'Enquire',
        ]
        
        for pattern in noise_patterns:
            text = text.replace(pattern, '')
        
        # Final cleanup
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def split_into_sections(markdown: str) -> List[Dict[str, str]]:
        """
        Split markdown into logical sections based on headers.
        Returns list of sections with their content.
        """
        sections = []
        current_section = {'title': 'Introduction', 'content': ''}
        
        lines = markdown.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Detect headers (markdown headers)
            if line.startswith('#'):
                # Save previous section if it has content
                if current_section['content'].strip():
                    sections.append(current_section)
                
                # Start new section
                header_level = len(line) - len(line.lstrip('#'))
                title = line.lstrip('#').strip()
                current_section = {'title': title, 'content': ''}
            
            # Detect bold text as potential section headers
            elif line.startswith('###') or line.startswith('**'):
                if current_section['content'].strip() and len(current_section['content']) > 100:
                    sections.append(current_section)
                
                title = re.sub(r'[*#]', '', line).strip()
                current_section = {'title': title, 'content': ''}
            
            else:
                # Add to current section
                if line and len(line) > 10:  # Skip very short lines
                    current_section['content'] += ' ' + line
        
        # Add final section
        if current_section['content'].strip():
            sections.append(current_section)
        
        return sections
    
    @classmethod
    def process_json_file(cls, file_path: str) -> Dict:
        """
        Process a JSON file and return structured content.
        Returns dict with 'text', 'metadata', and 'sections'
        """
        logger.info(f"Processing JSON file: {file_path}")
        
        # Load JSON
        json_data = cls.load_json(file_path)
        
        # Extract markdown
        markdown = cls.extract_markdown(json_data)
        logger.info(f"Extracted {len(markdown)} characters of markdown")
        
        # Clean markdown
        clean_text = cls.clean_markdown(markdown)
        logger.info(f"Cleaned to {len(clean_text)} characters of text")
        
        # Extract metadata
        metadata = cls.extract_metadata(json_data)
        
        # Split into sections (optional, for better organization)
        sections = cls.split_into_sections(markdown)
        
        return {
            'text': clean_text,
            'metadata': metadata,
            'sections': sections,
            'original_length': len(markdown),
            'cleaned_length': len(clean_text)
        }
    
    @classmethod
    def process_json_content(cls, json_content: Dict) -> Dict:
        """
        Process JSON content directly (from API request).
        Returns dict with 'text', 'metadata', and 'sections'
        """
        logger.info("Processing JSON content from API")
        
        # Extract markdown
        markdown = cls.extract_markdown(json_content)
        logger.info(f"Extracted {len(markdown)} characters of markdown")
        
        # Clean markdown
        clean_text = cls.clean_markdown(markdown)
        logger.info(f"Cleaned to {len(clean_text)} characters of text")
        
        # Extract metadata
        metadata = cls.extract_metadata(json_content)
        
        # Split into sections
        sections = cls.split_into_sections(markdown)
        
        return {
            'text': clean_text,
            'metadata': metadata,
            'sections': sections,
            'original_length': len(markdown),
            'cleaned_length': len(clean_text)
        }
