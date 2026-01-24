#!/usr/bin/env python3
"""
Script to scrape Sunmarke School website and ingest into knowledge base
Usage: python scripts/scrape_website.py
"""
import asyncio
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.scraper.sunmarke_scraper import SunmarkeScraper
from app.services.rag.chunker import TextChunker
from app.services.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.services.vectorstore.chroma_store import ChromaVectorStore
from app.config.settings import Settings

async def main():
    """Main scraping and ingestion function"""
    print("🚀 Starting Sunmarke School website scraping...")
    
    # Initialize settings
    settings = Settings()
    
    # Initialize services
    scraper = SunmarkeScraper()
    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        overlap=settings.CHUNK_OVERLAP
    )
    embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
    vector_store = ChromaVectorStore(settings)
    
    # Target URL
    url = "https://www.sunmarke.com/"
    max_pages = 50  # Adjust as needed
    
    try:
        # Step 1: Clear existing data
        print("📦 Clearing existing vector store...")
        await vector_store.clear()
        print("✅ Vector store cleared")
        
        # Step 2: Scrape website
        print(f"🌐 Scraping {url} (max {max_pages} pages)...")
        pages = await scraper.scrape(url, max_pages)
        print(f"✅ Scraped {len(pages)} pages")
        
        # Step 3: Process and chunk pages
        print("📝 Processing and chunking pages...")
        all_chunks = []
        for i, page in enumerate(pages, 1):
            print(f"  Processing page {i}/{len(pages)}: {page['title'][:50]}...")
            chunks = chunker.chunk_text(
                page['text'],
                metadata={
                    'url': page['url'],
                    'title': page['title'],
                    'section': page['section']
                }
            )
            all_chunks.extend(chunks)
        
        print(f"✅ Created {len(all_chunks)} chunks")
        
        # Step 4: Generate embeddings and store
        print("🔢 Generating embeddings...")
        texts = [chunk['text'] for chunk in all_chunks]
        metadatas = [chunk['metadata'] for chunk in all_chunks]
        
        embeddings = await embedding_service.embed_texts(texts)
        print(f"✅ Generated {len(embeddings)} embeddings")
        
        print("💾 Storing in vector database...")
        await vector_store.add_texts(texts, embeddings, metadatas)
        print(f"✅ Successfully indexed {len(all_chunks)} chunks")
        
        # Step 5: Summary
        print("\n" + "="*60)
        print("📊 Scraping Summary")
        print("="*60)
        print(f"Pages scraped: {len(pages)}")
        print(f"Chunks created: {len(all_chunks)}")
        print(f"Indexed chunks: {await vector_store.count()}")
        
        # Show sections breakdown
        sections = {}
        for page in pages:
            section = page['section']
            sections[section] = sections.get(section, 0) + 1
        
        print("\n📂 Sections:")
        for section, count in sorted(sections.items()):
            print(f"  - {section}: {count} pages")
        
        print("\n✅ Scraping and ingestion complete!")
        print("🎉 Knowledge base is ready for queries!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
