#!/usr/bin/env python3
"""
Script to ingest JSON file (scraped website content) into the RAG knowledge base.
Usage: python scripts/ingest_json.py <path_to_json_file>
"""
import asyncio
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.scraper.json_processor import JsonContentProcessor
from app.services.rag.chunker import TextChunker
from app.services.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.services.vectorstore.chroma_store import ChromaVectorStore
from app.config.settings import Settings

async def main():
    """Main ingestion function"""
    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest_json.py <path_to_json_file>")
        print("Example: python scripts/ingest_json.py www.sunmarke.com_.2026-01-23T16_40_23.396Z.json")
        sys.exit(1)
    
    json_file = sys.argv[1]
    
    if not os.path.exists(json_file):
        print(f"Error: File not found: {json_file}")
        sys.exit(1)
    
    print(f"🚀 Starting JSON ingestion from {json_file}...")
    
    # Initialize settings
    settings = Settings()
    
    # Initialize services
    processor = JsonContentProcessor()
    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        overlap=settings.CHUNK_OVERLAP
    )
    embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
    vector_store = ChromaVectorStore(settings)
    
    try:
        # Step 1: Process JSON file
        print("📄 Processing JSON file...")
        processed = processor.process_json_file(json_file)
        print(f"✅ Extracted {processed['cleaned_length']} characters of clean text")
        print(f"   Original: {processed['original_length']} chars")
        print(f"   Sections: {len(processed['sections'])}")
        
        # Step 2: Clear existing data (optional - comment out if you want to append)
        print("\n📦 Clearing existing vector store...")
        await vector_store.clear()
        print("✅ Vector store cleared")
        
        # Step 3: Chunk the text
        print("\n📝 Chunking text...")
        metadata = processed['metadata']
        chunks = chunker.chunk_text(
            processed['text'],
            metadata={
                'url': metadata.get('url', ''),
                'title': metadata.get('title', 'Untitled'),
                'section': 'json_ingestion',
                'source': 'json_file'
            }
        )
        print(f"✅ Created {len(chunks)} chunks")
        
        # Step 4: Generate embeddings and store
        print("\n🔢 Generating embeddings...")
        texts = [chunk['text'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        embeddings = await embedding_service.embed_texts(texts)
        print(f"✅ Generated {len(embeddings)} embeddings")
        
        print("\n💾 Storing in vector database...")
        await vector_store.add_texts(texts, embeddings, metadatas)
        print(f"✅ Successfully indexed {len(chunks)} chunks")
        
        # Step 5: Summary
        print("\n" + "="*60)
        print("📊 Ingestion Summary")
        print("="*60)
        print(f"Source: {json_file}")
        print(f"URL: {metadata.get('url', 'N/A')}")
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Text length: {processed['cleaned_length']} characters")
        print(f"Chunks created: {len(chunks)}")
        print(f"Indexed chunks: {vector_store.count()}")
        print(f"Sections: {len(processed['sections'])}")
        
        print("\n✅ JSON ingestion complete!")
        print("🎉 Knowledge base is ready for queries!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
