# 🎙️ Voice Agent RAG System

<div align="center">

**An intelligent, voice-enabled Retrieval-Augmented Generation (RAG) system with multi-LLM support, real-time speech processing, and optimized performance.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Configuration](#-configuration)
- [API Documentation](#-api-documentation)
- [Performance Optimizations](#-performance-optimizations)
- [Deployment](#-deployment)
- [Project Structure](#-project-structure)
- [Contributing](#-contributing)

---

## 🎯 Overview

The **Voice Agent RAG System** is a production-ready, enterprise-grade application that combines:

- **🎤 Voice Interface**: Real-time speech-to-text and text-to-speech capabilities
- **🧠 RAG Pipeline**: Intelligent document retrieval and context-aware responses
- **🤖 Multi-LLM Support**: Seamless integration with OpenAI, Google Gemini, DeepSeek, Kimi, and Ollama
- **⚡ Performance Optimized**: Client-side rate limiting, context truncation, and efficient token management
- **🐳 Docker Ready**: Complete containerization for easy deployment

This system is designed to answer questions from a knowledge base using natural language queries, with full voice interaction support for a conversational experience.

---

## ✨ Key Features

### 🎙️ Voice Capabilities
- **Speech-to-Text (STT)**: Convert audio input to text using AssemblyAI
- **Text-to-Speech (TTS)**: Generate natural-sounding voice responses
- **Base64 Audio Support**: Seamless audio data handling via API
- **Streamlit UI**: Interactive web interface with live voice recording

### 🧠 Intelligent RAG Pipeline
- **Semantic Search**: Vector-based similarity search using ChromaDB
- **Context-Aware Responses**: Retrieves relevant document chunks for accurate answers
- **Smart Chunking**: Overlapping text chunks with configurable size and overlap
- **Embedding Generation**: Sentence transformers for high-quality embeddings

### 🤖 Multi-LLM Support
- **OpenAI**: GPT-4o mini, GPT-4, GPT-3.5-turbo
- **Google Gemini**: Gemini Pro and variants
- **DeepSeek**: DeepSeek Chat models
- **Kimi**: Moonshot models
- **Ollama**: Local LLM support (Mistral, Llama, etc.)

### ⚡ Performance & Reliability
- **Client-Side Rate Limiting**: Token bucket algorithm prevents API rate limit errors
- **Context Truncation**: Intelligent token management to minimize costs
- **Exponential Backoff**: Automatic retry logic for transient failures
- **Error Handling**: Comprehensive error messages with appropriate HTTP status codes
- **Health Checks**: Built-in health monitoring endpoints

### 🔧 Developer Experience
- **FastAPI**: Modern, fast, async API framework with automatic OpenAPI docs
- **Type Safety**: Full Pydantic validation and type hints
- **Modular Architecture**: Clean separation of concerns
- **Comprehensive Logging**: Detailed logging for debugging and monitoring
- **Docker Compose**: One-command setup and deployment

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Client (Streamlit/Browser)                │
│                  ┌──────────────┐                            │
│                  │ Voice Input  │                            │
│                  └──────┬───────┘                            │
└─────────────────────────┼────────────────────────────────────┘
                          │
┌─────────────────────────▼────────────────────────────────────┐
│                    FastAPI Backend                             │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  API Endpoints                                          │  │
│  │  • /api/v1/query/    (Query Processing)                │  │
│  │  • /api/v1/scrape/   (Web Scraping)                   │  │
│  │  • /api/v1/health/   (Health Check)                  │  │
│  └────────────────────────────────────────────────────────┘  │
│                          │                                    │
│  ┌────────────────────────┼────────────────────────────────┐  │
│  │  Speech Services       │  RAG Pipeline                 │  │
│  │  • STT (AssemblyAI)    │  • Retriever                  │  │
│  │  • TTS (AssemblyAI)    │  • Chunker                    │  │
│  └────────────────────────┼────────────────────────────────┘  │
│                           │                                    │
│  ┌────────────────────────▼────────────────────────────────┐  │
│  │  LLM Factory (Multi-Provider Support)                   │  │
│  │  • OpenAI Client                                        │  │
│  │  • Gemini Client                                        │  │
│  │  • DeepSeek Client                                      │  │
│  │  • Ollama Client (Local)                                │  │
│  └─────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼─────────────────────────────────────┐
│              Vector Store (ChromaDB)                          │
│  • Persistent Storage                                          │
│  • Semantic Search                                            │
│  • Embedding Storage                                          │
└───────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

### Backend
- **FastAPI** 0.109.0 - Modern async web framework
- **Uvicorn** - ASGI server
- **Pydantic** 2.9.0+ - Data validation and settings
- **ChromaDB** 0.4.22 - Vector database
- **Sentence Transformers** 2.3.1 - Embedding generation

### LLM Integration
- **OpenAI** - GPT models
- **Google Gemini** - Gemini Pro
- **DeepSeek** - DeepSeek Chat
- **Kimi** - Moonshot models
- **Ollama** 0.1.0+ - Local LLM support

### Speech Processing
- **AssemblyAI** 0.28.0 - STT and TTS services

### Frontend
- **Streamlit** 1.28.1 - Interactive web UI

### Infrastructure
- **Docker** & **Docker Compose** - Containerization
- **uv** - Fast Python package manager

---

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose installed
- Python 3.11+ (for local development)
- API keys (see Configuration section)

### 1. Clone the Repository

```bash
git clone <repository-url>
cd voice-agent-rag
```

### 2. Configure Environment Variables

Create `backend/.env` file:

```bash
# LLM Configuration
LLM_PROVIDER=ollama  # Options: openai, gemini, deepseek, kimi, ollama
LLM_MODEL=mistral    # Model name (e.g., gpt-4o-mini, mistral, gemini-pro)

# API Keys (required based on LLM_PROVIDER)
OPENAI_API_KEY=your_openai_key_here
GEMINI_API_KEY=your_gemini_key_here
DEEPSEEK_API_KEY=your_deepseek_key_here
KIMI_API_KEY=your_kimi_key_here

# Speech Services (Required)
ASSEMBLYAI_API_KEY=your_assemblyai_key_here

# Vector Store (Optional - uses local storage by default)
CHROMA_PERSIST_DIR=/app/data/vectorstore
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# RAG Configuration (Optimized defaults)
TOP_K_RESULTS=3
MAX_CONTEXT_TOKENS=1200
MAX_CHUNK_LENGTH=400
CHUNK_SIZE=512
CHUNK_OVERLAP=128

# Rate Limiting
RATE_LIMIT_PER_MINUTE=50
MIN_DELAY_BETWEEN_REQUESTS=0.05
```

### 3. Start Ollama (if using local LLM)

```bash
# Start Ollama container
docker run -d \
  -v ollama_storage:/root/.ollama \
  -p 11434:11434 \
  --name ollama \
  ollama/ollama

# Pull a model (e.g., Mistral)
docker exec -it ollama ollama pull mistral
```

### 4. Start the Application

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f backend
```

### 5. Access the Application

- **API Documentation**: http://localhost:8000/docs
- **Streamlit UI**: http://localhost:8501
- **Health Check**: http://localhost:8000/api/v1/health/

---

## ⚙️ Configuration

### LLM Provider Selection

The system automatically selects the LLM provider based on available API keys. You can explicitly set it:

```bash
LLM_PROVIDER=openai  # Force OpenAI
LLM_MODEL=gpt-4o-mini
```

### Supported Models

| Provider | Default Model | Alternative Models |
|----------|--------------|-------------------|
| OpenAI | `gpt-4o-mini` | `gpt-4`, `gpt-3.5-turbo` |
| Gemini | `gemini-pro` | `gemini-pro-vision` |
| DeepSeek | `deepseek-chat` | `deepseek-coder` |
| Kimi | `moonshot-v1-8k` | `moonshot-v1-32k` |
| Ollama | `mistral` | `llama2`, `neural-chat` |

### RAG Configuration

Optimize for your use case:

```bash
# More context (higher cost, better accuracy)
TOP_K_RESULTS=5
MAX_CONTEXT_TOKENS=2000

# Less context (lower cost, faster)
TOP_K_RESULTS=3
MAX_CONTEXT_TOKENS=1200
```

### Rate Limiting

Configure based on your API tier:

```bash
# Tier 1 (60 RPM limit)
RATE_LIMIT_PER_MINUTE=50

# Tier 2 (500 RPM limit)
RATE_LIMIT_PER_MINUTE=400

# Tier 3 (5000 RPM limit)
RATE_LIMIT_PER_MINUTE=4000
```

---

## 📚 API Documentation

### Query Endpoint

Process a query through the RAG pipeline with optional voice support.

**POST** `/api/v1/query/`

**Request Body:**
```json
{
  "query": "What curriculum does Sunmarke School follow?",
  "audio_data": "data:audio/wav;base64,..."  // Optional
}
```

**Response:**
```json
{
  "query": "What curriculum does Sunmarke School follow?",
  "responses": [
    {
      "success": true,
      "text": "Sunmarke School follows the British curriculum...",
      "audio_url": "data:audio/mpeg;base64,...",
      "model": "gpt-4o-mini",
      "provider": "openai"
    }
  ],
  "transcribed_query": null,
  "context_used": 3,
  "processing_time": 1.23
}
```

### Scrape Endpoint

Scrape and ingest website content into the knowledge base.

**POST** `/api/v1/scrape/`

**Request Body:**
```json
{
  "url": "https://example.com",
  "max_pages": 10
}
```

### Health Check

**GET** `/api/v1/health/`

Returns system health status.

---

## 🚀 Performance Optimizations

### 1. Context Truncation
- Intelligent token management prevents exceeding LLM limits
- Configurable `MAX_CONTEXT_TOKENS` and `MAX_CHUNK_LENGTH`
- Automatic chunk truncation when needed

### 2. Client-Side Rate Limiting
- Token bucket algorithm prevents API rate limit errors
- Configurable requests per minute
- Minimum delay between requests prevents bursts

### 3. Efficient Embeddings
- Sentence transformers for fast, accurate embeddings
- Cached embeddings in vector store
- Optimized chunk size and overlap

### 4. Smart Retrieval
- Top-K retrieval (default: 3) minimizes context size
- Semantic similarity search for relevant chunks
- Overlapping chunks preserve context

---

## 🐳 Deployment

### Docker Compose (Recommended)

```bash
docker-compose up -d
```

### Production Deployment

1. **Update environment variables** in `docker-compose.yml`
2. **Configure reverse proxy** (Nginx/Traefik)
3. **Set up SSL certificates**
4. **Configure persistent volumes** for vector store
5. **Set up monitoring** (Prometheus/Grafana)

### Render.com Deployment

See `RENDER_DEPLOYMENT.md` for detailed instructions.

---

## 📁 Project Structure

```
voice-agent-rag/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   │       └── endpoints/
│   │   │           ├── query.py      # Query processing
│   │   │           ├── scrape.py    # Web scraping
│   │   │           └── health.py    # Health checks
│   │   ├── config/
│   │   │   └── settings.py          # Configuration management
│   │   ├── core/
│   │   │   ├── dependencies.py     # FastAPI dependencies
│   │   │   ├── exceptions.py       # Custom exceptions
│   │   │   └── logging.py          # Logging setup
│   │   ├── models/
│   │   │   ├── enums.py            # Enumerations
│   │   │   └── schemas.py          # Pydantic models
│   │   ├── services/
│   │   │   ├── embeddings/         # Embedding services
│   │   │   ├── llm/                # LLM clients
│   │   │   ├── rag/                # RAG pipeline
│   │   │   ├── scraper/            # Web scraping
│   │   │   ├── speech/             # STT/TTS services
│   │   │   └── vectorstore/        # Vector database
│   │   ├── utils/                  # Utility functions
│   │   └── main.py                 # FastAPI application
│   ├── scripts/
│   │   ├── ingest_json.py          # JSON ingestion
│   │   └── scrape_website.py       # Website scraping
│   ├── Dockerfile
│   ├── project.toml                # Dependencies (uv)
│   └── streamlit_app.py            # Streamlit UI
├── data/
│   ├── raw/                        # Raw scraped data
│   ├── processed/                  # Processed data
│   └── vectorstore/                # ChromaDB storage
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## 🎯 Use Cases

- **Educational Institutions**: Answer questions about curriculum, admissions, programs
- **Customer Support**: Automated Q&A from knowledge base
- **Documentation Systems**: Intelligent search and retrieval
- **Research Assistants**: Query research papers and documents
- **Voice Assistants**: Conversational interfaces with voice I/O

---

## 🔒 Security Considerations

- **API Keys**: Store in `.env` files (never commit to git)
- **CORS**: Configured for specific origins
- **Input Validation**: Pydantic models validate all inputs
- **Rate Limiting**: Prevents abuse and API exhaustion
- **Error Handling**: No sensitive data in error messages

---

## 🧪 Testing

```bash
# Run tests (when implemented)
docker-compose exec backend pytest

# Test query endpoint
curl -X POST http://localhost:8000/api/v1/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "Hello, how are you?"}'
```

---

## 📊 Monitoring & Logging

- **Structured Logging**: JSON-formatted logs for easy parsing
- **Health Checks**: Built-in health monitoring endpoint
- **Error Tracking**: Comprehensive error logging with context
- **Performance Metrics**: Processing time tracking

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **FastAPI** - Modern web framework
- **ChromaDB** - Vector database
- **AssemblyAI** - Speech processing
- **Sentence Transformers** - Embedding models
- **OpenAI, Google, DeepSeek, Kimi, Ollama** - LLM providers

---

## 📧 Contact & Support

For questions, issues, or contributions, please open an issue on GitHub.

---

<div align="center">

**Built with ❤️ using FastAPI, RAG, and modern AI technologies**

⭐ Star this repo if you find it useful!

</div>
