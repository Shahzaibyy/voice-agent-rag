# Streamlit Frontend UI Guide

## Overview

A clean and simple Streamlit UI has been integrated into your backend container. Both FastAPI and Streamlit run in the same Docker container on separate ports.

## 🚀 Quick Start

### 1. Build and Run

```bash
docker-compose up backend --build
```

### 2. Access the Services

- **Streamlit UI**: http://localhost:8501
- **FastAPI API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

## 📋 Features

### Tab 1: Chat & Voice Query
- **Text Input**: Type your questions directly
- **Audio File Upload**: Upload audio files (WAV, MP3, M4A, WebM, OGG, FLAC)
- **Voice Recording**: (Note: Requires additional setup for browser recording)
- **Query History**: View your last 5 queries
- **Response Display**: Shows AI response with metadata (response time, chunks retrieved)

### Tab 2: Web Scraping
- **URL Input**: Enter website URL to scrape
- **Max Pages**: Configure how many pages to crawl (1-200)
- **Start Scraping**: Trigger background scraping task
- **Status Check**: Monitor indexing progress and chunk count

### Tab 3: API Documentation
- Complete API endpoint documentation
- Request/response examples
- Links to interactive API docs

### Sidebar
- **API Health Check**: Verify backend services are running
- **Service Status**: View status of all services (DeepSeek, AssemblyAI, Chroma)
- **Vector Store Status**: Check indexed chunks count

## 🎤 Voice/Audio Support

The UI supports audio input in two ways:

1. **Audio File Upload**: 
   - Upload WAV, MP3, M4A, WebM, OGG, or FLAC files
   - Files are converted to base64 and sent to the API
   - Audio is transcribed using AssemblyAI before querying

2. **Voice Recording** (Future):
   - Browser-based recording requires additional JavaScript setup
   - Currently, use audio file upload as an alternative

## 🔧 Configuration

### Environment Variables

The Streamlit app uses:
- `API_BASE_URL`: Backend API URL (default: `http://localhost:8000/api/v1`)

Set in `docker-compose.yml` or `.env` file.

### Ports

- **8000**: FastAPI backend
- **8501**: Streamlit frontend

Both are exposed in `docker-compose.yml`.

## 📁 File Structure

```
backend/
├── streamlit_app.py          # Main Streamlit UI
├── start.sh                   # Script to run both services
├── .streamlit/
│   └── config.toml           # Streamlit configuration
└── requirements.txt           # Includes streamlit and requests
```

## 🐳 Docker Setup

The Dockerfile:
- Exposes ports 8000 and 8501
- Uses `start.sh` to run both services
- Includes Streamlit config

The `start.sh` script:
- Starts FastAPI on port 8000
- Starts Streamlit on port 8501
- Handles graceful shutdown

## 💡 Usage Examples

### Text Query
1. Go to "Chat & Voice Query" tab
2. Select "Text Input"
3. Type your question
4. Click "Submit Query"
5. View response

### Audio Query
1. Go to "Chat & Voice Query" tab
2. Select "Audio File Upload"
3. Upload an audio file
4. Click "Submit Query"
5. View transcribed query and response

### Web Scraping
1. Go to "Web Scraping" tab
2. Enter website URL
3. Set max pages
4. Click "Start Scraping"
5. Use "Check Status" to monitor progress

## 🎨 UI Features

- **Clean Design**: Modern, responsive layout
- **Color-coded Messages**: Success (green), Error (red), Info (blue)
- **Real-time Status**: Live API health and service status
- **Query History**: Track your previous queries
- **Metrics Display**: Response times, chunk counts, etc.

## 🔍 Troubleshooting

### Streamlit not loading
- Check if port 8501 is available
- Verify Docker container is running: `docker-compose ps`
- Check logs: `docker-compose logs backend`

### API connection errors
- Verify FastAPI is running on port 8000
- Check API health in sidebar
- Ensure `API_BASE_URL` is correct

### Audio transcription fails
- Verify `ASSEMBLYAI_API_KEY` is set
- Check audio file format is supported
- Ensure audio file is not corrupted

## 📝 Best Practices

1. **Always check API health** before making queries
2. **Monitor scraping status** after starting a scrape task
3. **Use query history** to review previous interactions
4. **Check service status** in sidebar for debugging

## 🚀 Next Steps

- Add browser-based voice recording
- Implement real-time status updates for scraping
- Add export functionality for query history
- Implement user authentication (if needed)
