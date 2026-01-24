# Render Deployment Guide

This guide explains how to deploy the Voice Agent RAG backend to Render.

## Prerequisites

- Render account (free tier is sufficient)
- API keys for:
  - DeepSeek (required)
  - AssemblyAI (required)
  - Chroma Cloud (required)

## Deployment Steps

### 1. Push Code to GitHub

Make sure your code is pushed to a GitHub repository.

### 2. Create New Web Service on Render

1. Go to [Render Dashboard](https://dashboard.render.com)
2. Click "New +" → "Web Service"
3. Connect your GitHub repository
4. Configure the service:
   - **Name**: `voice-agent-rag-backend`
   - **Environment**: `Docker`
   - **Region**: Choose closest to you
   - **Branch**: `main` (or your default branch)
   - **Root Directory**: Leave empty (Dockerfile is in root)
   - **Dockerfile Path**: `./Dockerfile`
   - **Docker Context**: `.` (root directory)

### 3. Set Environment Variables

In the Render dashboard, add these environment variables:

**Required:**
```
DEEPSEEK_API_KEY=sk-your-deepseek-key-here
ASSEMBLYAI_API_KEY=your-assemblyai-key-here
CHROMA_API_KEY=ck-your-chroma-key-here
CHROMA_TENANT=your-chroma-tenant-here
CHROMA_DATABASE=your-chroma-database-here
```

**Optional (with defaults):**
```
APP_NAME=Voice Agent RAG
VERSION=1.0.0
DEBUG=False
CHUNK_SIZE=512
CHUNK_OVERLAP=128
TOP_K_RESULTS=5
MAX_TOKENS=1024
TEMPERATURE=0.7
REQUEST_TIMEOUT=30
ALLOWED_ORIGINS=["*"]  # For production, set specific origins
RATE_LIMIT_PER_MINUTE=10
```

**Note:** Render automatically sets the `PORT` environment variable. The Dockerfile uses this.

### 4. Deploy

Click "Create Web Service" and Render will:
1. Build the Docker image
2. Install dependencies
3. Start the application

### 5. Verify Deployment

Once deployed, you can access:
- API: `https://your-service-name.onrender.com`
- Health Check: `https://your-service-name.onrender.com/api/v1/health/`
- API Docs: `https://your-service-name.onrender.com/docs`

## Important Notes

### No Database Required
This project uses **Chroma Cloud** for vector storage, so you don't need to set up a PostgreSQL or MongoDB database on Render.

### Free Tier Limitations
- Services spin down after 15 minutes of inactivity
- First request after spin-down may take 30-60 seconds
- 750 hours/month free (enough for always-on if you upgrade)

### Environment Variables
- Never commit API keys to Git
- Use Render's environment variables section
- All sensitive keys should be set in Render dashboard

### CORS Configuration
For production, update `ALLOWED_ORIGINS` to your frontend domain:
```
ALLOWED_ORIGINS=["https://your-frontend-domain.com"]
```

## Troubleshooting

### Build Fails
- Check that `Dockerfile` is in the root directory
- Verify `backend/requirements.txt` exists
- Check build logs in Render dashboard

### Service Won't Start
- Verify all required environment variables are set
- Check application logs in Render dashboard
- Ensure PORT environment variable is not manually set (Render sets it automatically)

### Health Check Fails
- Verify API keys are correct
- Check Chroma Cloud credentials
- Review logs for connection errors

## Cost Optimization

For a demo/showcase project:
- Use Render free tier
- Use Chroma Cloud free tier (if available)
- Consider using local ChromaDB if Chroma Cloud has costs
- Monitor usage in Render dashboard
