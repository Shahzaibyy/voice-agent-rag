# ==================== app/api/v1/endpoints/health.py ====================
from fastapi import APIRouter, Depends
from app.models.schemas import HealthResponse
from app.config.settings import Settings, get_settings
from datetime import datetime

router = APIRouter()

@router.get("/", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)):
    """Health check endpoint"""
    
    services = {
        "deepseek": bool(settings.DEEPSEEK_API_KEY),
        "assemblyai": bool(settings.ASSEMBLYAI_API_KEY),
        "chroma_cloud": settings.use_chroma_cloud,
        "vector_store": True,
    }
    
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        services=services
    )
