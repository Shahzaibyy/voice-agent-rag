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
        "gemini": bool(settings.GEMINI_API_KEY),
        "deepseek": bool(settings.DEEPSEEK_API_KEY),
        "kimi": bool(settings.KIMI_API_KEY),
        "vector_store": True,  # Check if we can connect
    }
    
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        services=services
    )
