# ==================== app/api/v1/router.py ====================
from fastapi import APIRouter
from app.api.v1.endpoints import health, query, scrape

api_router = APIRouter()

api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(query.router, prefix="/query", tags=["query"])
api_router.include_router(scrape.router, prefix="/scrape", tags=["scrape"])
