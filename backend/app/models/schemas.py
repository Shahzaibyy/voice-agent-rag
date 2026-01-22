# ==================== app/models/schemas.py ====================
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    audio_data: Optional[str] = None  # Base64 encoded audio
    
    @validator('query')
    def validate_query(cls, v):
        if not v.strip():
            raise ValueError("Query cannot be empty")
        return v.strip()

class LLMResponse(BaseModel):
    model: str
    text: str
    audio_url: Optional[str] = None
    response_time: float
    success: bool = True
    error: Optional[str] = None

class QueryResponse(BaseModel):
    query: str
    transcribed_query: Optional[str] = None
    responses: List[LLMResponse]
    retrieved_chunks: int
    total_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    services: dict

class ScrapingRequest(BaseModel):
    url: str = Field(..., regex=r'^https?://')
    max_pages: int = Field(default=50, ge=1, le=200)

class ScrapingResponse(BaseModel):
    success: bool
    pages_scraped: int
    chunks_created: int
    message: str
