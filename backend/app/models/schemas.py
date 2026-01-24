# ==================== app/models/schemas.py ====================
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
from datetime import datetime

class QueryRequest(BaseModel):
    query: str = Field(default="", min_length=0, max_length=500)
    audio_data: Optional[str] = None  # Base64 encoded audio
    
    @field_validator('query')
    @classmethod
    def validate_query(cls, v):
        return v.strip() if v else ""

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
    url: str = Field(..., pattern=r'^https?://')
    max_pages: int = Field(default=50, ge=1, le=200)

class ScrapingResponse(BaseModel):
    success: bool
    pages_scraped: int
    chunks_created: int
    message: str

class JsonIngestionRequest(BaseModel):
    """Request model for JSON file ingestion"""
    file_path: Optional[str] = None  # Path to JSON file (for file upload)
    json_content: Optional[dict] = None  # Direct JSON content (for API)
    
    @field_validator('file_path', 'json_content', mode='before')
    @classmethod
    def validate_input(cls, v, info):
        # At least one must be provided
        if info.field_name == 'json_content':
            return v
        return v

class JsonIngestionResponse(BaseModel):
    """Response model for JSON ingestion"""
    success: bool
    chunks_created: int
    source_url: Optional[str] = None
    message: str
