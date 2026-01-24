# ==================== app/api/v1/endpoints/query.py ====================
from fastapi import APIRouter, Depends, HTTPException
from typing import Optional
import logging
import base64

from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag.pipeline import RAGPipeline
from app.services.rag.retriever import RAGRetriever
from app.services.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.services.vectorstore.chroma_store import ChromaVectorStore
from app.services.speech.assemblyai_stt import AssemblyAISTT
from app.services.speech.assemblyai_tts import AssemblyAITTS
from app.config.settings import Settings, get_settings

router = APIRouter()
logger = logging.getLogger("voice_agent.api.query")

# Global instances (initialized once)
_rag_pipeline: Optional[RAGPipeline] = None
_stt_service: Optional[AssemblyAISTT] = None
_tts_service: Optional[AssemblyAITTS] = None

def get_rag_pipeline(settings: Settings = Depends(get_settings)) -> RAGPipeline:
    """
    Dependency to get RAG pipeline.
    Reinitializes if settings change (e.g., API key updated).
    """
    global _rag_pipeline
    
    # Get current LLM provider and key
    llm_provider, api_key = settings.get_llm_provider_key()
    model_name = settings.LLM_MODEL
    
    # Check if we need to reinitialize (provider changed or pipeline not initialized)
    if _rag_pipeline is None or _rag_pipeline.llm_provider != llm_provider:
        if _rag_pipeline is not None:
            logger.info(f"LLM provider changed from {_rag_pipeline.llm_provider} to {llm_provider}. Reinitializing...")
        else:
            logger.info("Initializing RAG pipeline...")
        
        # Initialize components
        embedding_service = SentenceTransformerEmbedding(settings.EMBEDDING_MODEL)
        vector_store = ChromaVectorStore(settings)
        retriever = RAGRetriever(embedding_service, vector_store, settings.TOP_K_RESULTS)
        
        # Initialize RAG pipeline with configured LLM and rate limiting
        _rag_pipeline = RAGPipeline(
            retriever=retriever,
            llm_provider=llm_provider,
            api_key=api_key,
            model_name=model_name,
            max_tokens=settings.MAX_TOKENS,
            requests_per_minute=settings.RATE_LIMIT_PER_MINUTE,
            min_delay_between_requests=settings.MIN_DELAY_BETWEEN_REQUESTS,
            max_context_tokens=settings.MAX_CONTEXT_TOKENS,
            max_chunk_length=settings.MAX_CHUNK_LENGTH
        )
        
        logger.info("RAG pipeline initialized successfully")
    
    return _rag_pipeline

def get_stt_service(settings: Settings = Depends(get_settings)) -> AssemblyAISTT:
    """Dependency to get Speech-to-Text service"""
    global _stt_service
    
    if _stt_service is None:
        logger.info("Initializing AssemblyAI STT service...")
        _stt_service = AssemblyAISTT(settings.ASSEMBLYAI_API_KEY)
        logger.info("STT service initialized successfully")
    
    return _stt_service

def get_tts_service(settings: Settings = Depends(get_settings)) -> AssemblyAITTS:
    """Dependency to get Text-to-Speech service"""
    global _tts_service
    
    if _tts_service is None:
        logger.info("Initializing AssemblyAI TTS service...")
        _tts_service = AssemblyAITTS(settings.ASSEMBLYAI_API_KEY)
        logger.info("TTS service initialized successfully")
    
    return _tts_service


@router.post("/", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
    stt: AssemblyAISTT = Depends(get_stt_service),
    tts: AssemblyAITTS = Depends(get_tts_service),
    settings: Settings = Depends(get_settings)
):
    """
    Process a query through the RAG pipeline.
    
    Supports both text and audio input:
    - If audio_data is provided, it will be transcribed to text first
    - If query is provided, it will be used directly
    - If both are provided, query takes precedence
    
    Returns response from DeepSeek LLM with transcribed query if audio was used.
    """
    try:
        transcribed_query: Optional[str] = None
        final_query: str = request.query
        
        # Step 1: Handle audio input if provided
        if request.audio_data and not request.query.strip():
            logger.info("Audio data provided, transcribing...")
            try:
                transcribed_query = await stt.transcribe_base64(request.audio_data)
                final_query = transcribed_query
                logger.info(f"Transcribed audio to text: {transcribed_query[:50]}...")
            except Exception as e:
                logger.error(f"Audio transcription failed: {e}")
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to transcribe audio: {str(e)}"
                )
        elif request.audio_data and request.query.strip():
            logger.warning("Both audio_data and query provided, using query text")
        
        if not final_query.strip():
            raise HTTPException(
                status_code=400,
                detail="Either 'query' text or 'audio_data' must be provided"
            )
        
        logger.info(f"Processing query: {final_query[:50]}...")
        
        # Step 2: Process query through RAG pipeline
        result = await pipeline.process_query(final_query)
        
        # Check if at least one model succeeded
        successful_responses = [r for r in result['responses'] if r['success']]
        
        if successful_responses:
            # Step 3: Generate voice response for successful LLM responses using AssemblyAI TTS
            logger.info("Generating voice response using AssemblyAI TTS...")
            for response in successful_responses:
                if response.get('text'):
                    try:
                        filename, audio_bytes = await tts.synthesize(response['text'])
                        if audio_bytes:
                            # Encode audio to base64 for transmission
                            audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
                            response['audio_url'] = f"data:audio/mpeg;base64,{audio_base64}"
                            logger.info(f"✅ Voice response generated: {len(audio_bytes)} bytes")
                    except Exception as e:
                        logger.warning(f"TTS failed (will return text only): {e}")
                        # Continue without audio if TTS fails
        
        # Step 4: Add transcribed query to result if audio was used
        if transcribed_query:
            result['transcribed_query'] = transcribed_query
        
        if not successful_responses:
            # Extract error messages from failed responses
            error_messages = []
            for r in result['responses']:
                if not r['success'] and r.get('error'):
                    error_messages.append(r['error'])
            
            error_detail = "All LLM models failed to generate responses."
            if error_messages:
                error_detail += f" Errors: {'; '.join(error_messages)}"
            
            # Check for specific error types and return appropriate status codes
            status_code = 500
            if any('429' in err or 'rate limit' in err.lower() or 'Too Many Requests' in err for err in error_messages):
                status_code = 429  # Rate limit - client should retry
                if 'openai' in error_messages[0].lower():
                    error_detail = (
                        "OpenAI API rate limit exceeded. "
                        "Please wait a few minutes before making more requests. "
                        "Check your rate limits at https://platform.openai.com/account/rate-limits"
                    )
                else:
                    error_detail = (
                        "LLM API rate limit exceeded. "
                        "Please wait before making more requests."
                    )
            elif any('402' in err or 'Payment Required' in err for err in error_messages):
                status_code = 402  # Payment required
                if 'openai' in error_messages[0].lower():
                    error_detail = (
                        "OpenAI API returned 402 Payment Required. "
                        "Your API key may have no credits or your account needs payment. "
                        "Please check your OpenAI account balance and billing status at https://platform.openai.com/"
                    )
                else:
                    error_detail = (
                        "LLM API returned 402 Payment Required. "
                        "Your API key may have no credits or your account needs payment. "
                        "Please check your account balance and billing status."
                    )
            elif any('401' in err or 'Unauthorized' in err for err in error_messages):
                status_code = 401  # Unauthorized
                if 'openai' in error_messages[0].lower():
                    error_detail = (
                        "OpenAI API returned 401 Unauthorized. "
                        "Your API key may be invalid or expired. "
                        "Please verify your OPENAI_API_KEY in the environment variables."
                    )
                else:
                    error_detail = (
                        "LLM API returned 401 Unauthorized. "
                        "Your API key may be invalid or expired. "
                        "Please verify your API key in the environment variables."
                    )
            elif any('503' in err or 'unavailable' in err.lower() for err in error_messages):
                status_code = 503  # Service unavailable
                error_detail = (
                    "LLM API service is currently unavailable. "
                    "Please try again in a few moments."
                )
            
            raise HTTPException(
                status_code=status_code,
                detail=error_detail
            )
        
        return QueryResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        # Provide more helpful error messages with appropriate status codes
        error_msg = str(e)
        status_code = 500
        
        if '429' in error_msg or 'rate limit' in error_msg.lower() or 'Too Many Requests' in error_msg:
            status_code = 429
            if 'openai' in error_msg.lower():
                error_msg = (
                    "OpenAI API rate limit exceeded. "
                    "Please wait a few minutes before making more requests. "
                    "Check your rate limits at https://platform.openai.com/account/rate-limits"
                )
            else:
                error_msg = "LLM API rate limit exceeded. Please wait before making more requests."
        elif '402' in error_msg or 'Payment Required' in error_msg:
            status_code = 402
            if 'openai' in error_msg.lower():
                error_msg = (
                    "OpenAI API requires payment. "
                    "Please check your account balance at https://platform.openai.com/"
                )
            else:
                error_msg = (
                    "LLM API requires payment. "
                    "Please check your account balance and billing status."
                )
        elif '401' in error_msg or 'Unauthorized' in error_msg:
            status_code = 401
            if 'openai' in error_msg.lower():
                error_msg = (
                    "OpenAI API key is invalid or expired. "
                    "Please verify your OPENAI_API_KEY environment variable."
                )
            else:
                error_msg = (
                    "LLM API key is invalid or expired. "
                    "Please verify your API key environment variable."
                )
        elif '503' in error_msg or 'unavailable' in error_msg.lower():
            status_code = 503
            error_msg = "LLM API service is currently unavailable. Please try again in a few moments."
            
        raise HTTPException(status_code=status_code, detail=error_msg)


@router.get("/test")
async def test_query(
    q: str = "What curriculum does Sunmarke School follow?",
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """Test endpoint with a sample query"""
    result = await pipeline.process_query(q)
    return result