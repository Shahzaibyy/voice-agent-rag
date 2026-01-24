# ==================== app/services/speech/assemblyai_stt.py ====================
import assemblyai as aai
import base64
import logging
from io import BytesIO
from typing import Optional
from .stt_base import BaseSTT
from app.core.exceptions import BaseAPIException

logger = logging.getLogger("voice_agent.speech.stt")


class AssemblyAISTT(BaseSTT):
    """AssemblyAI Speech-to-Text implementation"""
    
    def __init__(self, api_key: str):
        """
        Initialize AssemblyAI STT client
        
        Args:
            api_key: AssemblyAI API key
        """
        aai.settings.api_key = api_key
        self.transcriber = aai.Transcriber()
        logger.info("AssemblyAI STT client initialized")
    
    async def transcribe(self, audio_data: bytes) -> str:
        """
        Transcribe audio bytes to text
        
        Args:
            audio_data: Raw audio bytes
            
        Returns:
            Transcribed text
        """
        import tempfile
        import os
        
        try:
            # AssemblyAI requires a file path or URL, so we'll use a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
                temp_file.write(audio_data)
                temp_file_path = temp_file.name
            
            try:
                # Configure transcription
                config = aai.TranscriptionConfig(
                    speech_model=aai.SpeechModel.best,
                    language_code="en"
                )
                
                # Transcribe from file path
                transcript = self.transcriber.transcribe(temp_file_path, config=config)
                
                if transcript.status == aai.TranscriptStatus.error:
                    error_msg = transcript.error or "Unknown transcription error"
                    logger.error(f"AssemblyAI transcription failed: {error_msg}")
                    raise BaseAPIException(f"Transcription failed: {error_msg}", 500)
                
                if not transcript.text:
                    logger.warning("Transcription returned empty text")
                    return ""
                
                logger.info(f"Successfully transcribed audio ({len(transcript.text)} chars)")
                return transcript.text.strip()
                
            finally:
                # Clean up temporary file
                if os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)
            
        except BaseAPIException:
            raise
        except Exception as e:
            logger.error(f"AssemblyAI transcription error: {e}")
            raise BaseAPIException(f"Audio transcription failed: {str(e)}", 500)
    
    async def transcribe_base64(self, base64_audio: str) -> str:
        """
        Transcribe base64 encoded audio to text
        
        Args:
            base64_audio: Base64 encoded audio string (with or without data URI prefix)
            
        Returns:
            Transcribed text
        """
        try:
            # Remove data URI prefix if present (e.g., "data:audio/wav;base64,")
            if ',' in base64_audio:
                base64_audio = base64_audio.split(',')[1]
            
            # Decode base64 to bytes
            audio_bytes = base64.b64decode(base64_audio)
            
            # Transcribe
            return await self.transcribe(audio_bytes)
            
        except Exception as e:
            logger.error(f"Base64 transcription error: {e}")
            raise BaseAPIException(f"Base64 audio transcription failed: {str(e)}", 500)
