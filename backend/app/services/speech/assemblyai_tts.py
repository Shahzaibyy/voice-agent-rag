# ==================== app/services/speech/assemblyai_tts.py ====================
"""AssemblyAI Text-to-Speech implementation"""

import assemblyai as aai
import base64
import logging
from datetime import datetime
import io

logger = logging.getLogger("voice_agent.speech.tts")


class AssemblyAITTS:
    """
    AssemblyAI Text-to-Speech service.
    
    Converts text responses to speech using AssemblyAI's TTS API.
    Returns audio in MP3 format, encoded as base64 for transmission.
    """
    
    def __init__(self, api_key: str):
        """
        Initialize AssemblyAI TTS service
        
        Args:
            api_key: AssemblyAI API key (same as STT)
        """
        aai.settings.api_key = api_key
        self.api_key = api_key
        logger.info("✅ AssemblyAI TTS service initialized")
    
    async def synthesize(self, text: str, **kwargs) -> tuple[str, bytes]:
        """
        Convert text to speech audio.
        
        Args:
            text: Text to convert to speech
            **kwargs: Additional parameters (voice, speed, etc.)
            
        Returns:
            Tuple of (filename, audio_bytes) for MP3 audio
        """
        if not text or not text.strip():
            logger.warning("Empty text provided to synthesize")
            return None, None
        
        try:
            logger.info(f"Synthesizing speech: {len(text)} chars using AssemblyAI TTS")
            
            # Use AssemblyAI TTS API
            # Documentation: https://www.assemblyai.com/docs/speech-synthesis
            
            # Create Synthesizer with text
            synthesizer = aai.Synthesizer()
            
            # Synthesize audio from text
            # The text_to_speech method returns a BytesIO object with MP3 data
            audio_data = synthesizer.synthesize(text)
            
            if not audio_data:
                logger.error("TTS returned no audio")
                return None, None
            
            # Read audio bytes
            audio_bytes = audio_data.read()
            
            if not audio_bytes:
                logger.error("TTS returned empty audio bytes")
                return None, None
            
            filename = f"response_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.mp3"
            
            logger.info(f"✅ Speech synthesized: {len(audio_bytes)} bytes ({filename})")
            return filename, audio_bytes
            
        except Exception as e:
            logger.error(f"AssemblyAI TTS error: {e}")
            logger.warning("TTS failed - will return text only (no audio)")
            # Return None instead of raising - allow graceful fallback to text
            return None, None
