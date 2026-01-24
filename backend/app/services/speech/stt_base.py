# ==================== app/services/speech/stt_base.py ====================
from abc import ABC, abstractmethod


class BaseSTT(ABC):
    """Base class for Speech-to-Text services"""
    
    @abstractmethod
    async def transcribe(self, audio_data: bytes) -> str:
        """
        Transcribe audio to text
        
        Args:
            audio_data: Raw audio bytes
            
        Returns:
            Transcribed text
        """
        pass
    
    @abstractmethod
    async def transcribe_base64(self, base64_audio: str) -> str:
        """
        Transcribe base64 encoded audio to text
        
        Args:
            base64_audio: Base64 encoded audio string
            
        Returns:
            Transcribed text
        """
        pass
