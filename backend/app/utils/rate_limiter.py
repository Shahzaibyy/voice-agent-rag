# ==================== app/utils/rate_limiter.py ====================
"""
Rate limiter utility to prevent hitting API rate limits.
Implements token bucket algorithm for smooth rate limiting.
"""
import asyncio
import time
from typing import Optional
import logging

logger = logging.getLogger("voice_agent.rate_limiter")


class RateLimiter:
    """
    Token bucket rate limiter for API requests.
    
    Best practices:
    - Prevents hitting rate limits by throttling requests client-side
    - Uses token bucket algorithm for smooth rate limiting
    - Tracks request timestamps to ensure we stay under limits
    """
    
    def __init__(
        self,
        requests_per_minute: int = 10,
        requests_per_second: Optional[float] = None,
        min_delay_between_requests: float = 0.1
    ):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_minute: Maximum requests per minute
            requests_per_second: Maximum requests per second (optional, calculated from RPM if not provided)
            min_delay_between_requests: Minimum delay between requests in seconds (prevents burst)
        """
        self.requests_per_minute = requests_per_minute
        self.requests_per_second = requests_per_second or (requests_per_minute / 60.0)
        self.min_delay_between_requests = min_delay_between_requests
        
        # Token bucket: refill rate and capacity
        self.tokens = self.requests_per_second
        self.max_tokens = self.requests_per_second
        self.last_refill = time.time()
        
        # Request tracking
        self.request_timestamps: list[float] = []
        self.last_request_time: float = 0
        self._lock = asyncio.Lock()
        
        logger.info(
            f"Rate limiter initialized: {requests_per_minute} req/min "
            f"({self.requests_per_second:.2f} req/sec), "
            f"min delay: {min_delay_between_requests}s"
        )
    
    async def acquire(self):
        """
        Acquire permission to make a request.
        Will wait if necessary to respect rate limits.
        
        Best practices:
        - Ensures minimum delay between requests
        - Respects per-second and per-minute limits
        - Uses token bucket for smooth rate limiting
        """
        async with self._lock:
            current_time = time.time()
            
            # Refill tokens based on elapsed time
            elapsed = current_time - self.last_refill
            tokens_to_add = elapsed * self.requests_per_second
            self.tokens = min(self.max_tokens, self.tokens + tokens_to_add)
            self.last_refill = current_time
            
            # Clean old request timestamps (keep only last minute)
            self.request_timestamps = [
                ts for ts in self.request_timestamps
                if current_time - ts < 60.0
            ]
            
            # Check per-minute limit
            if len(self.request_timestamps) >= self.requests_per_minute:
                # Calculate wait time until oldest request is 1 minute old
                oldest_request = min(self.request_timestamps)
                wait_time = 60.0 - (current_time - oldest_request) + 0.5  # Buffer to ensure we're under limit
                if wait_time > 0:
                    logger.warning(
                        f"⏸️ Rate limiter: {len(self.request_timestamps)}/{self.requests_per_minute} requests in last minute. "
                        f"Waiting {wait_time:.2f}s to respect limit"
                    )
                    await asyncio.sleep(wait_time)
                    current_time = time.time()
                    # Clean timestamps again after waiting
                    self.request_timestamps = [
                        ts for ts in self.request_timestamps
                        if current_time - ts < 60.0
                    ]
                    # Refill tokens after waiting
                    self.tokens = self.max_tokens
                    self.last_refill = current_time
            
            # Check token bucket (per-second limit)
            if self.tokens < 1.0:
                wait_time = (1.0 - self.tokens) / self.requests_per_second
                if wait_time > 0:
                    logger.debug(f"Token bucket empty. Waiting {wait_time:.2f}s")
                    await asyncio.sleep(wait_time)
                    current_time = time.time()
                    # Refill after waiting
                    elapsed = current_time - self.last_refill
                    self.tokens = min(self.max_tokens, elapsed * self.requests_per_second)
                    self.last_refill = current_time
            
            # Ensure minimum delay between requests (prevents burst)
            time_since_last = current_time - self.last_request_time
            if time_since_last < self.min_delay_between_requests:
                wait_time = self.min_delay_between_requests - time_since_last
                await asyncio.sleep(wait_time)
                current_time = time.time()
            
            # Consume token and record request
            self.tokens -= 1.0
            self.request_timestamps.append(current_time)
            self.last_request_time = current_time
            
            # Only log at INFO level if we're close to the limit, otherwise DEBUG
            if len(self.request_timestamps) >= self.requests_per_minute * 0.8:
                logger.info(
                    f"✅ Request allowed. Tokens: {self.tokens:.2f}/{self.max_tokens:.2f}, "
                    f"Requests in last minute: {len(self.request_timestamps)}/{self.requests_per_minute}"
                )
            else:
                logger.debug(
                    f"Request allowed. Tokens: {self.tokens:.2f}/{self.max_tokens:.2f}, "
                    f"Requests in last minute: {len(self.request_timestamps)}/{self.requests_per_minute}"
                )


# Global rate limiter instance (shared across all OpenAI requests)
_openai_rate_limiter: Optional[RateLimiter] = None


def get_openai_rate_limiter(
    requests_per_minute: int = 10,
    min_delay: float = 0.1
) -> RateLimiter:
    """
    Get or create/update global OpenAI rate limiter.
    
    Best practices:
    - Single instance shared across all requests
    - Updates if settings change (for dynamic reconfiguration)
    - Configurable limits based on API tier
    - Prevents hitting rate limits proactively
    """
    global _openai_rate_limiter
    
    # Create new limiter if none exists, or if settings changed significantly
    if _openai_rate_limiter is None:
        _openai_rate_limiter = RateLimiter(
            requests_per_minute=requests_per_minute,
            min_delay_between_requests=min_delay
        )
        logger.info(f"Created new rate limiter: {requests_per_minute} req/min, {min_delay}s delay")
    elif (
        _openai_rate_limiter.requests_per_minute != requests_per_minute or
        _openai_rate_limiter.min_delay_between_requests != min_delay
    ):
        # Settings changed - create new limiter (old one might have pending requests)
        logger.info(
            f"Rate limiter settings changed. Recreating: "
            f"{_openai_rate_limiter.requests_per_minute}→{requests_per_minute} req/min, "
            f"{_openai_rate_limiter.min_delay_between_requests}→{min_delay}s delay"
        )
        _openai_rate_limiter = RateLimiter(
            requests_per_minute=requests_per_minute,
            min_delay_between_requests=min_delay
        )
    
    return _openai_rate_limiter
