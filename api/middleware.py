"""
API key authentication and rate limiting middleware.

Dual-mode auth:
1. KeyStore-based (omnisciences.billing) -- supports tiers, usage tracking, signup
2. Env-var/Secrets Manager fallback -- simple key validation

If omnisciences.billing is installed, KeyStore keys (omni_live_*) are checked first.
Env-var/Secrets Manager keys are always checked as a fallback.
If neither source has keys, runs in open mode (no auth).
"""

import os
import time
import json
import logging
from collections import defaultdict
from typing import Optional

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Try to import the full billing system
try:
    from omnisciences.billing.api_keys import KeyStore
    from omnisciences.billing.middleware import BillingMiddleware
    _HAS_BILLING = True
    logger.info("Billing system available -- using KeyStore auth")
except ImportError:
    _HAS_BILLING = False
    logger.info("Billing system not available -- using env-var auth fallback")

# --- API Key Auth ---

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# Valid keys cache (loaded once at startup)
_valid_keys: Optional[set] = None

# Public endpoints that don't require auth
PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}


def _load_keys() -> set:
    """Load valid API keys from env or Secrets Manager."""
    global _valid_keys
    if _valid_keys is not None:
        return _valid_keys

    keys = set()

    # 1. From environment variable (comma-separated)
    env_keys = os.environ.get("PCET_API_KEYS", "")
    if env_keys:
        keys.update(k.strip() for k in env_keys.split(",") if k.strip())

    # 2. From Secrets Manager
    secret_name = os.environ.get("API_KEY_SECRET_NAME", "prod-pcet-api-key")
    try:
        import boto3
        client = boto3.client("secretsmanager", region_name="us-east-1")
        resp = client.get_secret_value(SecretId=secret_name)
        secret = resp["SecretString"]
        # Could be a single key or JSON list
        try:
            parsed = json.loads(secret)
            if isinstance(parsed, list):
                keys.update(parsed)
            elif isinstance(parsed, dict) and "keys" in parsed:
                keys.update(parsed["keys"])
            else:
                keys.add(secret)
        except (json.JSONDecodeError, TypeError):
            keys.add(secret)
        logger.info(f"Loaded {len(keys)} API key(s) from Secrets Manager")
    except Exception as e:
        logger.warning(f"Could not load keys from Secrets Manager: {e}")

    # 3. Dev mode: if no keys loaded, allow unauthenticated access
    if not keys:
        logger.warning("No API keys configured -- running in OPEN mode (no auth)")
        if os.environ.get("REQUIRE_AUTH", "").lower() in ("1", "true", "yes"):
            raise RuntimeError("REQUIRE_AUTH is set but no API keys were loaded")

    _valid_keys = keys
    return _valid_keys


def verify_api_key(api_key: str = Security(_api_key_header)) -> str:
    """FastAPI dependency that verifies the API key."""
    # Try KeyStore first
    if _HAS_BILLING:
        try:
            store = KeyStore()
            key_info = store.validate_key(api_key or "")
            if key_info:
                return api_key
        except Exception:
            pass

    keys = _load_keys()

    # Open mode -- no keys configured
    if not keys:
        return "anonymous"

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Include X-API-Key header.",
        )

    if api_key not in keys:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key.",
        )

    return api_key


# --- Rate Limiting ---

class RateLimiter:
    """In-memory sliding window rate limiter per API key."""

    def __init__(self, requests_per_minute: int = 60, requests_per_day: int = 10000):
        self.rpm = requests_per_minute
        self.rpd = requests_per_day
        self._minute_windows: dict[str, list[float]] = defaultdict(list)
        self._day_windows: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> tuple[bool, dict]:
        """Check if request is allowed. Returns (allowed, headers)."""
        now = time.time()
        minute_ago = now - 60
        day_ago = now - 86400

        # Clean old entries
        self._minute_windows[key] = [t for t in self._minute_windows[key] if t > minute_ago]
        self._day_windows[key] = [t for t in self._day_windows[key] if t > day_ago]

        minute_count = len(self._minute_windows[key])
        day_count = len(self._day_windows[key])

        headers = {
            "X-RateLimit-Limit": str(self.rpm),
            "X-RateLimit-Remaining": str(max(0, self.rpm - minute_count)),
            "X-RateLimit-Reset": str(int(minute_ago + 60)),
            "X-RateLimit-Day-Limit": str(self.rpd),
            "X-RateLimit-Day-Remaining": str(max(0, self.rpd - day_count)),
        }

        if minute_count >= self.rpm:
            return False, headers
        if day_count >= self.rpd:
            return False, headers

        # Record this request
        self._minute_windows[key].append(now)
        self._day_windows[key].append(now)
        headers["X-RateLimit-Remaining"] = str(max(0, self.rpm - minute_count - 1))
        headers["X-RateLimit-Day-Remaining"] = str(max(0, self.rpd - day_count - 1))

        return True, headers


# Global rate limiter instance
_rate_limiter = RateLimiter()


class AuthRateLimitMiddleware(BaseHTTPMiddleware):
    """
    Combined auth + rate limiting middleware.

    Uses KeyStore if omnisciences.billing is installed, otherwise
    falls back to env-var/Secrets Manager keys.
    """

    def __init__(self, app):
        super().__init__(app)
        self._key_store: Optional[object] = None
        if _HAS_BILLING:
            try:
                self._key_store = KeyStore()
                logger.info("AuthRateLimitMiddleware: KeyStore initialized")
            except Exception as e:
                logger.warning("AuthRateLimitMiddleware: KeyStore init failed: %s", e)
        # Env-var keys loaded lazily
        self._env_keys: Optional[set] = None

    def _get_env_keys(self) -> set:
        if self._env_keys is None:
            self._env_keys = _load_keys()
        return self._env_keys

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Skip auth for public endpoints
        if (
            path in PUBLIC_PATHS
            or path.startswith("/docs")
            or path.startswith("/redoc")
            or path.startswith("/billing/")
            or path.startswith("/health")
        ):
            return await call_next(request)

        api_key = request.headers.get("X-API-Key", "")

        # --- Open mode: no auth sources configured ---
        env_keys = self._get_env_keys()
        if not api_key and not env_keys and not self._key_store:
            return await call_next(request)

        if not api_key:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "authentication_required",
                    "detail": "Missing API key. Include X-API-Key header.",
                },
            )

        # --- Try KeyStore first (supports tiers + monthly metering) ---
        if self._key_store:
            key_info = self._key_store.validate_key(api_key)
            if key_info:
                within_limit = self._key_store.increment_usage(api_key)
                if not within_limit:
                    limit = key_info["rate_limit"]
                    tier = key_info["tier"]
                    return JSONResponse(
                        status_code=429,
                        content={
                            "error": "rate_limit_exceeded",
                            "detail": f"Monthly request limit ({limit}) exceeded for {tier} tier.",
                            "upgrade_url": "https://omnisciences.org/billing/upgrade",
                            "tier": tier,
                            "limit": limit,
                            "used": key_info["usage_this_month"],
                        },
                        headers={
                            "X-RateLimit-Limit": str(limit) if limit else "unlimited",
                            "X-RateLimit-Remaining": "0",
                        },
                    )

                # Inject billing info into request state
                request.state.customer_id = key_info["customer_id"]
                request.state.tier = key_info["tier"]

                response = await call_next(request)

                # Add rate limit headers
                limit = key_info["rate_limit"]
                used = key_info["usage_this_month"] + 1
                remaining = max(0, limit - used) if limit else None
                response.headers["X-RateLimit-Limit"] = str(limit) if limit else "unlimited"
                response.headers["X-RateLimit-Remaining"] = str(remaining) if remaining is not None else "unlimited"
                response.headers["X-RateLimit-Tier"] = key_info["tier"]
                return response

        # --- Fallback to env-var/Secrets Manager keys ---
        if env_keys and api_key in env_keys:
            allowed, headers = _rate_limiter.check(api_key)
            if not allowed:
                response = JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Try again later."},
                )
                for k, v in headers.items():
                    response.headers[k] = v
                return response

            response = await call_next(request)
            for k, v in headers.items():
                response.headers[k] = v
            return response

        # --- Open mode: no auth sources configured ---
        if not env_keys and not self._key_store:
            return await call_next(request)

        # --- Key not found in any source ---
        return JSONResponse(
            status_code=401,
            content={
                "error": "invalid_api_key",
                "detail": "Invalid or revoked API key.",
            },
        )
