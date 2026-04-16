# # Copyright (C) KonaAI - All Rights Reserved
"""JWT validation dependency for FastAPI endpoints."""
from pathlib import Path

import yaml
from fastapi import Depends
from fastapi import HTTPException
from fastapi import status
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.security import HTTPBearer
from jose import JWTError
from jose import jwt

from intelligence_base.utils.status import Status

_CONFIG_FILE = Path(__file__).parent / "config.yaml"

_security = HTTPBearer()


def _load_jwt_config() -> dict:
    with open(_CONFIG_FILE, "r") as f:
        return yaml.safe_load(f)["jwt"]


async def validate_token(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
):
    """
    FastAPI dependency that validates the JWT Bearer token on protected endpoints.

    Raises:
        HTTPException 401: If no token is provided.
        HTTPException 403: If the token is invalid or expired.
    """
    token = credentials.credentials
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No authentication credentials provided",
        )

    try:
        config = _load_jwt_config()
        payload = jwt.decode(
            token,
            key=config["secret_key"],
            algorithms=[config["algorithm"]],
            audience=config["audience"],
            issuer=config["issuer"],
        )
    except JWTError as e:
        Status.FAILED("JWT validation failed", error=str(e), traceback=False)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or expired token",
        ) from e

    # Refresh tokens must not be used to call API endpoints directly
    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Refresh tokens cannot be used to access API endpoints. Use /api/auth/refresh_token to get a new access token.",
        )

