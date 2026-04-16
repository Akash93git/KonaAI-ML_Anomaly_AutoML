# # Copyright (C) KonaAI - All Rights Reserved
"""Authentication API - issues JWT tokens for valid credentials."""
import time
from pathlib import Path
from typing import Optional

import bcrypt
import yaml
from fastapi import APIRouter
from fastapi import HTTPException
from fastapi import status
from intelligence_base.utils.api_response import APIResponse
from intelligence_base.utils.status import Status
from jose import jwt
from pydantic import BaseModel

auth_router = APIRouter(tags=["Auth"])

_USERS_FILE = Path(__file__).parent / "users.yaml"
_CONFIG_FILE = Path(__file__).parent / "config.yaml"


def _load_users() -> dict:
    with open(_USERS_FILE, "r") as f:
        return {u["username"]: u["password_hash"] for u in yaml.safe_load(f)["users"]}


def _load_jwt_config() -> dict:
    with open(_CONFIG_FILE, "r") as f:
        return yaml.safe_load(f)["jwt"]


def _verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


def create_token(username: str, password: str) -> Optional[str]:
    """
    Validate credentials and return a signed JWT string, or None if invalid.
    Can be called directly (e.g. from UI) without going through the HTTP endpoint.
    """
    users = _load_users()
    password_hash = users.get(username)
    if not password_hash or not _verify_password(password, password_hash):
        return None
    return _generate_jwt()


def _generate_jwt() -> str:
    """Sign and return a short-lived access JWT (type=access)."""
    config = _load_jwt_config()
    expiry_seconds = config["expiry_minutes"] * 60
    payload = {
        "iss": config["issuer"],
        "aud": config["audience"],
        "iat": int(time.time()),
        "exp": int(time.time()) + expiry_seconds,
        "type": "access",
    }
    return jwt.encode(
        claims=payload,
        key=config["secret_key"],
        algorithm=config["algorithm"],
    )


def _generate_refresh_jwt() -> str:
    """Sign and return a long-lived refresh JWT (type=refresh, 7 days)."""
    config = _load_jwt_config()
    expiry_seconds = config["refresh_expiry_minutes"] * 60
    payload = {
        "iss": config["issuer"],
        "aud": config["audience"],
        "iat": int(time.time()),
        "exp": int(time.time()) + expiry_seconds,
        "type": "refresh",
    }
    return jwt.encode(
        claims=payload,
        key=config["secret_key"],
        algorithm=config["algorithm"],
    )


def create_token_for_session_user(username: str) -> Optional[str]:
    """
    Generate a JWT for an already-authenticated session user (no password check).
    Only call this after confirming the user is logged in via the UI session.
    """
    if not username or username not in _load_users():
        return None
    return _generate_jwt()


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(APIResponse):
    access_token: Optional[str] = None
    refresh_token: Optional[str] = None
    token_type: Optional[str] = None
    expires_in: Optional[int] = None
    refresh_expires_in: Optional[int] = None


class RefreshRequest(BaseModel):
    refresh_token: str


@auth_router.post("/get_token", response_model=TokenResponse)
async def get_token(body: TokenRequest):
    """
    Authenticate with username and password.

    Returns both an access token (30 min) and a refresh token (7 days).
    Use the access token on all API calls. When it expires, call /refresh_token
    with the refresh token to get a new access token without re-login.
    """
    access_token = create_token(body.username, body.password)
    if not access_token:
        Status.FAILED(f"Token request failed for user: {body.username}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )

    config = _load_jwt_config()
    s = Status.SUCCESS(f"Token issued for user: {body.username}")
    return TokenResponse().assign_status(
        s,
        access_token=access_token,
        refresh_token=_generate_refresh_jwt(),
        token_type="Bearer",
        expires_in=config["expiry_minutes"] * 60,
        refresh_expires_in=config["refresh_expiry_minutes"] * 60,
    )


@auth_router.post("/refresh_token", response_model=TokenResponse)
async def refresh_token(body: RefreshRequest):
    """
    Exchange a valid refresh token for a new access token.

    Call this when the access token has expired (403 on API calls).
    Returns a new access token (30 min). The same refresh token is returned
    and remains valid until its 7-day expiry.

    Body:
        refresh_token: The refresh token received from /get_token.
    """
    try:
        config = _load_jwt_config()
        payload = jwt.decode(
            body.refresh_token,
            key=config["secret_key"],
            algorithms=[config["algorithm"]],
            audience=config["audience"],
            issuer=config["issuer"],
        )
    except Exception as e:
        Status.FAILED("Refresh token validation failed", error=str(e), traceback=False)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token",
        ) from e

    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Provided token is not a refresh token",
        )

    config = _load_jwt_config()
    s = Status.SUCCESS("Access token refreshed successfully")
    return TokenResponse().assign_status(
        s,
        access_token=_generate_jwt(),
        refresh_token=body.refresh_token,
        token_type="Bearer",
        expires_in=config["expiry_minutes"] * 60,
        refresh_expires_in=config["refresh_expiry_minutes"] * 60,
    )
