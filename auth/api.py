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
    """Sign and return a JWT with aud and iss claims."""
    config = _load_jwt_config()
    expiry_seconds = config["expiry_minutes"] * 60
    payload = {
        "iss": config["issuer"],
        "aud": config["audience"],
        "iat": int(time.time()),
        "exp": int(time.time()) + expiry_seconds,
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
    token_type: Optional[str] = None
    expires_in: Optional[int] = None


@auth_router.post("/get_token", response_model=TokenResponse)
async def get_token(body: TokenRequest):
    """
    Authenticate with username and password and receive a JWT token.

    Body:
        username: The user's username.
        password: The user's password.

    Returns:
        TokenResponse: JWT access token valid for 30 minutes.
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
        token_type="Bearer",
        expires_in=config["expiry_minutes"] * 60,
    )
