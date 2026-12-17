"""Local-only authentication helpers for the synthetic demo."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from app.core.config import AppEnvironment

router = APIRouter(prefix="/auth", tags=["authentication"])


class DemoToken(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    access_token: str
    token_type: str = "bearer"


def _encode_segment(value: dict[str, str]) -> str:
    encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).rstrip(b"=").decode("ascii")


@router.post("/demo-token", response_model=DemoToken, summary="Get a local demo token")
async def demo_token(request: Request) -> DemoToken:
    """Issue the fixed synthetic-demo identity in development only."""

    settings = request.app.state.settings
    if settings.app_env is not AppEnvironment.DEVELOPMENT:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    header = _encode_segment({"alg": "HS256", "typ": "JWT"})
    payload = _encode_segment({"sub": "local-demo", "jti": str(uuid4())})
    message = f"{header}.{payload}"
    secret = settings.app_secret_key.get_secret_value().encode("utf-8")
    signature = base64.urlsafe_b64encode(
        hmac.new(secret, message.encode("ascii"), hashlib.sha256).digest()
    ).rstrip(b"=").decode("ascii")
    return DemoToken(access_token=f"{message}.{signature}")
