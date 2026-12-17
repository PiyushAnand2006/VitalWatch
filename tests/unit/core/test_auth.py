import base64
import hashlib
import hmac
import json
import time

import pytest

from app.core.auth import decode_access_token
from app.core.exceptions import AppError


def _token(payload: dict, secret: bytes) -> str:
    def encode(value: bytes) -> str:
        return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")

    header = encode(b'{"alg":"HS256","typ":"JWT"}')
    body = encode(json.dumps(payload).encode("utf-8"))
    signing_input = f"{header}.{body}"
    signature = encode(hmac.new(secret, signing_input.encode("ascii"), hashlib.sha256).digest())
    return f"{signing_input}.{signature}"


def test_development_can_accept_expired_or_exp_omitted_tokens() -> None:
    secret = b"test-secret-key-that-is-long-enough"
    for payload in (
        {"sub": "local-user", "exp": int(time.time()) - 10},
        {"sub": "local-user"},
    ):
        user = decode_access_token(_token(payload, secret), secret, allow_non_expiring=True)
        assert user.user_id == "local-user"


@pytest.mark.parametrize(
    "payload",
    [
        {"sub": "local-user", "exp": int(time.time()) - 10},
        {"sub": "local-user"},
    ],
)
def test_default_auth_still_requires_a_valid_expiry(payload: dict) -> None:
    secret = b"test-secret-key-that-is-long-enough"
    with pytest.raises(AppError):
        decode_access_token(_token(payload, secret), secret)
