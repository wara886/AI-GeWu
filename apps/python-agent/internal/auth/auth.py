import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, Optional


_PROCESS_AUTH_SECRET = secrets.token_bytes(32)


class TokenError(ValueError):
    pass


def normalize_username(username: str) -> str:
    return str(username or "").strip()


def validate_credentials(username: str, password: str):
    username = normalize_username(username)
    if len(username) < 3:
        raise ValueError("用户名长度需 >= 3")
    if len(username) > 32:
        raise ValueError("用户名长度需 <= 32")
    if len(password.encode("utf-8")) < 8:
        raise ValueError("密码长度需 >= 8")
    if len(password.encode("utf-8")) > 64:
        raise ValueError("密码长度需 <= 64")


def hash_password(password: str, salt: Optional[bytes] = None, iterations: int = 200_000) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return "pbkdf2_sha256${}${}${}".format(
        iterations,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def verify_password(password_hash: str, password: str) -> bool:
    try:
        algo, iterations, salt_b64, digest_b64 = password_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(digest_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


class AuthService:
    def __init__(self, inf, secret: Optional[str] = None, ttl_seconds: int = 7 * 24 * 3600):
        self.inf = inf
        configured_secret = secret or os.environ.get("AGI_AUTH_SECRET")
        self.secret = configured_secret.encode("utf-8") if configured_secret else _PROCESS_AUTH_SECRET
        self.ttl_seconds = ttl_seconds

    def register(self, username: str, password: str) -> Dict[str, Any]:
        username = normalize_username(username)
        validate_credentials(username, password)
        user = self.inf.create_user(username, hash_password(password))
        return self._login_payload(user)

    def login(self, username: str, password: str) -> Dict[str, Any]:
        username = normalize_username(username)
        validate_credentials(username, password)
        user = self.inf.find_user_by_username(username)
        if not user or not verify_password(user.get("password_hash", ""), password):
            raise ValueError("用户名或密码错误")
        if hasattr(self.inf, "touch_user_login"):
            self.inf.touch_user_login(user["id"])
        return self._login_payload(user)

    def verify_token(self, token: str) -> Dict[str, Any]:
        if not token:
            raise TokenError("缺少访问令牌")
        parts = token.split(".")
        if len(parts) != 2:
            raise TokenError("无效的访问令牌")
        payload_b64, sig_b64 = parts
        expected_sig = self._sign(payload_b64)
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise TokenError("无效的访问令牌")
        try:
            payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
        except Exception as e:
            raise TokenError("无效的访问令牌") from e
        if int(payload.get("exp", 0)) < int(time.time()):
            raise TokenError("访问令牌已过期")
        return payload

    def _login_payload(self, user: Dict[str, Any]) -> Dict[str, Any]:
        expires_at = int(time.time()) + self.ttl_seconds
        token = self._make_token({
            "sub": str(user["id"]),
            "username": user["username"],
            "exp": expires_at,
        })
        return {
            "token": token,
            "expires_at": expires_at,
            "user_id": str(user["id"]),
            "username": user["username"],
            "success": True,
        }

    def _make_token(self, payload: Dict[str, Any]) -> str:
        payload_b64 = _b64encode(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        return f"{payload_b64}.{self._sign(payload_b64)}"

    def _sign(self, payload_b64: str) -> str:
        digest = hmac.new(self.secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        return _b64encode(digest)


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64decode(data: str) -> bytes:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))
