import base64
import hashlib
import hmac
import os
import time

from dotenv import load_dotenv

load_dotenv(override=True)

TOKEN_TTL_SECONDS = 8 * 3600  # login valid for 8 hours


def _secret():
    explicit = os.getenv("AUTH_SECRET")
    if explicit:
        return explicit.encode()
    # fallback: derived from private values that are already in .env
    base = (os.getenv("ADMIN_PASSWORD", "") + os.getenv("TELEGRAM_BOT_TOKEN", ""))
    return hashlib.sha256(base.encode()).digest()


def check_credentials(username, password):
    admin_user = os.getenv("ADMIN_USER")
    admin_pass = os.getenv("ADMIN_PASSWORD")
    if not admin_user or not admin_pass:
        return False
    user_ok = hmac.compare_digest(username.encode(), admin_user.encode())
    pass_ok = hmac.compare_digest(password.encode(), admin_pass.encode())
    return user_ok and pass_ok


def _sign(payload):
    return hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()


def make_token(username):
    payload = f"{username}|{int(time.time()) + TOKEN_TTL_SECONDS}"
    encoded = base64.urlsafe_b64encode(payload.encode()).decode()
    return f"{encoded}.{_sign(payload)}"


def verify_token(token):
    """Returns the username if the token is valid and not expired, else None."""
    try:
        encoded, signature = token.split(".", 1)
        payload = base64.urlsafe_b64decode(encoded.encode()).decode()
        if not hmac.compare_digest(signature, _sign(payload)):
            return None
        username, expiry = payload.rsplit("|", 1)
        if int(expiry) < time.time():
            return None
        return username
    except Exception:
        return None