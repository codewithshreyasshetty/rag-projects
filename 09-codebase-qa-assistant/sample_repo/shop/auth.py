"""Authentication: password hashing and session tokens."""
import hashlib
import secrets


def hash_password(password: str, salt: str | None = None) -> tuple:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random salt."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return salt, digest.hex()


def verify_password(password: str, salt: str, expected_hex: str) -> bool:
    """Re-hash the candidate password and compare in constant time."""
    _, digest = hash_password(password, salt)
    return secrets.compare_digest(digest, expected_hex)


def create_session_token() -> str:
    """Create a URL-safe random session token for a logged-in user."""
    return secrets.token_urlsafe(32)
