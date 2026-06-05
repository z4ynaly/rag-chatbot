import bcrypt
from jose import JWTError, jwt
from datetime import datetime, timedelta

# ⚠️ Change this to any long random string — never share it
SECRET_KEY         = "nirooooooooooooooooooooty"
ALGORITHM          = "HS256"
TOKEN_EXPIRE_HOURS = 24 * 7   # stay logged in for 7 days


# =========================
# 🔒 Password hashing
#    Uses bcrypt directly (no passlib)
# =========================

def hash_password(password: str) -> str:
    """Hash a plain-text password. Returns a bcrypt hash string."""
    # bcrypt has a 72-byte limit — we truncate safely before hashing
    password_bytes = password.encode("utf-8")[:72]
    salt           = bcrypt.gensalt()
    hashed         = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Check a plain-text password against a stored bcrypt hash."""
    try:
        plain_bytes  = plain.encode("utf-8")[:72]
        hashed_bytes = hashed.encode("utf-8")
        return bcrypt.checkpw(plain_bytes, hashed_bytes)
    except Exception:
        return False


# =========================
# 🔑 JWT tokens
# =========================

def create_token(user_id: int, username: str) -> str:
    """Create a signed JWT token for a logged-in user."""
    payload = {
        "sub":      str(user_id),
        "username": username,
        "exp":      datetime.utcnow() + timedelta(hours=TOKEN_EXPIRE_HOURS)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict | None:
    """Decode and verify a JWT token. Returns payload dict or None if invalid."""
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        return None