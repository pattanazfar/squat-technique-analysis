import os
from datetime import datetime, timedelta, timezone
import jwt
from fastapi import HTTPException, Request, status
from passlib.context import CryptContext
from sqlalchemy.orm import Session
from .models import User

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
SECRET = os.getenv("JWT_SECRET", "development-only-change-me")
ALGORITHM = "HS256"

def hash_password(value: str) -> str:
    return pwd_context.hash(value)

def verify_password(value: str, hashed: str) -> bool:
    return pwd_context.verify(value, hashed)

def create_token(user: User) -> str:
    return jwt.encode({"sub": str(user.id), "exp": datetime.now(timezone.utc) + timedelta(days=7)}, SECRET, algorithm=ALGORITHM)

def current_user(request: Request, db: Session) -> User:
    token = request.cookies.get("session")
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required")
    try:
        user_id = int(jwt.decode(token, SECRET, algorithms=[ALGORITHM])["sub"])
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid session") from exc
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=401, detail="Account not found")
    return user
