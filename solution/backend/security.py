from __future__ import annotations

from datetime import UTC, datetime, timedelta
import os
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash

from .database import get_connection


password_hash = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return password_hash.verify(plain_password, hashed_password)


def token_expiry() -> datetime:
    minutes = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
    return datetime.now(UTC) + timedelta(minutes=minutes)


def create_database_token(user_id: int) -> dict:
    token = secrets.token_urlsafe(32)
    expires_at = token_expiry()

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                insert into auth_tokens (token, user_id, expires_at)
                values (%s, %s, %s)
                """,
                (token, user_id, expires_at),
            )

    return {"access_token": token, "token_type": "bearer", "expires_at": expires_at}


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> dict:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                select
                    users.id,
                    users.email,
                    users.full_name,
                    users.organization_name,
                    users.role,
                    users.created_at
                from auth_tokens
                join users on users.id = auth_tokens.user_id
                where auth_tokens.token = %s
                  and auth_tokens.expires_at > now()
                """,
                (token,),
            )
            row = cursor.fetchone()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is invalid or expired",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id, email, full_name, organization_name, role, created_at = row
    return {
        "id": user_id,
        "email": email,
        "full_name": full_name,
        "organization_name": organization_name,
        "role": role,
        "created_at": created_at,
    }


def require_admin(current_user: Annotated[dict, Depends(get_current_user)]) -> dict:
    if current_user["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user
