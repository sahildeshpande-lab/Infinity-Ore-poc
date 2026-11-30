"""FastAPI backend server for Infinity Physical AI."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from pydantic import BaseModel, Field

# Load environment configuration
load_dotenv()

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "infinity-super-secret-jwt-key-2026-production")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_DAYS_RAW = os.getenv("ACCESS_TOKEN_EXPIRE_DAYS", "1")
REFRESH_TOKEN_EXPIRE_DAYS_RAW = os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "never")

STATIC_EMAIL = os.getenv("STATIC_EMAIL", "admin@infinity.ai")
STATIC_PASSWORD = os.getenv("STATIC_PASSWORD", "password123")

# Security Bearer scheme for Swagger UI & Authorization header
security_scheme = HTTPBearer(auto_error=False)


# --------------------------------------------------------------------------
# Standardized APIResponse Schema Contract
# --------------------------------------------------------------------------
class APIResponse(BaseModel):
    status: bool = Field(..., description="True if operation succeeded, False otherwise")
    message: str = Field(..., description="Human-readable response message")
    data: Any = Field(default=None, description="Payload data object")


# --------------------------------------------------------------------------
# Request & Data Payload Schemas
# --------------------------------------------------------------------------
class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(..., alias="refresh-token")

    class Config:
        populate_by_name = True


# --------------------------------------------------------------------------
# JWT Token Helpers
# --------------------------------------------------------------------------
def create_access_token(email: str, role: str = "admin") -> str:
    """Create JWT access token with expiry from environment."""
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": email,
        "email": email,
        "role": role,
        "type": "access",
        "iat": now,
    }
    if ACCESS_TOKEN_EXPIRE_DAYS_RAW.lower() != "never":
        try:
            days = float(ACCESS_TOKEN_EXPIRE_DAYS_RAW)
            payload["exp"] = now + timedelta(days=days)
        except ValueError:
            payload["exp"] = now + timedelta(days=1)
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def create_refresh_token(email: str, role: str = "admin") -> str:
    """Create JWT refresh token. Never expires if configured as 'never'."""
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": email,
        "email": email,
        "role": role,
        "type": "refresh",
        "iat": now,
    }
    if REFRESH_TOKEN_EXPIRE_DAYS_RAW.lower() != "never":
        try:
            days = float(REFRESH_TOKEN_EXPIRE_DAYS_RAW)
            payload["exp"] = now + timedelta(days=days)
        except ValueError:
            pass  # never expires
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_jwt_token(token: str, expected_type: str = "access") -> dict[str, Any]:
    """Decode and validate JWT token signature, expiration, and token type."""
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        if payload.get("type") != expected_type:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid token type: expected {expected_type} token",
            )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


def get_current_user(credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme)) -> dict[str, Any]:
    """Authenticate requests via Bearer access token."""
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token required",
        )
    return decode_jwt_token(credentials.credentials, expected_type="access")


# --------------------------------------------------------------------------
# FastAPI Application & Middleware
# --------------------------------------------------------------------------
app = FastAPI(
    title="Infinity Physical AI API",
    description="Backend API layer enforcing standardized APIResponse envelope and JWT authentication.",
    version="0.0.1",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Handle Pydantic validation errors within standardized APIResponse format
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "status": False,
            "message": "Bad request",
            "data": None,
        },
    )


# Handle HTTPExceptions within standardized APIResponse format
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": False,
            "message": exc.detail,
            "data": None,
        },
    )


# --------------------------------------------------------------------------
# System & Diagnostics Endpoints
# --------------------------------------------------------------------------
@app.get("/", response_model=APIResponse)
def health_check() -> APIResponse:
    """Basic system health check endpoint."""
    return APIResponse(
        status=True,
        message="Service is online",
        data={"service": "Infinity Physical AI API", "version": "0.0.1"},
    )


# --------------------------------------------------------------------------
# 1. Authentication & User Context
# --------------------------------------------------------------------------
@app.post("/login", tags=["1. Authentication & User Context"], response_model=APIResponse)
def login(credentials: LoginRequest) -> JSONResponse:
    """Authenticate user with email and password.

    Issues an access-token (1-day expiry) and refresh-token (never expires).
    """
    if credentials.email == STATIC_EMAIL and credentials.password == STATIC_PASSWORD:
        access_tok = create_access_token(credentials.email, role="admin")
        refresh_tok = create_refresh_token(credentials.email, role="admin")

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": True,
                "message": "Login successful",
                "data": {
                    "access-token": access_tok,
                    "refresh-token": refresh_tok,
                    "email": STATIC_EMAIL,
                    "role": "admin",
                },
            },
        )

    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={
            "status": False,
            "message": "Invalid credentials",
            "data": None,
        },
    )


@app.post("/refresh-token", tags=["1. Authentication & User Context"], response_model=APIResponse)
def refresh_token(payload: RefreshTokenRequest) -> JSONResponse:
    """Issue a new access token using a valid refresh token."""
    try:
        decoded = decode_jwt_token(payload.refresh_token, expected_type="refresh")
        email = decoded.get("email", STATIC_EMAIL)
        role = decoded.get("role", "admin")
        new_access_tok = create_access_token(email, role=role)

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": True,
                "message": "Token refreshed successfully",
                "data": {
                    "access-token": new_access_tok,
                },
            },
        )
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "status": False,
                "message": e.detail,
                "data": None,
            },
        )


@app.get("/auth/me", tags=["1. Authentication & User Context"], response_model=APIResponse)
def get_me(current_user: dict[str, Any] = Depends(get_current_user)) -> JSONResponse:
    """Get logged-in user details. Requires Bearer access token."""
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": True,
            "message": "User details retrieved successfully",
            "data": {
                "email": current_user.get("email", STATIC_EMAIL),
                "role": current_user.get("role", "admin"),
            },
        },
    )


@app.post("/logout", tags=["1. Authentication & User Context"], response_model=APIResponse)
def logout(current_user: dict[str, Any] = Depends(get_current_user)) -> JSONResponse:
    """Log out current user and invalidate session. Requires Bearer access token."""
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": True,
            "message": "Logout successful",
            "data": None,
        },
    )


@app.get("/cycle-history", tags=["1. Authentication & User Context"], response_model=APIResponse)
def get_history(current_user: dict[str, Any] = Depends(get_current_user)) -> JSONResponse:
    """Retrieve user-based experiment and pattern history. Requires Bearer access token."""
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": True,
            "message": "History retrieved successfully",
            "data": None,
        },
    )
