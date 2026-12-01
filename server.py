"""FastAPI backend server for Infinity Physical AI."""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal , Optional

import jwt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy.fft import rfft, rfftfreq
from sqlalchemy.orm import Session

from db.models import AuthSession, DigitalSamplesStorage, PatternRecord, RunRecord, User
from db.session import get_db, init_db
from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.package import assemble
from infinity.signal.bridge import SignalBridge

# Load environment configuration
load_dotenv()

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "infinity-super-secret-jwt-key-2026-production")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_DAYS_RAW = os.getenv("ACCESS_TOKEN_EXPIRE_DAYS", "1")
REFRESH_TOKEN_EXPIRE_DAYS_RAW = os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "never")

STATIC_EMAIL = os.getenv("STATIC_EMAIL", "admin@infinity.ai")
STATIC_PASSWORD = os.getenv("STATIC_PASSWORD", "password123")

STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local")
PARQUET_STORAGE_DIR = Path(os.getenv("PARQUET_STORAGE_DIR", "runs/samples"))

# Security Bearer scheme for Swagger UI & Authorization header
security_scheme = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # init_db()  # Disabled: DB persistence commented out for now
    yield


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


class GenerateRunRequest(BaseModel):
    pattern_name: str = Field(..., min_length=1, max_length=150)
    waveform: Literal["sine"] = "sine"
    freq_hz: float = Field(..., gt=0)
    amp: float = Field(..., gt=0, le=0.8)
    duration_ms: float = Field(..., gt=0)
    phase_rad: Optional[float] = 0.0
    sample_rate: int = Field(..., gt=0)
    label: Optional[Literal["valid", "deviating", "bad_scenario", "edge_case"]]=None

    @field_validator("phase_rad")
    @classmethod
    def check_finite_phase(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("phase_rad must be a valid finite number")
        return v


# --------------------------------------------------------------------------
# JWT Token Helpers
# --------------------------------------------------------------------------
def create_access_token(email: str, role: str = "admin") -> tuple[str, str, datetime | None]:
    """Create JWT access token with expiry from environment. Returns (token, jti, exp)."""
    now = datetime.now(timezone.utc)
    jti = str(uuid.uuid4())
    exp: datetime | None = None
    payload: dict[str, Any] = {
        "sub": email,
        "email": email,
        "role": role,
        "type": "access",
        "jti": jti,
        "iat": now,
    }
    if ACCESS_TOKEN_EXPIRE_DAYS_RAW.lower() != "never":
        try:
            days = float(ACCESS_TOKEN_EXPIRE_DAYS_RAW)
            exp = now + timedelta(days=days)
            payload["exp"] = exp
        except ValueError:
            exp = now + timedelta(days=1)
            payload["exp"] = exp
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM), jti, exp


def create_refresh_token(email: str, role: str = "admin") -> tuple[str, datetime | None]:
    """Create JWT refresh token. Never expires if configured as 'never'."""
    now = datetime.now(timezone.utc)
    exp: datetime | None = None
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
            exp = now + timedelta(days=days)
            payload["exp"] = exp
        except ValueError:
            pass
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM), exp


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


def get_optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> dict[str, Any] | None:
    """Optionally authenticate requests if Bearer access token is provided."""
    if not credentials or not credentials.credentials:
        return None
    return decode_jwt_token(credentials.credentials, expected_type="access")


# --------------------------------------------------------------------------
# FastAPI Application & Middleware
# --------------------------------------------------------------------------
app = FastAPI(
    title="Infinity Physical AI API",
    description="Backend API layer enforcing standardized APIResponse envelope, JWT auth, and DSP signal generation.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_validation_message(exc: RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "Invalid request parameters"
    first = errors[0]
    msg = str(first.get("msg", "Invalid request parameters"))
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, "):]
    loc = [str(part) for part in first.get("loc", []) if part != "body"]
    if loc and loc[-1] not in msg:
        return f"{loc[-1]}: {msg}"
    return msg


# Handle Pydantic validation errors within standardized APIResponse format (HTTP 422)
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "status": False,
            "message": _format_validation_message(exc),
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
@app.get("/", tags=["System & Diagnostics"], response_model=APIResponse)
def health_check() -> APIResponse:
    """Basic system health check endpoint."""
    return APIResponse(
        status=True,
        message="Service is online",
        data={"service": "Infinity Physical AI API", "version": "0.1.0"},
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
        access_tok, jti, access_exp = create_access_token(credentials.email, role="admin")
        refresh_tok, refresh_exp = create_refresh_token(credentials.email, role="admin")

        # DB session persistence commented out for now
        # user = db.query(User).filter(User.email == STATIC_EMAIL).first()
        # if user:
        #     refresh_hash = hashlib.sha256(refresh_tok.encode("utf-8")).hexdigest()
        #     session_rec = AuthSession(
        #         user_id=user.user_id,
        #         access_token_jti=jti,
        #         access_token_expires_at=access_exp,
        #         refresh_token_hash=refresh_hash,
        #         refresh_token_expires_at=refresh_exp,
        #         is_revoked=False,
        #     )
        #     db.add(session_rec)
        #     db.commit()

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
        new_access_tok, _, _ = create_access_token(email, role=role)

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
def logout(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> JSONResponse:
    """Log out current user and revoke active session. Requires Bearer access token."""
    # DB session revocation commented out for now
    # jti = current_user.get("jti")
    # if jti:
    #     session_rec = db.query(AuthSession).filter(AuthSession.access_token_jti == jti).first()
    #     if session_rec:
    #         session_rec.is_revoked = True
    #         db.commit()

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


# --------------------------------------------------------------------------
# 2. Generators, Pattern Configuration & Signal Generation
# --------------------------------------------------------------------------
GENERATORS_CATALOG = [
    {"type": "sine", "label": "Sine Wave", "required_fields": []},
]


@app.get("/api/v1/generators", tags=["2. Signal Generation & Runs"], response_model=APIResponse)
def get_generators() -> JSONResponse:
    """Fetch available waveform types and their required fields."""
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": True,
            "message": "Generators retrieved successfully",
            "data": {"generators": GENERATORS_CATALOG},
        },
    )


@app.post("/api/v1/runs/generate", tags=["2. Signal Generation & Runs"], response_model=APIResponse)
def generate_signal_run(
    req: GenerateRunRequest,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> JSONResponse:
    """Generate digital samples and return graph data (DB commit and Parquet save commented out)."""
    # user_email = current_user.get("email", STATIC_EMAIL) if current_user else STATIC_EMAIL
    # user = db.query(User).filter(User.email == user_email).first()
    # if not user:
    #     init_db()
    #     user = db.query(User).filter(User.email == STATIC_EMAIL).first()

    # 1. Pattern ID (DB insert commented out)
    pattern_uuid = uuid.uuid4()
    # pattern_rec = PatternRecord(
    #     pattern_id=pattern_uuid,
    #     user_id=user.user_id,
    #     pattern_name=req.pattern_name,
    #     waveform_type=req.waveform,
    #     freq_hz=req.freq_hz,
    #     amp=req.amp,
    #     duration_ms=req.duration_ms,
    #     phase_rad=req.phase_rad,
    #     sample_rate=req.sample_rate,
    #     label=req.label,
    # )
    # db.add(pattern_rec)
    # db.flush()

    # 2. Run ID (DB insert/commit commented out)
    run_uuid = uuid.uuid4()
    executed_at = datetime.now(timezone.utc)
    # run_rec = RunRecord(
    #     run_id=run_uuid,
    #     pattern_id=pattern_uuid,
    #     sample_rate=req.sample_rate,
    #     execution_status="RUNNING",
    #     executed_at=executed_at,
    # )
    # db.add(run_rec)
    # db.commit()

    # 3. Generate Signal
    try:
        osc = OscillationParams(
            freq_hz=req.freq_hz,
            amp=req.amp,
            phase_rad=req.phase_rad,
            duration_ms=req.duration_ms,
            waveform=req.waveform,
        )
        env = SafetyEnvelope(max_amp=0.8, max_duration_ms=max(10000.0, req.duration_ms))
        pkg = assemble(Pattern(str(pattern_uuid), osc), env, label=req.label)

        bridge = SignalBridge(env)
        drive, _ = bridge.package_to_drive(pkg, sr=req.sample_rate)
        samples = drive.samples
        sample_count = int(samples.size)

        # Calculate exact time axis determined by sample rate: t[i] = i / sr * 1000 ms
        time_ms_arr = (np.arange(sample_count, dtype=np.float64) / float(req.sample_rate)) * 1000.0

        # Store Parquet file (commented out for now)
        # PARQUET_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        # parquet_path = PARQUET_STORAGE_DIR / f"{run_uuid}.parquet"
        # table = pa.Table.from_arrays(
        #     [
        #         pa.array(time_ms_arr, type=pa.float32()),
        #         pa.array(samples, type=pa.float32()),
        #     ],
        #     names=["time_ms", "amplitude"],
        # )
        # pq.write_table(table, str(parquet_path), compression="snappy")
        # file_size_bytes = parquet_path.stat().st_size
        file_size_bytes = 0

        # Persist storage metadata & complete run (DB commit commented out)
        completed_at = datetime.now(timezone.utc)
        # run_rec.sample_count = sample_count
        # run_rec.execution_status = "COMPLETED"
        # run_rec.completed_at = completed_at
        #
        # storage_rec = DigitalSamplesStorage(
        #     run_id=run_uuid,
        #     storage_backend=STORAGE_BACKEND,
        #     file_path_uri=parquet_path.as_posix(),
        #     file_size_bytes=file_size_bytes,
        #     compression_codec="snappy",
        #     total_sample_points=sample_count,
        # )
        # db.add(storage_rec)
        # db.commit()

        # Build waveform preview points (up to 500 evenly spaced actual calculated samples)
        max_preview = 500
        if sample_count <= max_preview:
            indices = np.arange(sample_count)
        else:
            indices = np.linspace(0, sample_count - 1, max_preview, dtype=int)

        preview_points = [
            {
                "time_ms": round(float(time_ms_arr[idx]), 4),
                "amplitude": round(float(samples[idx]), 6),
            }
            for idx in indices
        ]

        peak_amplitude = float(np.max(np.abs(samples))) if sample_count > 0 else 0.0

        pattern_payload: dict[str, Any] = {
            "pattern_id": str(pattern_uuid),
            "pattern_name": req.pattern_name,
            "waveform": req.waveform,
            "freq_hz": req.freq_hz,
            "amp": req.amp,
            "duration_ms": req.duration_ms,
            "phase_rad": req.phase_rad,
            "sample_rate": req.sample_rate,
            "label": req.label,
        }

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": True,
                "message": "Signal generated successfully",
                "data": {
                    "pattern": pattern_payload,
                    "run": {
                        "run_id": str(run_uuid),
                        "execution_status": "COMPLETED",
                        "sample_count": sample_count,
                        "executed_at": executed_at.replace(tzinfo=None).isoformat(timespec="seconds"),
                        "completed_at": completed_at.replace(tzinfo=None).isoformat(timespec="seconds"),
                    },
                    "waveform": {
                        "type": req.waveform,
                        "x_axis": "Time (ms)",
                        "y_axis": "Amplitude",
                        "points": preview_points,
                        "preview_sample_count": len(preview_points),
                    },
                    "metrics": {
                        "peak_amplitude": round(peak_amplitude, 6),
                        "sample_count": sample_count,
                        "duration_ms": req.duration_ms,
                    },
                    "file": {
                        "format": "parquet",
                        "storage_backend": STORAGE_BACKEND,
                        "saved": False,
                        "file_size_bytes": file_size_bytes,
                    },
                },
            },
        )
    except Exception as exc:
        # run_rec.execution_status = "FAILED"
        # run_rec.error_message = str(exc)
        # run_rec.completed_at = datetime.now(timezone.utc)
        # db.commit()
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "status": False,
                "message": f"Signal generation failed: {exc}",
                "data": None,
            },
        )


# --------------------------------------------------------------------------
# 3. Audio Upload & FFT Analysis API
# --------------------------------------------------------------------------
SAMPLE_RATE = 16000
DURATION = 5


def analyze_audio(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    peak_amplitude = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))

    fft_values = np.abs(rfft(audio))
    frequencies = rfftfreq(len(audio), 1 / sample_rate)

    dominant_index = int(np.argmax(fft_values))
    dominant_frequency = float(frequencies[dominant_index])

    return {
        "peak_amplitude": peak_amplitude,
        "rms": rms,
        "dominant_frequency": dominant_frequency,
        "samples": audio.tolist(),
        "sample_rate": sample_rate,
        "total_samples": len(audio),
        "duration": len(audio) / sample_rate,
    }



@app.post("/api/audio/analyze", tags=["3. Audio Analysis"])
def analyze_uploaded_audio(file: UploadFile = File(...)):
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input_audio")
            output_path = os.path.join(temp_dir, "output.wav")

            with open(input_path, "wb") as audio_file:
                audio_file.write(file.file.read())

            ffmpeg_exe = shutil.which("ffmpeg")
            if not ffmpeg_exe:
                import imageio_ffmpeg
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            result = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i", input_path,
                    "-ar", str(SAMPLE_RATE),
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    output_path,
                ],
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise HTTPException(
                    status_code=400,
                    detail="Unable to decode uploaded audio",
                )

            audio, sample_rate = sf.read(
                output_path,
                dtype="float32",
            )

            if audio.size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded audio is empty",
                )

            analysis = analyze_audio(audio, sample_rate)

            return {
                "success": True,
                "message": "Audio analyzed successfully",
                "data": analysis,
            }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
