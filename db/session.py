"""Database engine and session management for Infinity Physical AI."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Base, User

load_dotenv()

DEFAULT_SQLITE_PATH = Path("runs") / "infinity_dev.db"
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"
DB_ECHO = os.getenv("DB_ECHO", "false").lower() == "true"

if DATABASE_URL.startswith("sqlite"):
    DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        DATABASE_URL,
        echo=DB_ECHO,
        connect_args={"check_same_thread": False},
    )
else:
    engine = create_engine(DATABASE_URL, echo=DB_ECHO, pool_pre_ping=True)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def init_db() -> None:
    """Create all 5 database tables and seed the initial bootstrap user if absent."""
    Base.metadata.create_all(bind=engine)
    static_email = os.getenv("STATIC_EMAIL", "admin@infinity.ai")
    static_password = os.getenv("STATIC_PASSWORD", "password123")

    with SessionLocal() as session:
        existing = session.query(User).filter(User.email == static_email).first()
        if not existing:
            admin_user = User(
                email=static_email,
                password_hash=_hash_password(static_password),
                is_active=True,
            )
            session.add(admin_user)
            session.commit()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
