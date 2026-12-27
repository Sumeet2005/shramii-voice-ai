"""PostgreSQL and MongoDB connection management for Shramii Voice AI."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from typing import Any
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)

BUSINESS_TIMEZONE_NAME = "Asia/Kolkata"
BUSINESS_TIMEZONE = ZoneInfo(BUSINESS_TIMEZONE_NAME)


def now_ist() -> datetime:
    """Return the current timezone-aware datetime in Asia/Kolkata."""
    return datetime.now(BUSINESS_TIMEZONE)


def to_business_tz(value: datetime) -> datetime:
    """Convert a datetime to Asia/Kolkata, assuming IST if naive."""
    if value.tzinfo is None:
        return value.replace(tzinfo=BUSINESS_TIMEZONE)
    return value.astimezone(BUSINESS_TIMEZONE)


class DatabaseSettings(BaseSettings):
    """Environment-backed database configuration with secret masking."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # PostgreSQL settings
    database_url: SecretStr | None = Field(default=None, alias="DATABASE_URL")
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="shramii_voice_ai", alias="POSTGRES_DB")
    postgres_user: str = Field(default="shramii", alias="POSTGRES_USER")
    postgres_password: SecretStr | None = Field(default=None, alias="POSTGRES_PASSWORD")

    # PostgreSQL pool settings
    db_pool_size: int = Field(default=5, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, alias="DB_MAX_OVERFLOW")
    db_pool_timeout: int = Field(default=30, alias="DB_POOL_TIMEOUT")
    db_pool_recycle: int = Field(default=1800, alias="DB_POOL_RECYCLE")
    db_echo: bool = Field(default=False, alias="DB_ECHO")

    # MongoDB settings
    mongodb_host: str = Field(default="localhost", alias="MONGODB_HOST")
    mongodb_port: int = Field(default=27017, alias="MONGODB_PORT")
    mongodb_database: str = Field(default="shramii_voice_ai", alias="MONGODB_DATABASE")
    mongodb_root_username: str | None = Field(default=None, alias="MONGODB_ROOT_USERNAME")
    mongodb_root_password: SecretStr | None = Field(default=None, alias="MONGODB_ROOT_PASSWORD")
    mongodb_auth_source: str = Field(default="admin", alias="MONGODB_AUTH_SOURCE")
    mongodb_uri: SecretStr | None = Field(default=None, alias="MONGODB_URI")
    mongodb_server_selection_timeout_ms: int = Field(
        default=5000,
        alias="MONGODB_SERVER_SELECTION_TIMEOUT_MS",
    )

    def build_postgres_url(self) -> str:
        """Return the SQLAlchemy PostgreSQL connection URL without logging secrets."""
        if self.database_url and self.database_url.get_secret_value().strip():
            return self.database_url.get_secret_value().strip()

        if self.postgres_password is None:
            raise ValueError(
                "PostgreSQL credentials are not configured. "
                "Set DATABASE_URL or POSTGRES_PASSWORD in .env."
            )

        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password.get_secret_value())
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_database_settings() -> DatabaseSettings:
    """Return cached database settings loaded from the environment and .env."""
    return DatabaseSettings()


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None
_mongo_client: MongoClient[dict[str, Any]] | None = None


def get_engine() -> Engine:
    """Return a singleton SQLAlchemy Engine configured with pooling and IST timezone."""
    global _engine
    if _engine is None:
        settings = get_database_settings()
        _engine = create_engine(
            settings.build_postgres_url(),
            pool_pre_ping=True,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout,
            pool_recycle=settings.db_pool_recycle,
            echo=settings.db_echo,
            connect_args={"options": f"-c timezone={BUSINESS_TIMEZONE_NAME}"},
        )
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the reusable SQLAlchemy session factory bound to the shared engine."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """Yield a managed SQLAlchemy session for dependency injection or iteration."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager yielding a SQLAlchemy session with safe rollback and close."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def verify_postgres_connection() -> dict[str, Any]:
    """Verify PostgreSQL connectivity and return non-sensitive server metadata."""
    try:
        with get_engine().connect() as conn:
            row = conn.execute(
                text(
                    "SELECT current_database() AS db_name, "
                    "current_setting('TimeZone') AS timezone, "
                    "version() AS server_version"
                )
            ).mappings().one()
        return {
            "connected": True,
            "database": row["db_name"],
            "timezone": row["timezone"],
            "server_version": row["server_version"],
        }
    except SQLAlchemyError as exc:
        logger.error("PostgreSQL connection verification failed: %s", type(exc).__name__)
        raise RuntimeError(f"PostgreSQL connection failed: {type(exc).__name__}") from exc


def close_postgres_engine() -> None:
    """Dispose of the SQLAlchemy engine and reset the cached session factory."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
        _engine = None
    _session_factory = None


def get_mongo_client() -> MongoClient[dict[str, Any]]:
    """Return a singleton authenticated PyMongo MongoClient."""
    global _mongo_client
    if _mongo_client is None:
        settings = get_database_settings()
        timeout_ms = settings.mongodb_server_selection_timeout_ms
        common_kwargs: dict[str, Any] = {
            "serverSelectionTimeoutMS": timeout_ms,
            "connectTimeoutMS": timeout_ms,
            "tz_aware": True,
            "tzinfo": BUSINESS_TIMEZONE,
        }

        has_explicit_credentials = bool(
            settings.mongodb_root_username
            and settings.mongodb_root_password
            and settings.mongodb_root_password.get_secret_value()
        )
        if has_explicit_credentials:
            assert settings.mongodb_root_password is not None
            _mongo_client = MongoClient(
                host=settings.mongodb_host,
                port=settings.mongodb_port,
                username=settings.mongodb_root_username,
                password=settings.mongodb_root_password.get_secret_value(),
                authSource=settings.mongodb_auth_source,
                **common_kwargs,
            )
        elif settings.mongodb_uri and settings.mongodb_uri.get_secret_value().strip():
            _mongo_client = MongoClient(
                settings.mongodb_uri.get_secret_value().strip(),
                **common_kwargs,
            )
        else:
            raise ValueError(
                "MongoDB credentials are not configured. Set MONGODB_ROOT_USERNAME and "
                "MONGODB_ROOT_PASSWORD (or MONGODB_URI) in .env."
            )
    return _mongo_client


def get_mongo_database(database_name: str | None = None) -> Database[dict[str, Any]]:
    """Return the configured MongoDB database instance."""
    settings = get_database_settings()
    target_db = database_name or settings.mongodb_database
    return get_mongo_client()[target_db]


def verify_mongo_connection(database_name: str | None = None) -> dict[str, Any]:
    """Verify MongoDB reachability and authentication without exposing secrets."""
    try:
        client = get_mongo_client()
        db = get_mongo_database(database_name)
        ping_result = client.admin.command("ping")
        status_result = client.admin.command("connectionStatus")
        auth_users = status_result.get("authInfo", {}).get("authenticatedUsers", [])
        if not auth_users:
            raise RuntimeError(
                "MongoDB connection succeeded without an authenticated user."
            )
        # Verify access against the target database as well.
        db.list_collection_names()
        return {
            "connected": bool(ping_result.get("ok") == 1.0),
            "authenticated": True,
            "database": db.name,
            "authenticated_user": auth_users[0].get("user"),
            "auth_db": auth_users[0].get("db"),
        }
    except PyMongoError as exc:
        logger.error("MongoDB connection verification failed: %s", type(exc).__name__)
        raise RuntimeError(f"MongoDB connection/auth failed: {type(exc).__name__}") from exc


def close_mongo_client() -> None:
    """Close and release the singleton PyMongo client."""
    global _mongo_client
    if _mongo_client is not None:
        _mongo_client.close()
        _mongo_client = None


def close_all_connections() -> None:
    """Close both PostgreSQL and MongoDB connection pools cleanly."""
    close_postgres_engine()
    close_mongo_client()
