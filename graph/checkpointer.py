"""Persistent PostgreSQL and in-memory LangGraph checkpointer management."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from database.connection import get_database_settings

logger = logging.getLogger(__name__)

_pg_pool: ConnectionPool[Any] | None = None
_pg_saver: PostgresSaver | None = None


def _build_libpq_conninfo() -> str:
    """Convert SQLAlchemy PostgreSQL URL from `.env` into a raw psycopg libpq URI."""
    raw_url = get_database_settings().build_postgres_url()
    if raw_url.startswith("postgresql+psycopg://"):
        return raw_url.replace("postgresql+psycopg://", "postgresql://", 1)
    if raw_url.startswith("postgresql+psycopg2://"):
        return raw_url.replace("postgresql+psycopg2://", "postgresql://", 1)
    return raw_url


def create_in_memory_checkpointer() -> InMemorySaver:
    """Return an isolated `InMemorySaver` checkpointer for unit tests."""
    return InMemorySaver()


def get_postgres_checkpointer(*, setup: bool = True) -> PostgresSaver:
    """Return a singleton persistent PostgreSQL `PostgresSaver` backed by a psycopg pool.

    Checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`,
    `checkpoint_migrations`) are created idempotently and remain separate from
    Shramii business tables. Credentials are never logged or printed.
    """
    global _pg_pool, _pg_saver
    if _pg_saver is None:
        conninfo = _build_libpq_conninfo()
        _pg_pool = ConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=5,
            open=True,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        _pg_saver = PostgresSaver(_pg_pool)
        if setup:
            _pg_saver.setup()
    elif setup:
        _pg_saver.setup()
    return _pg_saver


@contextmanager
def postgres_checkpointer_scope() -> Generator[PostgresSaver, None, None]:
    """Context manager yielding a dedicated `PostgresSaver` and closing its pool cleanly."""
    conninfo = _build_libpq_conninfo()
    pool: ConnectionPool[Any] = ConnectionPool(
        conninfo=conninfo,
        min_size=1,
        max_size=3,
        open=True,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    try:
        saver = PostgresSaver(pool)
        saver.setup()
        yield saver
    finally:
        pool.close()


def close_postgres_checkpointer() -> None:
    """Close and release the singleton PostgreSQL checkpointer connection pool."""
    global _pg_pool, _pg_saver
    _pg_saver = None
    if _pg_pool is not None:
        _pg_pool.close()
        _pg_pool = None
