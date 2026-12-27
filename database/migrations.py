"""Versioned, idempotent PostgreSQL schema migrations for Shramii Voice AI.

Usage:
    python -m database.migrations
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine, text

from database.connection import close_all_connections, get_engine

OVERLAP_EXCLUSION_CONSTRAINT = "excl_technician_slots_no_overlap"


@dataclass(frozen=True)
class Migration:
    """Single idempotent PostgreSQL migration step."""

    version: str
    description: str
    upgrade: Callable[[Connection], None]


def _ensure_migrations_table(conn: Connection) -> None:
    """Create the migration tracking table if it does not already exist."""
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version VARCHAR(64) PRIMARY KEY,
                description TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
    )


def _migration_001_add_slot_overlap_exclusion(conn: Connection) -> None:
    """Enable btree_gist and enforce non-overlapping technician slots in PostgreSQL.

    Uses half-open Asia/Kolkata local timestamp ranges `[start, end)` so adjacent
    slots (e.g. 10:00-12:00 and 12:00-14:00) remain valid while any overlapping
    slots for the same technician are rejected at the database engine level.
    """
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gist"))

    table_exists = conn.execute(
        text("SELECT to_regclass('public.technician_slots') IS NOT NULL")
    ).scalar_one()
    if not table_exists:
        return

    constraint_exists = conn.execute(
        text(
            """
            SELECT 1
            FROM pg_constraint
            WHERE conname = :constraint_name
              AND conrelid = 'public.technician_slots'::regclass
            """
        ),
        {"constraint_name": OVERLAP_EXCLUSION_CONSTRAINT},
    ).first()

    if constraint_exists is None:
        conn.execute(
            text(
                f"""
                ALTER TABLE technician_slots
                ADD CONSTRAINT {OVERLAP_EXCLUSION_CONSTRAINT}
                EXCLUDE USING gist (
                    technician_id WITH =,
                    tsrange(slot_date + start_time, slot_date + end_time, '[)') WITH &&
                )
                """
            )
        )


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version="001_add_technician_slot_overlap_exclusion",
        description=(
            "Enable btree_gist extension and add GiST exclusion constraint "
            "preventing overlapping time intervals per technician."
        ),
        upgrade=_migration_001_add_slot_overlap_exclusion,
    ),
)


def apply_migrations(engine: Engine | None = None) -> dict[str, Any]:
    """Apply all pending PostgreSQL migrations idempotently."""
    target_engine = engine if engine is not None else get_engine()
    applied_now: list[str] = []
    already_applied: list[str] = []

    with target_engine.begin() as conn:
        _ensure_migrations_table(conn)
        existing_versions = set(
            conn.execute(text("SELECT version FROM schema_migrations")).scalars().all()
        )

        for migration in MIGRATIONS:
            if migration.version in existing_versions:
                already_applied.append(migration.version)
                continue

            migration.upgrade(conn)
            conn.execute(
                text(
                    """
                    INSERT INTO schema_migrations (version, description)
                    VALUES (:version, :description)
                    ON CONFLICT (version) DO NOTHING
                    """
                ),
                {
                    "version": migration.version,
                    "description": migration.description,
                },
            )
            applied_now.append(migration.version)

    return {
        "applied_now": applied_now,
        "already_applied": already_applied,
        "total_migrations": len(MIGRATIONS),
    }


def main() -> int:
    """CLI entrypoint for `python -m database.migrations`."""
    try:
        report = apply_migrations()
        print("=== Shramii Voice AI — PostgreSQL Migrations ===")
        print(f"  Applied now     : {', '.join(report['applied_now']) or 'none'}")
        print(f"  Already applied : {', '.join(report['already_applied']) or 'none'}")
        return 0
    except Exception as exc:
        print(f"Database migration failed: {exc}", file=sys.stderr)
        return 1
    finally:
        close_all_connections()


if __name__ == "__main__":
    raise SystemExit(main())
