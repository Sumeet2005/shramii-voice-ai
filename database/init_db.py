"""Idempotent initialization script for PostgreSQL and MongoDB layers.

Usage:
    python -m database.init_db
"""

from __future__ import annotations

import sys
from typing import Any

from sqlalchemy import inspect, text

from database.connection import (
    close_all_connections,
    get_engine,
    verify_mongo_connection,
    verify_postgres_connection,
)
from database.migrations import apply_migrations
from database.models import Base
from database.mongodb import init_mongo_collections

REQUIRED_POSTGRES_TABLES: tuple[str, ...] = (
    "customers",
    "technicians",
    "technician_slots",
    "visits",
    "waiting_list",
    "call_responses",
)


def init_postgres_schema() -> dict[str, Any]:
    """Verify PostgreSQL connectivity and idempotently create all ORM tables."""
    pg_info = verify_postgres_connection()
    engine = get_engine()

    inspector_before = inspect(engine)
    existing_before = set(inspector_before.get_table_names())

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gist"))

    Base.metadata.create_all(bind=engine)
    migration_report = apply_migrations(engine)

    inspector_after = inspect(engine)
    tables_after = set(inspector_after.get_table_names())

    created_tables = sorted(
        table for table in REQUIRED_POSTGRES_TABLES if table not in existing_before
    )
    retained_tables = sorted(
        table for table in REQUIRED_POSTGRES_TABLES if table in existing_before
    )
    missing_tables = sorted(
        table for table in REQUIRED_POSTGRES_TABLES if table not in tables_after
    )
    if missing_tables:
        raise RuntimeError(
            f"PostgreSQL initialization incomplete; missing tables: {missing_tables}"
        )

    return {
        "database": pg_info["database"],
        "timezone": pg_info["timezone"],
        "tables": list(REQUIRED_POSTGRES_TABLES),
        "created_tables": created_tables,
        "existing_tables": retained_tables,
        "migrations": migration_report,
    }


def initialize_databases() -> dict[str, Any]:
    """Run idempotent PostgreSQL and MongoDB initialization and return a report."""
    postgres_report = init_postgres_schema()
    mongo_auth_info = verify_mongo_connection()
    mongo_report = init_mongo_collections()
    mongo_report["authenticated"] = mongo_auth_info["authenticated"]
    mongo_report["authenticated_user"] = mongo_auth_info["authenticated_user"]

    return {
        "postgres": postgres_report,
        "mongodb": mongo_report,
    }


def format_initialization_report(report: dict[str, Any]) -> str:
    """Format a human-readable, secret-free initialization summary."""
    pg = report["postgres"]
    mongo = report["mongodb"]

    lines = [
        "=== Shramii Voice AI — Database Initialization Report ===",
        "",
        "[PostgreSQL]",
        "  Status          : Connected & initialized",
        f"  Database        : {pg['database']}",
        f"  Session Timezone: {pg['timezone']}",
        f"  Tables ({len(pg['tables'])}): {', '.join(pg['tables'])}",
        f"  Created now     : {', '.join(pg['created_tables']) or 'none (already existed)'}",
        f"  Already existed : {', '.join(pg['existing_tables']) or 'none'}",
        "",
        "[MongoDB]",
        "  Status          : Authenticated & initialized",
        f"  Database        : {mongo['database']}",
        f"  Auth User       : {mongo['authenticated_user']}",
        f"  Collections ({len(mongo['collections'])}): {', '.join(mongo['collections'])}",
        (
            "  Created now     : "
            f"{', '.join(mongo['created_collections']) or 'none (already existed)'}"
        ),
        f"  Already existed : {', '.join(mongo['existing_collections']) or 'none'}",
        "  Ensured Indexes :",
    ]
    for coll_name, index_names in mongo["indexes"].items():
        lines.append(f"    - {coll_name}: {', '.join(index_names)}")

    lines.append("")
    lines.append("Initialization complete (idempotent, no mock data inserted).")
    return "\n".join(lines)


def main() -> int:
    """CLI entrypoint for `python -m database.init_db`."""
    try:
        report = initialize_databases()
        print(format_initialization_report(report))
        return 0
    except Exception as exc:
        print(f"Database initialization failed: {exc}", file=sys.stderr)
        return 1
    finally:
        close_all_connections()


if __name__ == "__main__":
    raise SystemExit(main())
