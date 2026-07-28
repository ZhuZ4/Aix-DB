#!/usr/bin/env python3
"""Register the official BIRD dev SQLite files as Aix-DB datasources."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.configure_bird_datasources import (  # noqa: E402
    create_sqlalchemy_engine,
    encrypt_datasource_config,
    ensure_owner_auth,
    load_env_file,
    load_schema_metadata_from_dev_tables,
    recalculate_datasource_embeddings,
    replace_metadata,
    sql_text,
)

DEFAULT_HOST_ROOT = "/workspace/zzh/data/bird_dev"
DEFAULT_RUNTIME_ROOT = "/datasets/bird/dev"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register one read-only SQLite datasource per BIRD dev db_id."
    )
    parser.add_argument("--env-file", default=".env.dev")
    parser.add_argument(
        "--host-root",
        default=os.getenv("BIRD_DEV_DATA_DIR", DEFAULT_HOST_ROOT),
        help="BIRD dev directory visible to this registration script.",
    )
    parser.add_argument(
        "--runtime-root",
        default=os.getenv("BIRD_SQLITE_RUNTIME_ROOT", DEFAULT_RUNTIME_ROOT),
        help="Same BIRD dev directory as mounted inside the Aix-DB container.",
    )
    parser.add_argument("--owner-id", type=int, default=1)
    parser.add_argument("--name-prefix", default="BIRD Dev SQLite")
    parser.add_argument(
        "--db-ids",
        default="",
        help="Optional comma-separated db_id allowlist.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recalculate-embeddings", action="store_true")
    return parser.parse_args()


def validate_sqlite_file(file_path: Path) -> None:
    if not file_path.is_file():
        raise FileNotFoundError(f"BIRD SQLite file not found: {file_path}")
    uri = f"file:{file_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.execute("PRAGMA query_only = ON")
        result = connection.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0] != "ok":
            raise RuntimeError(
                f"SQLite integrity check failed for {file_path}: {result}"
            )


def sqlite_config(runtime_root: Path, db_id: str) -> dict[str, Any]:
    return {
        "database": db_id,
        "filePath": str(runtime_root / "dev_databases" / db_id / f"{db_id}.sqlite"),
        "readOnly": True,
        "enableQueryLimit": False,
        "timeout": 30,
    }


def upsert_datasource(
    app_connection,
    *,
    name: str,
    description: str,
    encrypted_config: str,
    owner_id: int,
    table_count: int,
) -> int:
    existing_id = app_connection.execute(
        sql_text(
            "SELECT id FROM t_datasource " "WHERE name = :name AND type = 'sqlite'"
        ),
        {"name": name},
    ).scalar_one_or_none()
    parameters = {
        "name": name,
        "description": description,
        "configuration": encrypted_config,
        "owner_id": owner_id,
        "status": "Success",
        "num": f"{table_count}/{table_count}",
        "now": datetime.now(),
    }

    if existing_id:
        app_connection.execute(
            sql_text("""
                UPDATE t_datasource
                SET description = :description,
                    type_name = 'SQLite',
                    configuration = :configuration,
                    status = :status,
                    num = :num
                WHERE id = :id
                """),
            {**parameters, "id": existing_id},
        )
        return int(existing_id)

    return int(
        app_connection.execute(
            sql_text("""
                INSERT INTO t_datasource
                    (name, description, type, type_name, configuration,
                     create_time, create_by, status, num)
                VALUES
                    (:name, :description, 'sqlite', 'SQLite', :configuration,
                     :now, :owner_id, :status, :num)
                RETURNING id
                """),
            parameters,
        ).scalar_one()
    )


def main() -> int:
    args = parse_args()
    load_env_file(ROOT / args.env_file)

    host_root = Path(args.host_root).expanduser().resolve()
    runtime_root = Path(args.runtime_root)
    tables_path = host_root / "dev_tables.json"
    description_root = host_root / "dev_databases"
    if not tables_path.is_file():
        raise SystemExit(f"BIRD dev_tables.json not found: {tables_path}")

    allowlist = {item.strip() for item in args.db_ids.split(",") if item.strip()}
    database_directories = sorted(
        directory
        for directory in (host_root / "dev_databases").iterdir()
        if directory.is_dir() and (not allowlist or directory.name in allowlist)
    )
    if allowlist:
        found = {directory.name for directory in database_directories}
        missing = allowlist - found
        if missing:
            raise SystemExit(f"Unknown BIRD db_id(s): {', '.join(sorted(missing))}")

    prepared: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
    for database_directory in database_directories:
        db_id = database_directory.name
        sqlite_path = database_directory / f"{db_id}.sqlite"
        validate_sqlite_file(sqlite_path)
        metadata = load_schema_metadata_from_dev_tables(
            tables_path,
            db_id,
            description_root,
        )
        if not metadata:
            raise RuntimeError(f"No schema metadata found for BIRD db_id={db_id}")
        prepared.append((db_id, metadata, sqlite_config(runtime_root, db_id)))

    if args.dry_run:
        for db_id, metadata, config in prepared:
            field_count = sum(len(table["fields"]) for table in metadata)
            print(
                f"DRY RUN {db_id}: {len(metadata)} tables, {field_count} fields, "
                f"runtime={config['filePath']}"
            )
        return 0

    app_database_uri = os.getenv("SQLALCHEMY_DATABASE_URI")
    if not app_database_uri:
        raise SystemExit("SQLALCHEMY_DATABASE_URI is required")

    configured: list[tuple[int, str]] = []
    engine = create_sqlalchemy_engine(app_database_uri)
    with engine.begin() as app_connection:
        for db_id, metadata, config in prepared:
            name = f"{args.name_prefix} - {db_id}"
            datasource_id = upsert_datasource(
                app_connection,
                name=name,
                description=f"Official BIRD dev SQLite database `{db_id}`.",
                encrypted_config=encrypt_datasource_config(config),
                owner_id=args.owner_id,
                table_count=len(metadata),
            )
            replace_metadata(app_connection, datasource_id, metadata)
            ensure_owner_auth(app_connection, datasource_id, args.owner_id)
            configured.append((datasource_id, name))
            print(
                f"Configured datasource {datasource_id}: {name} "
                f"({len(metadata)} tables)"
            )

    if args.recalculate_embeddings:
        for datasource_id, name in configured:
            counts = recalculate_datasource_embeddings(datasource_id)
            print(
                f"Recalculated embeddings for {datasource_id}: {name} "
                f"({counts['tables']} tables)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
