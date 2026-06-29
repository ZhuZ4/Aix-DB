"""
Configure BIRD mini-dev PostgreSQL schemas as Aix-DB datasources.

The BIRD PostgreSQL database stores each mini-dev database as a separate schema,
while Aix-DB tracks one PostgreSQL schema per datasource. This script creates or
updates one datasource per non-system schema and syncs table/field metadata.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SYSTEM_SCHEMAS = {"information_schema", "pg_catalog"}
DATASOURCE_AES_KEY = b"AixDB12345678901"


def env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create/update Aix-DB datasources for BIRD mini-dev schemas."
    )
    parser.add_argument(
        "--env-file",
        default=".env.dev",
        help="Env file containing SQLALCHEMY_DATABASE_URI. Defaults to .env.dev.",
    )
    parser.add_argument(
        "--schemas",
        default=env("BIRD_PG_SCHEMAS", ""),
        help="Comma-separated schema allowlist. Defaults to every non-system schema.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be written without changing the Aix-DB metadata DB.",
    )
    return parser.parse_args()


def source_config() -> dict[str, Any]:
    return {
        "host": env("BIRD_PG_HOST", "127.0.0.1"),
        "port": int(env("BIRD_PG_PORT", "15433")),
        "username": env("BIRD_PG_USER", "aixdb_bird"),
        "password": env("BIRD_PG_PASSWORD", "ai1234"),
        "database": env("BIRD_PG_DATABASE", "bird"),
        "timeout": int(env("BIRD_PG_TIMEOUT", "30")),
    }


def datasource_config(schema: str, source: dict[str, Any]) -> dict[str, Any]:
    return {
        "host": env("BIRD_PG_DATASOURCE_HOST", str(source["host"])),
        "port": int(env("BIRD_PG_DATASOURCE_PORT", str(source["port"]))),
        "username": source["username"],
        "password": source["password"],
        "database": source["database"],
        "dbSchema": schema,
        "extraJdbc": env("BIRD_PG_EXTRA_JDBC", ""),
        "timeout": source["timeout"],
    }


def encrypt_datasource_config(config: dict[str, Any]) -> str:
    try:
        import base64
        import json

        from Crypto.Cipher import AES
        from Crypto.Util.Padding import pad

        config_str = json.dumps(config)
        cipher = AES.new(DATASOURCE_AES_KEY, AES.MODE_ECB)
        encrypted = cipher.encrypt(pad(config_str.encode("utf-8"), AES.block_size))
        return base64.b64encode(encrypted).decode("utf-8")
    except ImportError:
        import base64
        import json

        config_str = json.dumps(config)
        return base64.b64encode(config_str.encode("utf-8")).decode("utf-8")


def connect_source(config: dict[str, Any]):
    return psycopg2.connect(
        host=config["host"],
        port=config["port"],
        dbname=config["database"],
        user=config["username"],
        password=config["password"],
        connect_timeout=config["timeout"],
    )


def list_schemas(conn, allowlist: set[str] | None) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT schema_name
            FROM information_schema.schemata
            WHERE schema_name NOT IN ('information_schema', 'pg_catalog')
              AND schema_name NOT LIKE 'pg_toast%%'
            ORDER BY schema_name
            """
        )
        schemas = [row[0] for row in cur.fetchall()]
    if allowlist is not None:
        missing = sorted(allowlist.difference(schemas))
        if missing:
            raise SystemExit(f"Unknown BIRD schema(s): {', '.join(missing)}")
        schemas = [schema for schema in schemas if schema in allowlist]
    return schemas


def load_schema_metadata(conn, schema: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.relname AS table_name,
                   COALESCE(d.description, obj_description(c.oid), '') AS table_comment
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_description d ON d.objoid = c.oid AND d.objsubid = 0
            WHERE n.nspname = %s
              AND c.relkind IN ('r', 'v', 'p', 'm')
              AND c.relname NOT LIKE 'pg_%%'
              AND c.relname NOT LIKE 'sql_%%'
            ORDER BY c.relname
            """,
            (schema,),
        )
        tables = [
            {"table_name": row[0], "table_comment": row[1] or "", "fields": []}
            for row in cur.fetchall()
        ]

        for table in tables:
            cur.execute(
                """
                SELECT a.attname AS field_name,
                       pg_catalog.format_type(a.atttypid, a.atttypmod) AS field_type,
                       COALESCE(col_description(a.attrelid, a.attnum), '') AS field_comment,
                       a.attnum AS field_index
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s
                  AND c.relname = %s
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                ORDER BY a.attnum
                """,
                (schema, table["table_name"]),
            )
            table["fields"] = [
                {
                    "field_name": row[0],
                    "field_type": row[1] or "",
                    "field_comment": row[2] or "",
                    "field_index": row[3],
                }
                for row in cur.fetchall()
            ]
    return tables


def upsert_datasource(
    app_conn,
    *,
    name: str,
    description: str,
    encrypted_config: str,
    create_by: int,
    table_count: int,
) -> int:
    existing = app_conn.execute(
        text("SELECT id FROM t_datasource WHERE name = :name AND type = 'pg'"),
        {"name": name},
    ).scalar_one_or_none()
    params = {
        "name": name,
        "description": description,
        "configuration": encrypted_config,
        "create_by": create_by,
        "status": "Success",
        "num": f"{table_count}/{table_count}",
        "now": datetime.now(),
    }
    if existing:
        app_conn.execute(
            text(
                """
                UPDATE t_datasource
                SET description = :description,
                    type_name = 'PostgreSQL',
                    configuration = :configuration,
                    status = :status,
                    num = :num
                WHERE id = :id
                """
            ),
            {**params, "id": existing},
        )
        return int(existing)

    return int(
        app_conn.execute(
            text(
                """
                INSERT INTO t_datasource
                    (name, description, type, type_name, configuration,
                     create_time, create_by, status, num)
                VALUES
                    (:name, :description, 'pg', 'PostgreSQL', :configuration,
                     :now, :create_by, :status, :num)
                RETURNING id
                """
            ),
            params,
        ).scalar_one()
    )


def replace_metadata(app_conn, datasource_id: int, tables: list[dict[str, Any]]) -> None:
    app_conn.execute(
        text("DELETE FROM t_datasource_field WHERE ds_id = :ds_id"),
        {"ds_id": datasource_id},
    )
    app_conn.execute(
        text("DELETE FROM t_datasource_table WHERE ds_id = :ds_id"),
        {"ds_id": datasource_id},
    )

    for table_info in tables:
        table_id = app_conn.execute(
            text(
                """
                INSERT INTO t_datasource_table
                    (ds_id, checked, table_name, table_comment, custom_comment)
                VALUES
                    (:ds_id, true, :table_name, :table_comment, :table_comment)
                RETURNING id
                """
            ),
            {
                "ds_id": datasource_id,
                "table_name": table_info["table_name"],
                "table_comment": table_info["table_comment"],
            },
        ).scalar_one()

        for field in table_info["fields"]:
            app_conn.execute(
                text(
                    """
                    INSERT INTO t_datasource_field
                        (ds_id, table_id, checked, field_name, field_type,
                         field_comment, custom_comment, field_index)
                    VALUES
                        (:ds_id, :table_id, true, :field_name, :field_type,
                         :field_comment, :field_comment, :field_index)
                    """
                ),
                {"ds_id": datasource_id, "table_id": table_id, **field},
            )


def ensure_owner_auth(app_conn, datasource_id: int, user_id: int) -> None:
    existing = app_conn.execute(
        text(
            """
            SELECT id FROM t_datasource_auth
            WHERE datasource_id = :datasource_id AND user_id = :user_id
            LIMIT 1
            """
        ),
        {"datasource_id": datasource_id, "user_id": user_id},
    ).scalar_one_or_none()
    if existing:
        app_conn.execute(
            text("UPDATE t_datasource_auth SET enable = true WHERE id = :id"),
            {"id": existing},
        )
        return

    app_conn.execute(
        text(
            """
            INSERT INTO t_datasource_auth
                (datasource_id, user_id, enable, create_time)
            VALUES
                (:datasource_id, :user_id, true, :now)
            """
        ),
        {"datasource_id": datasource_id, "user_id": user_id, "now": datetime.now()},
    )


def main() -> int:
    args = parse_args()
    load_dotenv(ROOT / args.env_file)

    app_database_uri = os.getenv("SQLALCHEMY_DATABASE_URI")
    if not app_database_uri:
        raise SystemExit("SQLALCHEMY_DATABASE_URI is required.")

    source = source_config()
    owner_id = int(env("BIRD_DATASOURCE_OWNER_ID", "1"))
    prefix = env("BIRD_DATASOURCE_PREFIX", "BIRD MiniDev")
    allowlist = (
        {item.strip() for item in args.schemas.split(",") if item.strip()}
        if args.schemas
        else None
    )

    with connect_source(source) as source_conn:
        schemas = list_schemas(source_conn, allowlist)
        print(f"Found {len(schemas)} BIRD schema(s): {', '.join(schemas)}")
        metadata = {}
        for schema in schemas:
            tables = load_schema_metadata(source_conn, schema)
            if tables:
                metadata[schema] = tables

    if args.dry_run:
        for schema, tables in metadata.items():
            field_count = sum(len(table["fields"]) for table in tables)
            print(f"DRY RUN {prefix} - {schema}: {len(tables)} tables, {field_count} fields")
        return 0

    engine = create_engine(app_database_uri, pool_pre_ping=True)
    with engine.begin() as app_conn:
        for schema, tables in metadata.items():
            config = datasource_config(schema, source)
            encrypted = encrypt_datasource_config(config)
            name = f"{prefix} - {schema}"
            description = (
                f"BIRD mini-dev PostgreSQL schema `{schema}` "
                f"from database `{source['database']}`."
            )
            datasource_id = upsert_datasource(
                app_conn,
                name=name,
                description=description,
                encrypted_config=encrypted,
                create_by=owner_id,
                table_count=len(tables),
            )
            replace_metadata(app_conn, datasource_id, tables)
            ensure_owner_auth(app_conn, datasource_id, owner_id)
            field_count = sum(len(table["fields"]) for table in tables)
            print(
                f"Configured datasource {datasource_id}: {name} "
                f"({len(tables)} tables, {field_count} fields)"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
