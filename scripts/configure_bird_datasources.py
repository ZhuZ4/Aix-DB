"""
Configure BIRD mini-dev PostgreSQL schemas as Aix-DB datasources.

The BIRD PostgreSQL database stores each mini-dev database as a separate schema,
while Aix-DB tracks one PostgreSQL schema per datasource. This script creates or
updates one datasource per non-system schema, syncs table/field metadata, enriches
field comments from BIRD database_description CSV files, and recalculates table
embeddings unless explicitly skipped.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SYSTEM_SCHEMAS = {"information_schema", "pg_catalog"}
DATASOURCE_AES_KEY = b"AixDB12345678901"
DEFAULT_BIRD_ROOT = "/workspace/zzh/data/bird_mini_dev/minidev/minidev/MINIDEV"
DEFAULT_BIRD_TRAINING_DATASET = f"{DEFAULT_BIRD_ROOT}/mini_dev_postgresql.json"
DEFAULT_BIRD_DEV_TABLES = f"{DEFAULT_BIRD_ROOT}/dev_tables.json"


def sql_text(statement: str):
    from sqlalchemy import text

    return text(statement)


def create_sqlalchemy_engine(uri: str):
    from sqlalchemy import create_engine

    return create_engine(uri, pool_pre_ping=True)


def load_env_file(path: Path) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    load_dotenv(path)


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
    parser.add_argument(
        "--bird-root",
        default=env("BIRD_MINI_DEV_ROOT", DEFAULT_BIRD_ROOT),
        help=(
            "BIRD mini-dev root. Used to locate dev_databases "
            "database_description files."
        ),
    )
    parser.add_argument(
        "--description-root",
        default=env("BIRD_DATABASE_DESCRIPTION_ROOT", ""),
        help=(
            "Directory containing per-schema database_description folders. "
            "Defaults to <bird-root>/dev_databases."
        ),
    )
    parser.add_argument(
        "--metadata-source",
        choices=("postgres", "dev-tables"),
        default=env("BIRD_METADATA_SOURCE", "postgres"),
        help=(
            "Where to read schema metadata from. Use dev-tables when the BIRD "
            "PostgreSQL source is unavailable but dev_tables.json exists."
        ),
    )
    parser.add_argument(
        "--dev-tables",
        default=env("BIRD_DEV_TABLES", DEFAULT_BIRD_DEV_TABLES),
        help="BIRD dev_tables.json path. Used with --metadata-source dev-tables.",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Only sync datasource metadata; do not recalculate table embeddings.",
    )
    parser.add_argument(
        "--import-training-examples",
        action="store_true",
        help="Import BIRD question-SQL pairs into t_data_training with embeddings.",
    )
    parser.add_argument(
        "--training-dataset",
        default=env("BIRD_TRAINING_DATASET", DEFAULT_BIRD_TRAINING_DATASET),
        help="BIRD question-SQL JSON file. Defaults to mini_dev_postgresql.json.",
    )
    parser.add_argument(
        "--no-training-evidence",
        action="store_true",
        help="Do not append BIRD evidence text to imported training questions.",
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
    import psycopg2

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


def normalize_identifier(value: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", (value or "").lower())


def append_unique_text(parts: list[str], value: str) -> None:
    text_value = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text_value or text_value.lower() == "unuseful":
        return
    normalized = normalize_identifier(text_value)
    if normalized and all(normalize_identifier(part) != normalized for part in parts):
        parts.append(text_value)


def build_column_comment_from_description(row: dict[str, str]) -> str:
    parts: list[str] = []
    original_name = row.get("original_column_name", "")
    readable_name = row.get("column_name", "")
    column_description = row.get("column_description", "")
    value_description = row.get("value_description", "")

    if readable_name and normalize_identifier(readable_name) != normalize_identifier(
        original_name
    ):
        append_unique_text(parts, readable_name)
    append_unique_text(parts, column_description)
    append_unique_text(parts, value_description)
    return " | ".join(parts)


def load_bird_column_descriptions(
    description_root: Path, schema: str
) -> dict[str, dict[str, str]]:
    schema_dir = description_root / schema / "database_description"
    if not schema_dir.exists():
        return {}

    descriptions: dict[str, dict[str, str]] = {}
    for csv_path in sorted(schema_dir.glob("*.csv")):
        table_key = normalize_identifier(csv_path.stem)
        table_descriptions = descriptions.setdefault(table_key, {})
        csv_text = None
        for encoding in ("utf-8-sig", "gb18030", "latin-1"):
            try:
                csv_text = csv_path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if csv_text is None:
            continue

        reader = csv.DictReader(io.StringIO(csv_text, newline=""))
        for row in reader:
            original_name = (row.get("original_column_name") or "").strip()
            if not original_name:
                continue
            comment = build_column_comment_from_description(row)
            if not comment:
                continue
            table_descriptions[normalize_identifier(original_name)] = comment

    return descriptions


def lookup_bird_column_comment(
    descriptions: dict[str, dict[str, str]], table_name: str, field_name: str
) -> str:
    table_descriptions = descriptions.get(normalize_identifier(table_name), {})
    return table_descriptions.get(normalize_identifier(field_name), "")


def merge_comments(*comments: str) -> str:
    parts: list[str] = []
    for comment in comments:
        for piece in str(comment or "").split("|"):
            append_unique_text(parts, piece)
    return " | ".join(parts)


def flatten_primary_key_indexes(primary_keys: list[Any]) -> set[int]:
    indexes: set[int] = set()
    for primary_key in primary_keys or []:
        if isinstance(primary_key, list):
            indexes.update(int(item) for item in primary_key)
        else:
            indexes.add(int(primary_key))
    return indexes


def load_dev_tables_catalog(dev_tables_path: Path) -> dict[str, dict[str, Any]]:
    if not dev_tables_path.exists():
        raise SystemExit(f"BIRD dev_tables.json does not exist: {dev_tables_path}")

    data = json.loads(dev_tables_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"BIRD dev_tables.json must contain a list: {dev_tables_path}")

    catalog: dict[str, dict[str, Any]] = {}
    for item in data:
        if not isinstance(item, dict) or not item.get("db_id"):
            continue
        catalog[str(item["db_id"])] = item
    return catalog


def list_dev_table_schemas(
    dev_tables_path: Path,
    allowlist: set[str] | None,
) -> list[str]:
    schemas = sorted(load_dev_tables_catalog(dev_tables_path))
    if allowlist is not None:
        missing = sorted(allowlist.difference(schemas))
        if missing:
            raise SystemExit(f"Unknown BIRD schema(s): {', '.join(missing)}")
        schemas = [schema for schema in schemas if schema in allowlist]
    return schemas


def load_schema_metadata_from_dev_tables(
    dev_tables_path: Path,
    schema: str,
    description_root: Path | None = None,
) -> list[dict[str, Any]]:
    catalog = load_dev_tables_catalog(dev_tables_path)
    meta = catalog.get(schema)
    if not meta:
        raise SystemExit(f"Unknown BIRD schema in dev_tables.json: {schema}")

    table_names = meta.get("table_names_original") or []
    readable_table_names = meta.get("table_names") or table_names
    bird_descriptions = (
        load_bird_column_descriptions(description_root, schema)
        if description_root
        else {}
    )

    tables: list[dict[str, Any]] = []
    for index, table_name in enumerate(table_names):
        readable_name = (
            readable_table_names[index]
            if index < len(readable_table_names)
            else table_name
        )
        table_comment = ""
        if normalize_identifier(readable_name) != normalize_identifier(table_name):
            table_comment = str(readable_name)
        tables.append(
            {
                "table_name": table_name,
                "table_comment": table_comment,
                "fields": [],
            }
        )

    column_names = meta.get("column_names_original") or []
    readable_column_names = meta.get("column_names") or column_names
    column_types = meta.get("column_types") or []
    primary_key_indexes = flatten_primary_key_indexes(meta.get("primary_keys") or [])
    field_indexes_by_table: dict[int, int] = {}

    for column_index, column_ref in enumerate(column_names):
        if not isinstance(column_ref, list) or len(column_ref) != 2:
            continue
        table_index, column_name = column_ref
        if table_index < 0 or table_index >= len(tables):
            continue

        readable_column = column_name
        if column_index < len(readable_column_names):
            readable_ref = readable_column_names[column_index]
            if isinstance(readable_ref, list) and len(readable_ref) == 2:
                readable_column = readable_ref[1]

        field_index = field_indexes_by_table.get(table_index, 0) + 1
        field_indexes_by_table[table_index] = field_index
        field_type = column_types[column_index] if column_index < len(column_types) else ""
        readable_comment = ""
        if normalize_identifier(readable_column) != normalize_identifier(column_name):
            readable_comment = str(readable_column)

        tables[table_index]["fields"].append(
            {
                "field_name": column_name,
                "field_type": field_type or "",
                "field_comment": merge_comments(
                    readable_comment,
                    "Primary key" if column_index in primary_key_indexes else "",
                    lookup_bird_column_comment(
                        bird_descriptions,
                        tables[table_index]["table_name"],
                        column_name,
                    ),
                ),
                "field_index": field_index,
            }
        )

    return tables


def load_schema_metadata(
    conn, schema: str, description_root: Path | None = None
) -> list[dict[str, Any]]:
    bird_descriptions = (
        load_bird_column_descriptions(description_root, schema)
        if description_root
        else {}
    )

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
                    "field_comment": merge_comments(
                        row[2] or "",
                        lookup_bird_column_comment(
                            bird_descriptions, table["table_name"], row[0]
                        ),
                    ),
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
        sql_text("SELECT id FROM t_datasource WHERE name = :name AND type = 'pg'"),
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
            sql_text(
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
            sql_text(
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
        sql_text("DELETE FROM t_datasource_field WHERE ds_id = :ds_id"),
        {"ds_id": datasource_id},
    )
    app_conn.execute(
        sql_text("DELETE FROM t_datasource_table WHERE ds_id = :ds_id"),
        {"ds_id": datasource_id},
    )

    for table_info in tables:
        table_id = app_conn.execute(
            sql_text(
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
                sql_text(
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


def ensure_embedding_schema(app_conn) -> None:
    from common.vector_schema import ensure_training_question_schema

    if not ensure_training_question_schema(app_conn):
        raise RuntimeError("Unable to ensure data training question schema")


def recalculate_datasource_embeddings(datasource_id: int) -> dict[str, int]:
    from model.db_connection_pool import get_db_pool
    from model.datasource_models import DatasourceField, DatasourceTable
    from services.datasource_service import DatasourceService

    pool = get_db_pool()
    with pool.get_session() as session:
        tables = (
            session.query(DatasourceTable)
            .filter(DatasourceTable.ds_id == datasource_id)
            .all()
        )
        if not tables:
            return {"tables": 0}

        table_ids = [table.id for table in tables]
        fields = (
            session.query(DatasourceField)
            .filter(
                DatasourceField.ds_id == datasource_id,
                DatasourceField.table_id.in_(table_ids),
            )
            .all()
        )

        fields_by_table: dict[int, list[DatasourceField]] = {}
        for field in fields:
            fields_by_table.setdefault(field.table_id, []).append(field)

        table_items = []
        for table in tables:
            table_fields = fields_by_table.get(table.id, [])
            fields_data = [
                {
                    "fieldName": field.field_name,
                    "field_name": field.field_name,
                    "fieldType": field.field_type or "",
                    "field_type": field.field_type or "",
                    "fieldComment": field.custom_comment or field.field_comment or "",
                    "field_comment": field.custom_comment or field.field_comment or "",
                }
                for field in table_fields
            ]
            table_items.append({"table": table, "fields": fields_data})

        DatasourceService._compute_and_save_table_embeddings_batch(session, table_items)
        session.commit()

        return {"tables": len(tables)}


def generate_embedding_sync(text_value: str) -> list[float] | None:
    import asyncio

    from services.embedding_service import generate_embedding

    loop = None
    should_close_loop = False
    try:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                raise RuntimeError("Event loop is closed")
        except (RuntimeError, AttributeError):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            should_close_loop = True

        return loop.run_until_complete(generate_embedding(text_value))
    finally:
        if should_close_loop and loop and not loop.is_closed():
            loop.close()


def vector_literal(embedding: list[float] | None) -> str | None:
    if not embedding:
        return None
    return "[" + ",".join(map(str, embedding)) + "]"


def load_bird_training_examples(
    dataset_path: Path,
    include_evidence: bool = True,
) -> dict[str, list[dict[str, str]]]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    examples_by_db: dict[str, list[dict[str, str]]] = {}
    for item in data:
        db_id = item.get("db_id")
        question = item.get("question") or ""
        sql = item.get("SQL") or ""
        if not db_id or not question or not sql:
            continue
        if include_evidence and item.get("evidence"):
            question = f"{question}\nEvidence: {item['evidence']}"
        examples_by_db.setdefault(db_id, []).append(
            {
                "question": question,
                "sql": sql,
            }
        )
    return examples_by_db


def import_training_examples(
    app_conn,
    datasource_by_schema: dict[str, int],
    dataset_path: Path,
    include_evidence: bool = True,
    oid: int = 1,
) -> dict[str, int]:
    examples_by_db = load_bird_training_examples(dataset_path, include_evidence)
    inserted = 0
    updated = 0
    skipped = 0

    for db_id, examples in examples_by_db.items():
        datasource_id = datasource_by_schema.get(db_id)
        if not datasource_id:
            skipped += len(examples)
            continue

        for example in examples:
            question = example["question"]
            embedding = vector_literal(generate_embedding_sync(question))
            params = {
                "oid": oid,
                "datasource": datasource_id,
                "question": question,
                "description": example["sql"],
                "embedding": embedding,
                "now": datetime.now(),
            }

            existing_id = app_conn.execute(
                sql_text(
                    """
                    SELECT id
                    FROM t_data_training
                    WHERE oid = :oid
                      AND datasource = :datasource
                      AND question = :question
                    LIMIT 1
                    """
                ),
                params,
            ).scalar_one_or_none()

            if existing_id:
                if embedding:
                    app_conn.execute(
                        sql_text(
                            """
                            UPDATE t_data_training
                            SET description = :description,
                                embedding = CAST(:embedding AS vector),
                                enabled = true
                            WHERE id = :id
                            """
                        ),
                        {**params, "id": existing_id},
                    )
                else:
                    app_conn.execute(
                        sql_text(
                            """
                            UPDATE t_data_training
                            SET description = :description,
                                enabled = true
                            WHERE id = :id
                            """
                        ),
                        {**params, "id": existing_id},
                    )
                updated += 1
                continue

            if embedding:
                app_conn.execute(
                    sql_text(
                        """
                        INSERT INTO t_data_training
                            (oid, datasource, create_time, question, description,
                             embedding, enabled)
                        VALUES
                            (:oid, :datasource, :now, :question, :description,
                             CAST(:embedding AS vector), true)
                        """
                    ),
                    params,
                )
            else:
                app_conn.execute(
                    sql_text(
                        """
                        INSERT INTO t_data_training
                            (oid, datasource, create_time, question, description,
                             enabled)
                        VALUES
                            (:oid, :datasource, :now, :question, :description,
                             true)
                        """
                    ),
                    params,
                )
            inserted += 1

    return {"inserted": inserted, "updated": updated, "skipped": skipped}


def ensure_owner_auth(app_conn, datasource_id: int, user_id: int) -> None:
    existing = app_conn.execute(
        sql_text(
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
            sql_text("UPDATE t_datasource_auth SET enable = true WHERE id = :id"),
            {"id": existing},
        )
        return

    app_conn.execute(
        sql_text(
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
    load_env_file(ROOT / args.env_file)

    app_database_uri = os.getenv("SQLALCHEMY_DATABASE_URI")
    if not args.dry_run and not app_database_uri:
        raise SystemExit("SQLALCHEMY_DATABASE_URI is required.")

    source = source_config()
    owner_id = int(env("BIRD_DATASOURCE_OWNER_ID", "1"))
    prefix = env("BIRD_DATASOURCE_PREFIX", "BIRD MiniDev")
    description_root = (
        Path(args.description_root)
        if args.description_root
        else Path(args.bird_root) / "dev_databases"
    )
    dev_tables_path = Path(args.dev_tables)
    allowlist = (
        {item.strip() for item in args.schemas.split(",") if item.strip()}
        if args.schemas
        else None
    )

    if args.metadata_source == "dev-tables":
        schemas = list_dev_table_schemas(dev_tables_path, allowlist)
        print(
            f"Found {len(schemas)} BIRD schema(s) in {dev_tables_path}: "
            f"{', '.join(schemas)}"
        )
        metadata = {
            schema: load_schema_metadata_from_dev_tables(
                dev_tables_path,
                schema,
                description_root,
            )
            for schema in schemas
        }
    else:
        with connect_source(source) as source_conn:
            schemas = list_schemas(source_conn, allowlist)
            print(f"Found {len(schemas)} BIRD schema(s): {', '.join(schemas)}")
            metadata = {}
            for schema in schemas:
                tables = load_schema_metadata(source_conn, schema, description_root)
                if tables:
                    metadata[schema] = tables

    if args.dry_run:
        for schema, tables in metadata.items():
            field_count = sum(len(table["fields"]) for table in tables)
            described_count = sum(
                1
                for table in tables
                for field in table["fields"]
                if field.get("field_comment")
            )
            print(
                f"DRY RUN {prefix} - {schema}: {len(tables)} tables, "
                f"{field_count} fields, {described_count} described fields"
            )
        return 0

    configured_datasources: list[tuple[int, str, str]] = []
    datasource_by_schema: dict[str, int] = {}
    engine = create_sqlalchemy_engine(app_database_uri)
    with engine.begin() as app_conn:
        ensure_embedding_schema(app_conn)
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
            configured_datasources.append((datasource_id, name, schema))
            datasource_by_schema[schema] = datasource_id
            field_count = sum(len(table["fields"]) for table in tables)
            described_count = sum(
                1
                for table in tables
                for field in table["fields"]
                if field.get("field_comment")
            )
            print(
                f"Configured datasource {datasource_id}: {name} "
                f"({len(tables)} tables, {field_count} fields, "
                f"{described_count} described fields)"
            )

    if not args.skip_embeddings:
        for datasource_id, name, _schema in configured_datasources:
            counts = recalculate_datasource_embeddings(datasource_id)
            print(
                f"Recalculated embeddings for datasource {datasource_id}: {name} "
                f"({counts['tables']} tables)"
            )

    if args.import_training_examples:
        with engine.begin() as app_conn:
            result = import_training_examples(
                app_conn=app_conn,
                datasource_by_schema=datasource_by_schema,
                dataset_path=Path(args.training_dataset),
                include_evidence=not args.no_training_evidence,
            )
            print(
                "Imported BIRD training examples: "
                f"{result['inserted']} inserted, "
                f"{result['updated']} updated, "
                f"{result['skipped']} skipped"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
