#!/usr/bin/env python3
"""Register BIRD Mini Dev PostgreSQL schemas as Aix-DB datasources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests


DEFAULT_DATASET = (
    "/workspace/zzh/data/bird_mini_dev/minidev/minidev/MINIDEV/"
    "mini_dev_postgresql.json"
)
DEFAULT_OUTPUT = "/workspace/env/aixdb_runs/bird_mini_dev/datasources.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8088")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="123456")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--pg-host", default="127.0.0.1")
    parser.add_argument("--pg-port", type=int, default=5432)
    parser.add_argument("--pg-user", default="postgres")
    parser.add_argument("--pg-password", default="")
    parser.add_argument("--pg-database", default="bird")
    parser.add_argument(
        "--name-prefix",
        default="bird-mini-dev",
        help="Datasource name prefix. Final name is '<prefix>-<db_id>'.",
    )
    return parser.parse_args()


def post_json(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    timeout: int = 120,
) -> dict[str, Any]:
    response = session.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if data.get("code") != 200:
        raise RuntimeError(f"API failed: {url} -> {data}")
    return data


def main() -> None:
    args = parse_args()
    base_url = args.base_url.rstrip("/")

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    db_ids = sorted({item["db_id"] for item in dataset})

    session = requests.Session()
    login = post_json(
        session,
        f"{base_url}/user/login",
        {"username": args.username, "password": args.password},
        timeout=20,
    )
    session.headers.update(
        {
            "Authorization": f"Bearer {login['data']['token']}",
            "Content-Type": "application/json",
        }
    )

    existing_resp = session.get(f"{base_url}/datasource/list", timeout=30)
    existing_resp.raise_for_status()
    existing = existing_resp.json()
    if existing.get("code") != 200:
        raise RuntimeError(f"List datasources failed: {existing}")
    by_name = {item["name"]: item for item in existing.get("data", [])}

    mapping: dict[str, int] = {}
    for db_id in db_ids:
        name = f"{args.name_prefix}-{db_id}"
        conf = {
            "host": args.pg_host,
            "port": args.pg_port,
            "username": args.pg_user,
            "password": args.pg_password,
            "database": args.pg_database,
            "dbSchema": db_id,
            "timeout": 30,
            "extraJdbc": f"options=-csearch_path%3D{db_id}",
        }
        conf_json = json.dumps(conf, ensure_ascii=False)

        check = post_json(
            session,
            f"{base_url}/datasource/check",
            {"type": "pg", "configuration": conf_json},
            timeout=60,
        )
        if not check["data"].get("connected"):
            raise RuntimeError(f"Datasource check failed for {db_id}: {check}")

        tables_resp = post_json(
            session,
            f"{base_url}/datasource/getTablesByConf",
            {"type": "pg", "configuration": conf_json},
            timeout=60,
        )
        tables = tables_resp["data"]
        if not tables:
            raise RuntimeError(f"No tables found for schema {db_id}")

        if name in by_name:
            ds_id = by_name[name]["id"]
            post_json(
                session,
                f"{base_url}/datasource/update",
                {
                    "id": ds_id,
                    "name": name,
                    "description": f"BIRD Mini Dev PostgreSQL schema {db_id}",
                    "type": "pg",
                    "type_name": "PostgreSQL",
                    "configuration": conf_json,
                },
                timeout=60,
            )
        else:
            add = post_json(
                session,
                f"{base_url}/datasource/add",
                {
                    "name": name,
                    "description": f"BIRD Mini Dev PostgreSQL schema {db_id}",
                    "type": "pg",
                    "type_name": "PostgreSQL",
                    "configuration": conf_json,
                    "tables": tables,
                },
                timeout=180,
            )
            ds_id = add["data"]["id"]

        post_json(
            session,
            f"{base_url}/datasource/syncTables/{ds_id}",
            {"tables": tables, "is_select_all": True},
            timeout=180,
        )
        mapping[db_id] = int(ds_id)
        print(f"{db_id}: datasource_id={ds_id}, tables={len(tables)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote datasource mapping: {output}")


if __name__ == "__main__":
    main()
