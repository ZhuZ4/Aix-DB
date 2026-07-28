#!/usr/bin/env python3
"""Run Aix-DB Text2SQL on BIRD Mini Dev through the backend SSE API."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

import psycopg2
import requests


DEFAULT_DATASET = (
    "/workspace/zzh/data/bird_mini_dev/minidev/minidev/MINIDEV/"
    "mini_dev_postgresql.json"
)
DEFAULT_OUTPUT_DIR = "/workspace/env/aixdb_runs/bird_mini_dev"
DEFAULT_DS_MAPPING = f"{DEFAULT_OUTPUT_DIR}/datasources.json"
DEFAULT_META_DSN = "postgresql://aix_db:1@127.0.0.1:5432/aix_db"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8088")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="123456")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--datasources", default=DEFAULT_DS_MAPPING)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--meta-dsn", default=DEFAULT_META_DSN)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--no-evidence", action="store_true")
    return parser.parse_args()


def post_json(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    timeout: int = 60,
) -> dict[str, Any]:
    response = session.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if data.get("code") != 200:
        raise RuntimeError(f"API failed: {url} -> {data}")
    return data


def consume_sse(response: requests.Response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    buffer = b""
    for chunk in response.iter_content(chunk_size=4096):
        if not chunk:
            continue
        buffer += chunk
        while b"\n\n" in buffer:
            event, buffer = buffer.split(b"\n\n", 1)
            text = event.decode("utf-8", errors="replace")
            data_lines = [
                line[5:].lstrip()
                for line in text.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                continue
            payload = "\n".join(data_lines).strip()
            if not payload:
                continue
            try:
                events.append(json.loads(payload))
            except json.JSONDecodeError:
                print(f"Warning: failed to parse SSE event: {payload[:160]!r}")
    return events


def fetch_sql_by_uuid(meta_dsn: str, run_uuid: str) -> str:
    with psycopg2.connect(meta_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT sql_statement
                FROM t_user_qa_record
                WHERE uuid = %s
                ORDER BY id DESC
                LIMIT 1
                """,
                (run_uuid,),
            )
            row = cur.fetchone()
            return (row[0] if row and row[0] else "").strip()


def main() -> None:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_all = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    selected = dataset_all[args.start : args.start + args.limit]
    ds_mapping = json.loads(Path(args.datasources).read_text(encoding="utf-8"))

    session = requests.Session()
    login = post_json(
        session,
        f"{base_url}/user/login",
        {"username": args.username, "password": args.password},
        timeout=20,
    )
    token = login["data"]["token"]

    predicted: dict[str, str] = {}
    gold_lines: list[str] = []
    diff_lines: list[str] = []
    details: list[dict[str, Any]] = []

    for local_idx, item in enumerate(selected):
        db_id = item["db_id"]
        datasource_id = ds_mapping.get(db_id)
        if not datasource_id:
            raise RuntimeError(f"No datasource_id for db_id={db_id}; run register script first")

        question = item["question"]
        if item.get("evidence") and not args.no_evidence:
            question = f"{question}\nEvidence: {item['evidence']}"

        run_uuid = f"bird-mini-dev-{item['question_id']}-{uuid.uuid4().hex[:8]}"
        payload = {
            "query": question,
            "qa_type": "DATABASE_QA",
            "uuid": run_uuid,
            "chat_id": f"bird-mini-dev-{int(time.time())}",
            "file_list": [],
            "datasource_id": datasource_id,
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        print(
            f"[{local_idx + 1}/{len(selected)}] qid={item['question_id']} "
            f"db={db_id} ds={datasource_id}"
        )
        with session.post(
            f"{base_url}/dify/get_answer",
            headers=headers,
            json=payload,
            stream=True,
            timeout=(10, args.request_timeout),
        ) as response:
            response.raise_for_status()
            events = consume_sse(response)

        sql = fetch_sql_by_uuid(args.meta_dsn, run_uuid)
        predicted[str(local_idx)] = f"{sql}\t----- bird -----\t{db_id}"
        gold_lines.append(f"{item['SQL']}\t{db_id}\n")
        diff_lines.append(
            json.dumps(
                {
                    "question_id": item["question_id"],
                    "db_id": db_id,
                    "difficulty": item.get("difficulty", ""),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        details.append(
            {
                "local_idx": local_idx,
                "question_id": item["question_id"],
                "db_id": db_id,
                "datasource_id": datasource_id,
                "uuid": run_uuid,
                "question": item["question"],
                "predicted_sql": sql,
                "gold_sql": item["SQL"],
                "events": len(events),
            }
        )
        print(f"  SQL: {sql or '<empty>'}")

    pred_path = output_dir / f"pred_start{args.start}_limit{len(selected)}.json"
    gold_path = output_dir / f"gold_start{args.start}_limit{len(selected)}.sql"
    diff_path = output_dir / f"diff_start{args.start}_limit{len(selected)}.jsonl"
    details_path = output_dir / f"details_start{args.start}_limit{len(selected)}.json"

    pred_path.write_text(json.dumps(predicted, ensure_ascii=False, indent=2), encoding="utf-8")
    gold_path.write_text("".join(gold_lines), encoding="utf-8")
    diff_path.write_text("".join(diff_lines), encoding="utf-8")
    details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote predictions: {pred_path}")
    print(f"Wrote gold subset:  {gold_path}")
    print(f"Wrote diff subset:  {diff_path}")
    print(f"Wrote details:      {details_path}")


if __name__ == "__main__":
    main()
