import sqlite3

import pytest

from agent.text2sql.template.template_loader import TemplateLoader
from common.datasource_util import DB, ConnectType, DatasourceConnectionUtil
from common.sql_security import validate_read_only_sql


@pytest.fixture
def sqlite_config(tmp_path, monkeypatch):
    database_path = tmp_path / "bird_fixture.sqlite"
    with sqlite3.connect(database_path) as connection:
        connection.executescript("""
            CREATE TABLE schools (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL
            );
            CREATE TABLE scores (
                school_id INTEGER NOT NULL,
                score REAL,
                FOREIGN KEY (school_id) REFERENCES schools(id)
            );
            INSERT INTO schools (id, name) VALUES (1, 'Example School');
            INSERT INTO scores (school_id, score) VALUES (1, 95.5);
            """)

    monkeypatch.setenv("SQLITE_ALLOWED_ROOT", str(tmp_path))
    return {
        "database": "bird_fixture",
        "filePath": str(database_path),
        "readOnly": True,
        "timeout": 5,
    }


def test_sqlite_is_a_sqlalchemy_datasource(sqlite_config):
    assert DB.get_db("sqlite").connect_type == ConnectType.sqlalchemy
    uri = DatasourceConnectionUtil.build_connection_uri("sqlite", sqlite_config)
    assert uri.startswith("sqlite+pysqlite:///file:")
    assert "mode=ro" in uri

    connected, error = DatasourceConnectionUtil.test_connection("sqlite", sqlite_config)
    assert connected is True
    assert error == ""


def test_sqlite_metadata_and_read_only_query(sqlite_config):
    tables = DatasourceConnectionUtil.get_tables("sqlite", sqlite_config)
    assert {table["tableName"] for table in tables} == {"schools", "scores"}

    fields = DatasourceConnectionUtil.get_fields("sqlite", sqlite_config, "schools")
    assert [field["fieldName"] for field in fields] == ["id", "name"]

    rows = DatasourceConnectionUtil.execute_query(
        "sqlite", sqlite_config, 'SELECT "name" FROM "schools"'
    )
    assert rows == [{"name": "Example School"}]

    with pytest.raises(Exception):
        DatasourceConnectionUtil.execute_query(
            "sqlite", sqlite_config, "CREATE TABLE forbidden (id INTEGER)"
        )


def test_sqlite_path_must_stay_inside_allowed_root(sqlite_config, tmp_path):
    outside_path = tmp_path.parent / "outside.sqlite"
    outside_path.touch()
    outside_config = {**sqlite_config, "filePath": str(outside_path)}

    with pytest.raises(ValueError, match="允许目录"):
        DatasourceConnectionUtil.build_connection_uri("sqlite", outside_config)


def test_sqlite_dialect_template_and_security():
    template = TemplateLoader.load_sql_template("sqlite")["template"]
    assert "SQLite" in template["other_rule"]
    assert "strftime" in template["other_rule"]

    allowed, error = validate_read_only_sql(
        'WITH data AS (SELECT 1 AS "value") SELECT "value" FROM data',
        dialect="sqlite",
    )
    assert allowed is True
    assert error is None
