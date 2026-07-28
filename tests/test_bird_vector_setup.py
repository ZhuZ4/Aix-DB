import importlib
import sys
import types
from pathlib import Path

import pytest


BIRD_ROOT = Path("/workspace/zzh/data/bird_mini_dev/minidev/minidev/MINIDEV")


def load_bird_config_module(monkeypatch):
    if "psycopg2" not in sys.modules:
        monkeypatch.setitem(sys.modules, "psycopg2", types.ModuleType("psycopg2"))

    if "dotenv" not in sys.modules:
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, "dotenv", dotenv)

    if "sqlalchemy" not in sys.modules:
        sqlalchemy = types.ModuleType("sqlalchemy")
        sqlalchemy.create_engine = lambda *args, **kwargs: None
        sqlalchemy.text = lambda value: value
        monkeypatch.setitem(sys.modules, "sqlalchemy", sqlalchemy)

    return importlib.import_module("scripts.configure_bird_datasources")


def test_bird_database_description_is_loaded(monkeypatch):
    description_root = BIRD_ROOT / "dev_databases"
    if not description_root.exists():
        pytest.skip("BIRD mini-dev data is not available")

    module = load_bird_config_module(monkeypatch)
    descriptions = module.load_bird_column_descriptions(
        description_root, "california_schools"
    )

    assert set(descriptions) == {"frpm", "satscores", "schools"}
    assert module.lookup_bird_column_comment(
        descriptions, "schools", "NCESDist"
    ).startswith("National Center")
    assert "school name" in module.lookup_bird_column_comment(
        descriptions, "satscores", "sname"
    )


def test_dev_tables_metadata_is_loaded_with_descriptions(monkeypatch):
    dev_tables = BIRD_ROOT / "dev_tables.json"
    description_root = BIRD_ROOT / "dev_databases"
    if not dev_tables.exists() or not description_root.exists():
        pytest.skip("BIRD mini-dev data is not available")

    module = load_bird_config_module(monkeypatch)
    schemas = module.list_dev_table_schemas(dev_tables, {"california_schools"})
    metadata = module.load_schema_metadata_from_dev_tables(
        dev_tables,
        "california_schools",
        description_root,
    )

    assert schemas == ["california_schools"]
    schools = next(
        table for table in metadata if table["table_name"].lower() == "schools"
    )
    nces_dist = next(
        field for field in schools["fields"] if field["field_name"] == "NCESDist"
    )
    assert nces_dist["field_type"] == "text"
    assert "National Center" in nces_dist["field_comment"]


def test_bird_training_examples_are_grouped_by_db(monkeypatch):
    dataset = BIRD_ROOT / "mini_dev_postgresql.json"
    if not dataset.exists():
        pytest.skip("BIRD mini-dev data is not available")

    module = load_bird_config_module(monkeypatch)
    examples = module.load_bird_training_examples(dataset)

    assert sum(len(items) for items in examples.values()) == 500
    assert "Evidence:" in examples["debit_card_specializing"][0]["question"]
    assert examples["debit_card_specializing"][0]["sql"].lower().startswith("select")
