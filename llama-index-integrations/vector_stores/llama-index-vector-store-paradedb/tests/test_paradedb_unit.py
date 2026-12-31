"""Offline unit tests for the ParadeDB vector store.

The integration tests in ``test_paradedb.py`` require a live ParadeDB
PostgreSQL instance and are skipped in CI environments that do not provide
one.  The tests below only exercise code paths that never open a database
connection (model construction, BM25 query building and the DDL helpers run
against an in-memory fake session) so the package keeps meaningful coverage
without a database.
"""

from typing import Any, List

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import (
    ExactMatchFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model


PARAMS = {
    "host": "localhost",
    "user": "postgres",
    "password": "mark90",
    "port": 5432,
}


class _FakeSession:
    """Minimal stand-in for a SQLAlchemy session used by the DDL helpers."""

    def __init__(self) -> None:
        self.executed: List[Any] = []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any) -> None:
        self.executed.append(statement)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


class _FailingSession(_FakeSession):
    def execute(self, statement: Any) -> None:
        raise RuntimeError("database unavailable")


def _make_store(**overrides: Any) -> ParadeDBVectorStore:
    params: dict = {
        **PARAMS,
        "database": "test_vector_db",
        "table_name": "lorem_ipsum",
        "schema_name": "paradedb",
        "embed_dim": 2,
        "perform_setup": False,
    }
    params.update(overrides)
    return ParadeDBVectorStore.from_params(**params)


def test_class_name() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    assert pg.class_name() == "ParadeDBVectorStore"
    assert isinstance(pg, ParadeDBVectorStore)


def test_defaults() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    assert pg.use_bm25 is True
    assert pg.hybrid_search is True
    assert pg.perform_setup is False
    assert pg.embed_dim == 2
    assert pg.table_name == "lorem_ipsum"
    assert pg.schema_name == "paradedb"
    assert pg.text_search_config == "english"
    assert pg.client is None


def test_name_defaults() -> None:
    pg = _make_store(
        use_bm25=True, hybrid_search=True, schema_name=None, table_name=None
    )
    assert pg.schema_name == "paradedb"
    assert pg.table_name == "llamaindex"


def test_bm25_table_model_created() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    assert pg._table_class.__tablename__ == "data_lorem_ipsum"
    assert hasattr(pg._table_class, "text")
    assert hasattr(pg._table_class, "embedding")
    assert hasattr(pg._table_class, "metadata_")
    assert hasattr(pg._table_class, "node_id")


def test_from_params_builds_connection_strings() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    sync_url = str(pg.connection_string)
    async_url = str(pg.async_connection_string)
    assert sync_url.startswith("postgresql+psycopg2://")
    assert "@localhost:5432/test_vector_db" in sync_url
    assert async_url.startswith("postgresql+asyncpg://")
    assert "@localhost:5432/test_vector_db" in async_url


def test_explicit_connection_strings_are_preserved() -> None:
    pg = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://user:pass@db:5432/mydb",
        async_connection_string="postgresql+asyncpg://user:pass@db:5432/mydb",
        table_name="docs",
        schema_name="paradedb",
        hybrid_search=True,
        use_bm25=True,
        embed_dim=2,
        perform_setup=False,
    )
    sync_url = str(pg.connection_string)
    async_url = str(pg.async_connection_string)
    assert sync_url.startswith("postgresql+psycopg2://")
    assert "@db:5432/mydb" in sync_url
    assert async_url.startswith("postgresql+asyncpg://")
    assert "@db:5432/mydb" in async_url
    assert pg._table_class.__tablename__ == "data_docs"


def test_direct_constructor() -> None:
    pg = ParadeDBVectorStore(
        connection_string="postgresql+psycopg2://user:pass@db:5432/mydb",
        async_connection_string="postgresql+asyncpg://user:pass@db:5432/mydb",
        table_name="docs",
        schema_name="paradedb",
        hybrid_search=True,
        use_bm25=True,
        embed_dim=2,
        perform_setup=False,
    )
    assert pg.class_name() == "ParadeDBVectorStore"
    assert pg.table_name == "docs"
    assert pg._table_class.__tablename__ == "data_docs"
    assert pg.client is None


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "lorem_ipsum",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
    )
    assert model.__tablename__ == "data_lorem_ipsum"


def test_get_bm25_data_model_halfvec_jsonb() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "lorem_ipsum",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
        use_jsonb=True,
        use_halfvec=True,
    )
    assert model.__tablename__ == "data_lorem_ipsum"


def test_get_bm25_data_model_indexed_metadata() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "lorem_ipsum",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
        indexed_metadata_keys={("test_text", "text"), ("test_int", "int")},
    )
    assert model.__tablename__ == "data_lorem_ipsum"


def test_get_bm25_data_model_invalid_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "lorem_ipsum",
            "paradedb",
            True,
            "english",
            False,
            embed_dim=2,
            indexed_metadata_keys={("bad", "not-a-real-type")},
        )


def test_build_sparse_query_bm25() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    stmt = pg._build_sparse_query("who is the fox?", 2)
    sql = str(stmt)
    assert "paradedb.score" in sql
    assert "text @@@ :query" in sql
    assert "ORDER BY rank DESC" in sql
    assert "LIMIT :limit" in sql


def test_build_sparse_query_special_characters() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    stmt = pg._build_sparse_query("   who' &..s |     (the): <-> **fox**?!!!", 2)
    params = stmt.compile().params
    assert params["limit"] == 2
    assert "fox" in params["query"]


def test_build_sparse_query_requires_query_str() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    with pytest.raises(ValueError):
        pg._build_sparse_query(None, 2)


def test_build_sparse_query_with_metadata_filters() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    filters = MetadataFilters(
        filters=[ExactMatchFilter(key="test_key", value="test_value")]
    )
    stmt = pg._build_sparse_query("fox", 2, filters)
    assert "paradedb.score" in str(stmt)


def test_initialize_without_setup() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    pg._initialize()
    assert pg._is_initialized is True
    assert pg.client is not None


def test_create_extension_uses_pg_search() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    session = _FakeSession()
    pg._session = lambda: session
    pg._create_extension()
    assert session.executed


def test_create_extension_swallows_errors() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    # The parent extension is created first; only the pg_search statement fails.
    sessions = iter([_FakeSession(), _FailingSession()])
    pg._session = lambda: next(sessions)
    pg._create_extension()


def test_create_bm25_index() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    session = _FakeSession()
    pg._session = lambda: session
    pg._create_bm25_index()
    assert session.executed


def test_create_bm25_index_reraises_errors() -> None:
    pg = _make_store(use_bm25=True, hybrid_search=True)
    pg._session = _FailingSession
    with pytest.raises(RuntimeError):
        pg._create_bm25_index()
