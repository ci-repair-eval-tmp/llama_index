"""Unit tests that do not require a running ParadeDB instance."""

import asyncio
from types import SimpleNamespace

import pytest
from pgvector.sqlalchemy import HALFVEC
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore


def _make_store(**overrides):
    params = {
        "connection_string": "postgresql+psycopg2://user:pass@localhost:5432/db",
        "async_connection_string": "postgresql+asyncpg://user:pass@localhost:5432/db",
        "table_name": "unit_test",
        "schema_name": "paradedb",
        "hybrid_search": True,
        "embed_dim": 4,
        "perform_setup": False,
    }
    params.update(overrides)
    return ParadeDBVectorStore.from_params(**params)


class _FakeSession:
    def __init__(self, error=None):
        self.error = error
        self.executed = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def begin(self):
        return self

    def execute(self, statement):
        if self.error is not None:
            raise self.error
        self.executed.append(statement)
        return self

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class _FakeRow:
    node_id = "node-1"
    text = "hello world"
    metadata_ = {"key": "value"}
    rank = 0.75

    def _asdict(self):
        return {
            "id": 1,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
            "extra": "kept",
        }


class _FakeResult:
    def all(self):
        return [_FakeRow()]


class _FakeSessionWithResult(_FakeSession):
    def execute(self, statement):
        self.executed.append(statement)
        return _FakeResult()


class _FakeAsyncSession(_FakeSessionWithResult):
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, statement):
        self.executed.append(statement)
        return _FakeResult()


def test_get_bm25_data_model_defaults():
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "public",
        True,
        "english",
        False,
        embed_dim=4,
    )

    table = model.__table__
    assert table.name == "data_docs"
    assert table.schema == "public"
    assert set(table.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    assert table.c.text.nullable is False
    assert "docs_idx_1" in {index.name for index in table.indexes}


def test_get_bm25_data_model_halfvec_jsonb_and_indexed_metadata():
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "public",
        True,
        "english",
        True,
        embed_dim=8,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text")},
    )

    table = model.__table__
    assert isinstance(table.c.metadata_.type, JSONB)
    assert isinstance(table.c.embedding.type, HALFVEC)
    assert "docs_idx_category_text" in {index.name for index in table.indexes}


def test_get_bm25_data_model_rejects_invalid_metadata_type():
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "docs",
            "public",
            True,
            "english",
            False,
            indexed_metadata_keys={("category", "not-a-type")},
        )


def test_from_params_builds_connection_strings_and_bm25_model():
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="db",
        user="user",
        password="pass",
        table_name="Unit_Table",
        schema_name="ParadeDB",
        hybrid_search=True,
        embed_dim=4,
        perform_setup=False,
    )

    assert store.connection_string == "postgresql+psycopg2://user:pass@localhost:5432/db"
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://user:pass@localhost:5432/db"
    )
    assert store.table_name == "unit_table"
    assert store.schema_name == "paradedb"
    assert store.use_bm25 is True
    assert store._table_class.__tablename__ == "data_unit_table"
    assert store._table_class.__table__.schema == "paradedb"
    assert store.class_name() == "ParadeDBVectorStore"


def test_from_params_supports_halfvec_and_jsonb():
    store = _make_store(use_halfvec=True, use_jsonb=True)

    assert store.use_halfvec is True
    assert store.use_jsonb is True
    assert store._table_class.__tablename__ == "data_unit_test"


def test_build_sparse_query_uses_bm25_sql():
    store = _make_store()
    filters = MetadataFilters(
        filters=[MetadataFilter(key="category", value="docs")]
    )

    statement = store._build_sparse_query("who's the (fox)?", 3, filters)

    assert "paradedb.score(id)" in str(statement)
    assert statement._bindparams["query"].value == "who s the  fox"
    assert statement._bindparams["limit"].value == 3


def test_build_sparse_query_requires_query_string():
    store = _make_store()

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 3)


def test_build_sparse_query_falls_back_to_pgvector(monkeypatch):
    marker = object()
    monkeypatch.setattr(
        PGVectorStore,
        "_build_sparse_query",
        lambda self, query_str=None, limit=10, metadata_filters=None, **kwargs: marker,
    )
    store = _make_store()
    store.use_bm25 = False

    assert store._build_sparse_query("fox", 3) is marker


def test_create_extension_creates_pg_search(monkeypatch):
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_extension()

    assert session.executed
    assert "pg_search" in str(session.executed[0])
    assert session.committed is True


def test_create_extension_handles_missing_pg_search(monkeypatch, caplog):
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)
    store = _make_store()
    session = _FakeSession(error=RuntimeError("extension unavailable"))
    store._session = lambda: session

    store._create_extension()

    assert "pg_search extension not created" in caplog.text
    assert session.committed is False


def test_create_bm25_index_executes_ddl():
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_bm25_index()

    assert session.executed
    ddl = str(session.executed[0])
    assert "USING bm25" in ddl
    assert "data_unit_test_bm25_idx" in ddl
    assert "ON paradedb.data_unit_test" in ddl
    assert session.committed is True


def test_create_bm25_index_rolls_back_and_reraises():
    store = _make_store()
    session = _FakeSession(error=RuntimeError("index failed"))
    store._session = lambda: session

    with pytest.raises(RuntimeError, match="index failed"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index(monkeypatch):
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )
    calls = []
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("called"),
    )
    store = _make_store(perform_setup=True)

    store._initialize()

    assert calls == ["called"]


def test_initialize_warns_when_bm25_index_fails(monkeypatch, caplog):
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )

    def _fail(self):
        raise RuntimeError("index failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _fail)
    store = _make_store(perform_setup=True)
    store.initialization_fail_on_error = False

    store._initialize()

    assert "Error creating BM25 index" in caplog.text


def test_initialize_can_fail_on_bm25_index_error(monkeypatch):
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )

    def _fail(self):
        raise RuntimeError("index failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _fail)
    store = _make_store(perform_setup=True)
    store.initialization_fail_on_error = True

    with pytest.raises(RuntimeError, match="index failed"):
        store._initialize()


def test_sparse_query_with_rank_returns_embedding_rows():
    store = _make_store()
    session = _FakeSessionWithResult()
    store._session = lambda: session

    rows = store._sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
    assert rows[0].similarity == 0.75
    assert rows[0].custom_fields == {"extra": "kept"}


def test_sparse_query_with_rank_falls_back_to_pgvector(monkeypatch):
    marker = [SimpleNamespace(node_id="fallback")]
    monkeypatch.setattr(
        PGVectorStore,
        "_sparse_query_with_rank",
        lambda self, query_str=None, limit=10, metadata_filters=None: marker,
    )
    store = _make_store()
    store.use_bm25 = False

    assert store._sparse_query_with_rank("fox", 2) is marker


def test_async_sparse_query_with_rank_returns_embedding_rows():
    store = _make_store()
    session = _FakeAsyncSession()
    store._async_session = lambda: session

    rows = asyncio.run(store._async_sparse_query_with_rank("fox", 2))

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
    assert rows[0].custom_fields == {"extra": "kept"}


def test_async_sparse_query_with_rank_falls_back_to_pgvector(monkeypatch):
    marker = [SimpleNamespace(node_id="fallback")]

    async def _fallback(self, query_str=None, limit=10, metadata_filters=None):
        return marker

    monkeypatch.setattr(PGVectorStore, "_async_sparse_query_with_rank", _fallback)
    store = _make_store()
    store.use_bm25 = False

    assert asyncio.run(store._async_sparse_query_with_rank("fox", 2)) is marker
