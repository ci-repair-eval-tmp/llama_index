"""Unit tests for ParadeDB that do not require a running PostgreSQL server."""

import asyncio
from collections import namedtuple
from typing import Any, Dict, List, Optional
from unittest import mock

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb.base import (
    ParadeDBVectorStore,
    get_bm25_data_model,
)
from llama_index.vector_stores.postgres.base import DBEmbeddingRow, PGVectorStore


CONNECTION_STRING = "postgresql+psycopg2://user:password@localhost:5432/test"
ASYNC_CONNECTION_STRING = "postgresql+asyncpg://user:password@localhost:5432/test"


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    """Create a store without connecting to a database."""
    params: Dict[str, Any] = {
        "connection_string": CONNECTION_STRING,
        "async_connection_string": ASYNC_CONNECTION_STRING,
        "table_name": "unit_test",
        "schema_name": "paradedb",
        "embed_dim": 2,
        "perform_setup": False,
        "use_bm25": True,
    }
    params.update(kwargs)
    return ParadeDBVectorStore(**params)


class _FakeResult:
    def __init__(self, rows: Optional[List[Any]] = None) -> None:
        self._rows = rows or []

    def all(self) -> List[Any]:
        return self._rows

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None


class _FakeSession:
    def __init__(
        self,
        result: Optional[_FakeResult] = None,
        execute_error: Optional[Exception] = None,
    ) -> None:
        self.result = result or _FakeResult()
        self.execute_error = execute_error
        self.executed: List[Any] = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any, *args: Any, **kwargs: Any) -> _FakeResult:
        if self.execute_error is not None:
            raise self.execute_error
        self.executed.append(statement)
        return self.result

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class _FakeAsyncSession:
    def __init__(
        self,
        result: Optional[_FakeResult] = None,
        execute_error: Optional[Exception] = None,
    ) -> None:
        self.result = result or _FakeResult()
        self.execute_error = execute_error
        self.executed: List[Any] = []
        self.committed = False

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> _FakeResult:
        if self.execute_error is not None:
            raise self.execute_error
        self.executed.append(statement)
        return self.result

    async def commit(self) -> None:
        self.committed = True


def test_get_bm25_data_model() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "unit_model",
        "paradedb",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=True,
        embed_dim=2,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text"), ("score", "float")},
    )

    assert model.__tablename__ == "data_unit_model"
    assert model.__name__ == "Dataunit_model"


def test_get_bm25_data_model_rejects_invalid_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "invalid_model",
            "paradedb",
            hybrid_search=False,
            text_search_config="english",
            cache_okay=False,
            indexed_metadata_keys={("category", "not-a-postgres-type")},
        )


def test_store_can_be_created_without_a_database() -> None:
    store = _make_store()

    assert isinstance(store, ParadeDBVectorStore)
    assert store.class_name() == "ParadeDBVectorStore"
    assert store.table_name == "unit_test"
    assert store.schema_name == "paradedb"
    assert store.use_bm25 is True
    assert store._table_class.__tablename__ == "data_unit_test"


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        host="db.example.com",
        port=5432,
        database="documents",
        user="reader",
        password="secret",
        table_name="documents",
        schema_name="paradedb",
        embed_dim=2,
        perform_setup=False,
    )

    assert "reader" in store.connection_string
    assert "db.example.com" in store.connection_string
    assert "asyncpg" in store.async_connection_string
    assert store.use_bm25 is True


def test_build_sparse_query_cleans_the_query() -> None:
    store = _make_store()

    stmt = store._build_sparse_query(
        "who's (the) fox?",
        limit=3,
        metadata_filters=mock.Mock(),
    )

    assert stmt is not None
    assert "paradedb.score" in str(stmt)


def test_build_sparse_query_requires_a_query_string() -> None:
    store = _make_store()

    with pytest.raises(ValueError, match="query_str"):
        store._build_sparse_query(None, limit=3)


def test_build_sparse_query_delegates_when_bm25_is_disabled(monkeypatch) -> None:
    store = _make_store()
    store.use_bm25 = False
    sentinel = object()

    def fake_build_sparse_query(*args: Any, **kwargs: Any) -> object:
        return sentinel

    monkeypatch.setattr(PGVectorStore, "_build_sparse_query", fake_build_sparse_query)

    assert store._build_sparse_query("fox", limit=3) is sentinel


def test_sparse_query_with_rank(monkeypatch) -> None:
    store = _make_store()
    row_type = namedtuple(
        "SparseRow", ["id", "node_id", "text", "metadata_", "rank", "extra"]
    )
    row = row_type(1, "node-1", "the fox", {"source": "test"}, 0.75, "custom")
    session = _FakeSession(result=_FakeResult([row]))
    monkeypatch.setattr(store, "_session", lambda: session, raising=False)

    results = store._sparse_query_with_rank("fox", limit=1)

    assert results == [
        DBEmbeddingRow(
            node_id="node-1",
            text="the fox",
            metadata={"source": "test"},
            custom_fields={"extra": "custom"},
            similarity=0.75,
        )
    ]
    assert session.executed


def test_sparse_query_with_rank_delegates_when_bm25_is_disabled(monkeypatch) -> None:
    store = _make_store()
    store.use_bm25 = False
    sentinel = [object()]

    def fake_sparse_query(*args: Any, **kwargs: Any) -> List[Any]:
        return sentinel

    monkeypatch.setattr(PGVectorStore, "_sparse_query_with_rank", fake_sparse_query)

    assert store._sparse_query_with_rank("fox", limit=1) is sentinel


def test_async_sparse_query_with_rank(monkeypatch) -> None:
    store = _make_store()
    row_type = namedtuple(
        "AsyncSparseRow", ["id", "node_id", "text", "metadata_", "rank", "extra"]
    )
    row = row_type(1, "node-1", "the fox", {}, 0.5, "custom")
    session = _FakeAsyncSession(result=_FakeResult([row]))
    monkeypatch.setattr(store, "_async_session", lambda: session, raising=False)

    results = asyncio.run(store._async_sparse_query_with_rank("fox", limit=1))

    assert results == [
        DBEmbeddingRow(
            node_id="node-1",
            text="the fox",
            metadata={},
            custom_fields={"extra": "custom"},
            similarity=0.5,
        )
    ]
    assert session.executed


def test_async_sparse_query_with_rank_delegates_when_bm25_is_disabled(
    monkeypatch,
) -> None:
    store = _make_store()
    store.use_bm25 = False
    sentinel = [object()]

    async def fake_async_sparse_query(*args: Any, **kwargs: Any) -> List[Any]:
        return sentinel

    monkeypatch.setattr(
        PGVectorStore, "_async_sparse_query_with_rank", fake_async_sparse_query
    )

    assert (
        asyncio.run(store._async_sparse_query_with_rank("fox", limit=1)) is sentinel
    )


def test_create_extension(monkeypatch) -> None:
    store = _make_store()
    session = _FakeSession()
    monkeypatch.setattr(store, "_session", lambda: session, raising=False)
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    store._create_extension()

    assert session.executed
    assert session.committed


def test_create_extension_ignores_pg_search_errors(monkeypatch) -> None:
    store = _make_store()
    session = _FakeSession(execute_error=RuntimeError("pg_search is unavailable"))
    monkeypatch.setattr(store, "_session", lambda: session, raising=False)
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    store._create_extension()

    assert not session.committed


def test_create_bm25_index(monkeypatch) -> None:
    store = _make_store()
    session = _FakeSession()
    monkeypatch.setattr(store, "_session", lambda: session, raising=False)

    store._create_bm25_index()

    assert session.executed
    assert session.committed


def test_create_bm25_index_rolls_back_and_raises(monkeypatch) -> None:
    store = _make_store()
    session = _FakeSession(execute_error=RuntimeError("index creation failed"))
    monkeypatch.setattr(store, "_session", lambda: session, raising=False)

    with pytest.raises(RuntimeError, match="index creation failed"):
        store._create_bm25_index()

    assert session.rolled_back


def test_initialize_creates_bm25_index(monkeypatch) -> None:
    store = _make_store()
    store.perform_setup = True
    store._is_initialized = False
    called = []

    def fake_parent_initialize(self: Any) -> None:
        self._is_initialized = True

    monkeypatch.setattr(PGVectorStore, "_initialize", fake_parent_initialize)
    monkeypatch.setattr(
        ParadeDBVectorStore, "_create_bm25_index", lambda self: called.append(self)
    )

    store._initialize()

    assert store._is_initialized is True
    assert called == [store]


def test_initialize_can_surface_bm25_errors(monkeypatch) -> None:
    store = _make_store()
    store.perform_setup = True
    store.initialization_fail_on_error = True
    store._is_initialized = False

    def fake_parent_initialize(self: Any) -> None:
        self._is_initialized = True

    def fail_to_create_index(self: Any) -> None:
        raise RuntimeError("bm25 setup failed")

    monkeypatch.setattr(PGVectorStore, "_initialize", fake_parent_initialize)
    monkeypatch.setattr(
        ParadeDBVectorStore, "_create_bm25_index", fail_to_create_index
    )

    with pytest.raises(RuntimeError, match="bm25 setup failed"):
        store._initialize()
