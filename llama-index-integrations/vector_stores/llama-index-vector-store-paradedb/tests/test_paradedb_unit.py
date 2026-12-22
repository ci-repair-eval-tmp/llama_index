"""Unit tests for the ParadeDB vector store that do not require a live database."""

import asyncio
from typing import Any, List

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

PARAMS = {
    "host": "localhost",
    "port": 5432,
    "database": "test_vector_db",
    "user": "postgres",
    "password": "mark90",
}


class _FakeRow:
    """Minimal stand-in for the rows returned by SQLAlchemy."""

    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)

    def _asdict(self) -> dict:
        return dict(self.__dict__)


class _FakeResult:
    def __init__(self, rows: List[_FakeRow]) -> None:
        self._rows = rows

    def all(self) -> List[_FakeRow]:
        return list(self._rows)


class _FakeSession:
    """Synchronous session double used by the index/query helpers."""

    def __init__(self, result: Any = None, error: Any = None) -> None:
        self._result = result or _FakeResult([])
        self._error = error
        self.committed = False
        self.rolled_back = False
        self.statements = []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any) -> _FakeResult:
        self.statements.append(str(statement))
        if self._error is not None:
            raise self._error
        return self._result

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class _FakeAsyncSession:
    """Asynchronous session double used by the async sparse query helper."""

    def __init__(self, result: Any = None, error: Any = None) -> None:
        self._result = result or _FakeResult([])
        self._error = error
        self.committed = False
        self.rolled_back = False
        self.statements = []

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any) -> _FakeResult:
        self.statements.append(str(statement))
        if self._error is not None:
            raise self._error
        return self._result

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True


def _make_store(
    *,
    use_bm25: bool = True,
    hybrid_search: bool = False,
    perform_setup: bool = False,
    **kwargs: Any,
) -> ParadeDBVectorStore:
    return ParadeDBVectorStore.from_params(
        **PARAMS,
        table_name="lorem_ipsum",
        schema_name="public",
        use_bm25=use_bm25,
        hybrid_search=hybrid_search,
        perform_setup=perform_setup,
        embed_dim=2,
        **kwargs,
    )


def test_from_params_builds_bm25_table() -> None:
    store = _make_store(use_bm25=True)

    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.table_name == "lorem_ipsum"
    assert store.schema_name == "public"
    assert store.embed_dim == 2
    assert (
        store.connection_string
        == "postgresql+psycopg2://postgres:mark90@localhost:5432/test_vector_db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://postgres:mark90@localhost:5432/test_vector_db"
    )
    assert store.class_name() == "ParadeDBVectorStore"
    assert store.client is None
    assert store._table_class.__tablename__ == "data_lorem_ipsum"


def test_from_params_accepts_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://user:pass@db:5432/vector_db",
        async_connection_string="postgresql+asyncpg://user:pass@db:5432/vector_db",
        table_name="documents",
        use_bm25=False,
        perform_setup=False,
    )

    assert (
        store.connection_string
        == "postgresql+psycopg2://user:pass@db:5432/vector_db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://user:pass@db:5432/vector_db"
    )


def _make_tsvector_store() -> ParadeDBVectorStore:
    """Build a store backed by the parent PGVectorStore tsvector table model."""
    store = _make_store(use_bm25=True, hybrid_search=True)
    parent = PGVectorStore.from_params(
        **PARAMS,
        table_name="lorem_ipsum",
        schema_name="public",
        hybrid_search=True,
        perform_setup=False,
        embed_dim=2,
    )
    setattr(store, "_table_class", parent._table_class)
    store.use_bm25 = False
    return store


def test_get_bm25_data_model_with_options() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "custom_index",
        "custom_schema",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=True,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text")},
    )

    assert model.__tablename__ == "data_custom_index"
    assert model.__table_args__[-1] == {"schema": "custom_schema"}
    assert model.metadata_ is not None
    assert model.embedding is not None


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "custom_index",
            "custom_schema",
            hybrid_search=False,
            text_search_config="english",
            cache_okay=False,
            indexed_metadata_keys={("category", "unknown")},
        )


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store(use_bm25=True)

    statement = store._build_sparse_query("who's (the) fox?", 2)

    sql = str(statement)
    assert "text @@@ :query" in sql
    assert "paradedb.score(id)" in sql
    assert "LIMIT :limit" in sql


def test_build_sparse_query_requires_query_string_for_bm25() -> None:
    store = _make_store(use_bm25=True)

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_accepts_metadata_filters() -> None:
    store = _make_store(use_bm25=True)

    metadata_filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    statement = store._build_sparse_query("fox", 2, metadata_filters=metadata_filters)

    assert "text @@@ :query" in str(statement)


def test_build_sparse_query_falls_back_to_tsvector() -> None:
    store = _make_tsvector_store()

    statement = store._build_sparse_query("fox", 2)

    assert statement is not None
    assert "to_tsquery" in str(statement)


def test_create_extension_creates_pg_search(monkeypatch: Any) -> None:
    parent_calls = []
    monkeypatch.setattr(
        PGVectorStore, "_create_extension", lambda self: parent_calls.append(self)
    )
    store = _make_store()
    session = _FakeSession()
    setattr(store, "_session", lambda: session)

    store._create_extension()

    assert parent_calls == [store]
    assert session.committed is True
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in "".join(session.statements)


def test_create_extension_handles_missing_pg_search(monkeypatch: Any) -> None:
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)
    store = _make_store()
    setattr(
        store,
        "_session",
        lambda: _FakeSession(error=RuntimeError("pg_search unavailable")),
    )

    store._create_extension()


def test_create_bm25_index() -> None:
    store = _make_store()
    session = _FakeSession()
    setattr(store, "_session", lambda: session)

    store._create_bm25_index()

    assert session.committed is True
    assert "USING bm25" in "".join(session.statements)


def test_create_bm25_index_raises_on_error() -> None:
    store = _make_store()
    session = _FakeSession(error=RuntimeError("invalid index"))
    setattr(store, "_session", lambda: session)

    with pytest.raises(RuntimeError, match="invalid index"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index(monkeypatch: Any) -> None:
    parent_calls = []
    bm25_calls = []
    monkeypatch.setattr(
        PGVectorStore, "_initialize", lambda self: parent_calls.append(self)
    )
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: bm25_calls.append(self),
    )
    store = _make_store(perform_setup=True)
    setattr(store, "_is_initialized", False)

    store._initialize()

    assert parent_calls == [store]
    assert bm25_calls == [store]


def test_initialize_raises_when_configured(monkeypatch: Any) -> None:
    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def _raise(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("bm25 index failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _raise)
    store = _make_store(perform_setup=True)
    store.initialization_fail_on_error = True
    setattr(store, "_is_initialized", False)

    with pytest.raises(RuntimeError, match="bm25 index failed"):
        store._initialize()


def test_sparse_query_with_rank_uses_bm25() -> None:
    row = _FakeRow(
        id=1,
        node_id="node-1",
        text="hello",
        metadata_={"key": "value"},
        rank=0.75,
        extra="field",
    )
    session = _FakeSession(_FakeResult([row]))
    store = _make_store(use_bm25=True)
    setattr(store, "_session", lambda: session)

    result = store._sparse_query_with_rank("hello", 2)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].text == "hello"
    assert result[0].metadata == {"key": "value"}
    assert result[0].custom_fields == {"extra": "field"}
    assert result[0].similarity == 0.75


def test_sparse_query_with_rank_falls_back_to_tsvector() -> None:
    row = _FakeRow(
        id=1,
        node_id="node-1",
        text="hello",
        metadata_={"key": "value"},
        rank=0.5,
    )
    session = _FakeSession(_FakeResult([row]))
    store = _make_tsvector_store()
    setattr(store, "_session", lambda: session)

    result = store._sparse_query_with_rank("hello", 2)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].custom_fields == {}


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_uses_bm25() -> None:
    row = _FakeRow(
        id=1,
        node_id="node-1",
        text="hello",
        metadata_={"key": "value"},
        rank=0.75,
        extra="field",
    )
    session = _FakeAsyncSession(_FakeResult([row]))
    store = _make_store(use_bm25=True)
    setattr(store, "_async_session", lambda: session)

    result = await store._async_sparse_query_with_rank("hello", 2)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].custom_fields == {"extra": "field"}
    assert result[0].similarity == 0.75


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_falls_back_to_tsvector() -> None:
    row = _FakeRow(
        id=1,
        node_id="node-1",
        text="hello",
        metadata_={"key": "value"},
        rank=0.5,
    )
    session = _FakeAsyncSession(_FakeResult([row]))
    store = _make_tsvector_store()
    setattr(store, "_async_session", lambda: session)

    result = await store._async_sparse_query_with_rank("hello", 2)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].custom_fields == {}


def test_close_without_initialized_connection() -> None:
    store = _make_store()

    asyncio.run(store.close())

    assert store.client is None
