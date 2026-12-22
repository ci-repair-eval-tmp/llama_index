"""Database-free unit tests for the ParadeDB vector store.

The behavioural tests in ``test_paradedb.py`` need a live ParadeDB instance.
These tests exercise the parts of the implementation that do not require a
database, so that the package keeps meaningful test coverage in CI where no
ParadeDB service is available.
"""

import asyncio
from typing import Any, Dict, List, Optional

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore


class _FakeResult:
    def __init__(self, rows: Optional[List[Any]] = None) -> None:
        self._rows = rows or []

    def all(self) -> List[Any]:
        return self._rows


class _FakeRow:
    def __init__(
        self,
        node_id: str,
        text: str,
        metadata: Dict[str, Any],
        rank: float,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.node_id = node_id
        self.text = text
        self.metadata_ = metadata
        self.rank = rank
        self._extra_fields = extra_fields or {}

    def _asdict(self) -> Dict[str, Any]:
        data = {
            "id": 1,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
        }
        data.update(self._extra_fields)
        return data


class _FakeSession:
    def __init__(
        self, result: Optional[_FakeResult] = None, error: Optional[Exception] = None
    ) -> None:
        self._result = result or _FakeResult()
        self._error = error
        self.executed: List[str] = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any) -> _FakeResult:
        self.executed.append(str(statement))
        if self._error is not None:
            raise self._error
        return self._result

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class _FakeAsyncSession:
    def __init__(self, result: Optional[_FakeResult] = None) -> None:
        self._result = result or _FakeResult()
        self.executed: List[str] = []

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any) -> _FakeResult:
        self.executed.append(str(statement))
        return self._result


def _make_store(use_bm25: bool = True, **kwargs: Any) -> ParadeDBVectorStore:
    params: Dict[str, Any] = {
        "connection_string": "postgresql+psycopg2://user:pass@localhost:5432/db",
        "async_connection_string": "postgresql+asyncpg://user:pass@localhost:5432/db",
        "table_name": "docs",
        "schema_name": "paradedb",
        "embed_dim": 3,
        "perform_setup": False,
        "use_bm25": use_bm25,
    }
    params.update(kwargs)
    return ParadeDBVectorStore(**params)


def _fake_row() -> _FakeRow:
    return _FakeRow(
        node_id="node-1",
        text="hello world",
        metadata={"source": "unit-test"},
        rank=0.75,
        extra_fields={"extra": "value"},
    )


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=3,
    )

    assert model.__name__ == "Datadocs"
    assert model.__tablename__ == "data_docs"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }


def test_get_bm25_data_model_jsonb_halfvec_and_indexed_metadata() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=3,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("source", "text"), ("pages", "numeric")},
    )

    assert model.__tablename__ == "data_docs"
    assert "metadata_" in model.__table__.columns


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "docs",
            "paradedb",
            True,
            "english",
            False,
            indexed_metadata_keys={("source", "unsupported")},
        )


def test_paradedb_store_initialization() -> None:
    store = _make_store(indexed_metadata_keys={("source", "text")})

    assert store.class_name() == "ParadeDBVectorStore"
    assert store.schema_name == "paradedb"
    assert store.use_bm25 is True
    assert store._table_class.__tablename__ == "data_docs"


def test_paradedb_store_defaults_schema_name() -> None:
    store = _make_store(schema_name=None)

    assert store.schema_name == "paradedb"


def test_paradedb_store_without_bm25_uses_parent_table_model() -> None:
    store = _make_store(use_bm25=False)

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_docs"


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="db",
        user="user",
        password="pass",
        table_name="docs",
        embed_dim=3,
        perform_setup=False,
    )

    assert (
        store.connection_string
        == "postgresql+psycopg2://user:pass@localhost:5432/db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://user:pass@localhost:5432/db"
    )
    assert store.table_name == "docs"
    assert store.use_bm25 is True


def test_from_params_accepts_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://user:pass@localhost:5432/db",
        async_connection_string="postgresql+asyncpg://user:pass@localhost:5432/db",
        table_name="docs",
        embed_dim=3,
        perform_setup=False,
        use_bm25=False,
    )

    assert (
        store.connection_string
        == "postgresql+psycopg2://user:pass@localhost:5432/db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://user:pass@localhost:5432/db"
    )
    assert store.use_bm25 is False


def test_create_extension_creates_vector_and_pg_search() -> None:
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_extension()

    assert any(
        "CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in session.executed
    )
    assert any(
        "CREATE EXTENSION IF NOT EXISTS pg_search" in sql for sql in session.executed
    )
    assert session.committed is True


def test_create_extension_logs_pg_search_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store()
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)
    session = _FakeSession(error=RuntimeError("pg_search unavailable"))
    store._session = lambda: session

    store._create_extension()

    assert any("pg_search" in sql for sql in session.executed)


def test_create_bm25_index_executes_statement() -> None:
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_bm25_index()

    assert any("USING bm25" in sql for sql in session.executed)
    assert session.committed is True


def test_create_bm25_index_rolls_back_and_raises() -> None:
    store = _make_store()
    session = _FakeSession(error=RuntimeError("index creation failed"))
    store._session = lambda: session

    with pytest.raises(RuntimeError, match="index creation failed"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store(perform_setup=True)
    calls: List[str] = []
    monkeypatch.setattr(
        PGVectorStore, "_initialize", lambda self: calls.append("parent")
    )
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("bm25"),
    )

    store._initialize()

    assert calls == ["parent", "bm25"]


def test_initialize_swallows_bm25_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store(perform_setup=True)
    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def _raise(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("bm25 index failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _raise)

    store._initialize()


def test_initialize_reraises_bm25_errors_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(perform_setup=True, initialization_fail_on_error=True)
    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def _raise(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("bm25 index failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _raise)

    with pytest.raises(RuntimeError, match="bm25 index failed"):
        store._initialize()


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store()

    statement = store._build_sparse_query("who is the fox?!", 2)

    sql = str(statement)
    assert "paradedb.score(id)" in sql
    assert "WHERE text @@@" in sql
    assert statement.compile().params == {"query": "who is the fox", "limit": 2}

    # Metadata filters are not implemented for the raw BM25 query, but passing
    # them should be tolerated (and logged) rather than raising.
    filtered_statement = store._build_sparse_query("fox", 1, metadata_filters=object())
    assert "WHERE text @@@" in str(filtered_statement)


def test_build_sparse_query_rejects_missing_query() -> None:
    store = _make_store()

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_delegates_to_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(use_bm25=False)

    def _parent_query(
        self: PGVectorStore,
        query_str: Optional[str],
        limit: int,
        metadata_filters: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        return ("parent", query_str, limit)

    monkeypatch.setattr(PGVectorStore, "_build_sparse_query", _parent_query)

    assert store._build_sparse_query("fox", 2) == ("parent", "fox", 2)


def test_sparse_query_with_rank_uses_bm25() -> None:
    store = _make_store()
    row = _fake_row()
    session = _FakeSession(result=_FakeResult([row]))
    store._session = lambda: session

    results = store._sparse_query_with_rank("fox", 2)

    assert len(results) == 1
    assert results[0].node_id == "node-1"
    assert results[0].text == "hello world"
    assert results[0].metadata == {"source": "unit-test"}
    assert results[0].custom_fields == {"extra": "value"}
    assert results[0].similarity == 0.75


def test_sparse_query_with_rank_delegates_to_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(use_bm25=False)

    def _parent_query(
        self: PGVectorStore,
        query_str: Optional[str] = None,
        limit: int = 10,
        metadata_filters: Optional[Any] = None,
    ) -> Any:
        return ["parent"]

    monkeypatch.setattr(PGVectorStore, "_sparse_query_with_rank", _parent_query)

    assert store._sparse_query_with_rank("fox", 2) == ["parent"]


def test_async_sparse_query_with_rank_uses_bm25() -> None:
    store = _make_store()
    row = _fake_row()
    session = _FakeAsyncSession(result=_FakeResult([row]))
    store._async_session = lambda: session

    results = asyncio.run(store._async_sparse_query_with_rank("fox", 2))

    assert len(results) == 1
    assert results[0].node_id == "node-1"
    assert results[0].custom_fields == {"extra": "value"}


def test_async_sparse_query_with_rank_delegates_to_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(use_bm25=False)

    async def _parent_query(
        self: PGVectorStore,
        query_str: Optional[str] = None,
        limit: int = 10,
        metadata_filters: Optional[Any] = None,
    ) -> Any:
        return ["parent"]

    monkeypatch.setattr(
        PGVectorStore, "_async_sparse_query_with_rank", _parent_query
    )

    assert asyncio.run(store._async_sparse_query_with_rank("fox", 2)) == ["parent"]
