"""Unit tests for ParadeDBVectorStore that do not need a running database.

The database-backed tests in ``test_paradedb.py`` are skipped in CI because no
ParadeDB instance is available there. These tests exercise the pure SQLAlchemy
model construction and the BM25 code paths with lightweight fake sessions so
that the integration keeps its coverage guarantees without external services.
"""

import asyncio
from collections import namedtuple
from typing import Any, List, Optional

import pytest
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore


class _FakeResult:
    def __init__(self, rows: List[Any]) -> None:
        self._rows = rows

    def all(self) -> List[Any]:
        return self._rows


class _FakeSession:
    """Small synchronous stand-in for a SQLAlchemy session."""

    def __init__(
        self,
        rows: Optional[List[Any]] = None,
        fail_on_call: Optional[int] = None,
    ) -> None:
        self.rows = rows or []
        self.fail_on_call = fail_on_call
        self.executed: List[Any] = []
        self.committed = 0
        self.rolled_back = 0

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any) -> _FakeResult:
        call_index = len(self.executed)
        self.executed.append(statement)
        if self.fail_on_call is not None and call_index >= self.fail_on_call:
            raise RuntimeError("database error")
        return _FakeResult(self.rows)

    def commit(self) -> None:
        self.committed += 1

    def rollback(self) -> None:
        self.rolled_back += 1


class _FakeAsyncSession(_FakeSession):
    """Small asynchronous stand-in for a SQLAlchemy async session."""

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    async def execute(self, statement: Any) -> _FakeResult:
        return super().execute(statement)


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    params = {
        "host": "localhost",
        "port": 5432,
        "database": "test_db",
        "user": "postgres",
        "password": "postgres",
        "table_name": "test_table",
        "schema_name": "paradedb",
        "perform_setup": False,
    }
    params.update(kwargs)
    return ParadeDBVectorStore.from_params(**params)


def test_from_params_defaults_to_bm25_model() -> None:
    store = _make_store()

    assert store.use_bm25 is True
    assert store.table_name == "test_table"
    assert store.schema_name == "paradedb"
    assert store._table_class.__tablename__ == "data_test_table"
    assert store.class_name() == "ParadeDBVectorStore"
    assert store.client is None


def test_from_params_can_disable_bm25() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)

    # PGVectorStore re-initialization must not silently reset this option.
    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_test_table"
    assert hasattr(store._table_class, "text_search_tsv")


def test_get_bm25_data_model_defaults() -> None:
    from pgvector.sqlalchemy import Vector

    model = get_bm25_data_model(
        declarative_base(),
        "documents",
        "paradedb",
        False,
        "english",
        False,
        embed_dim=4,
    )

    assert model.__tablename__ == "data_documents"
    assert model.__table_args__ == ({"schema": "paradedb"},)
    assert isinstance(model.__table__.c.embedding.type, Vector)


def test_get_bm25_data_model_halfvec_jsonb_and_indexes() -> None:
    from pgvector.sqlalchemy import HALFVEC

    model = get_bm25_data_model(
        declarative_base(),
        "documents",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text")},
    )

    assert isinstance(model.__table__.c.embedding.type, HALFVEC)
    assert isinstance(model.__table__.c.metadata_.type, JSONB)
    assert "documents_idx_category_text" in {
        index.name for index in model.__table__.indexes
    }


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "documents",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys={("category", "not-a-pg-type")},
        )


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store()

    statement = store._build_sparse_query("Who's the FOX?!", 5)

    assert "paradedb.score(id)" in str(statement)
    assert statement._bindparams["query"].value == "Who s the FOX"
    assert statement._bindparams["limit"].value == 5

    # A metadata filter is accepted (with a warning) by the raw SQL path.
    assert store._build_sparse_query("fox", 2, metadata_filters=object()) is not None

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_without_bm25_delegates(monkeypatch: Any) -> None:
    store = _make_store(use_bm25=False)
    monkeypatch.setattr(
        PGVectorStore, "_build_sparse_query", lambda self, *args, **kwargs: "parent"
    )

    assert store._build_sparse_query("fox", 3) == "parent"


def test_sparse_query_with_rank_uses_bm25(monkeypatch: Any) -> None:
    row_type = namedtuple(
        "Row", ["id", "node_id", "text", "metadata_", "rank", "extra"]
    )
    row = row_type(1, "node-1", "lorem ipsum", {"key": "value"}, 0.75, "extra-value")
    session = _FakeSession(rows=[row])
    store = _make_store()
    monkeypatch.setattr(store, "_session", lambda: session)

    results = store._sparse_query_with_rank("fox", 2)

    assert len(results) == 1
    assert results[0].node_id == "node-1"
    assert results[0].similarity == 0.75
    assert results[0].custom_fields == {"extra": "extra-value"}


def test_async_sparse_query_with_rank_uses_bm25(monkeypatch: Any) -> None:
    row_type = namedtuple(
        "Row", ["id", "node_id", "text", "metadata_", "rank", "extra"]
    )
    row = row_type(1, "node-1", "lorem ipsum", {"key": "value"}, 0.75, "extra-value")
    session = _FakeAsyncSession(rows=[row])
    store = _make_store()
    monkeypatch.setattr(store, "_async_session", lambda: session)

    results = asyncio.run(store._async_sparse_query_with_rank("fox", 2))

    assert len(results) == 1
    assert results[0].node_id == "node-1"
    assert results[0].custom_fields == {"extra": "extra-value"}


def test_sparse_query_with_rank_without_bm25_delegates(monkeypatch: Any) -> None:
    store = _make_store(use_bm25=False)
    monkeypatch.setattr(
        PGVectorStore,
        "_sparse_query_with_rank",
        lambda self, *args, **kwargs: ["parent"],
    )

    async def _fake_async(self: Any, *args: Any, **kwargs: Any) -> List[str]:
        return ["async-parent"]

    monkeypatch.setattr(
        PGVectorStore, "_async_sparse_query_with_rank", _fake_async
    )

    assert store._sparse_query_with_rank("fox") == ["parent"]
    assert asyncio.run(store._async_sparse_query_with_rank("fox")) == [
        "async-parent"
    ]


def test_create_extension_creates_both_extensions(monkeypatch: Any) -> None:
    session = _FakeSession()
    store = _make_store()
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_extension()

    statements = " ".join(str(statement) for statement in session.executed).lower()
    assert "create extension if not exists vector" in statements
    assert "create extension if not exists pg_search" in statements

    # The pg_search extension is only needed by the BM25 model.
    session_no_bm25 = _FakeSession()
    store_no_bm25 = _make_store(use_bm25=False)
    monkeypatch.setattr(store_no_bm25, "_session", lambda: session_no_bm25)
    store_no_bm25._create_extension()
    assert all(
        "pg_search" not in str(statement).lower()
        for statement in session_no_bm25.executed
    )


def test_create_extension_swallows_pg_search_failure(monkeypatch: Any) -> None:
    session = _FakeSession(fail_on_call=1)
    store = _make_store()
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_extension()

    assert len(session.executed) == 2


def test_create_bm25_index(monkeypatch: Any) -> None:
    session = _FakeSession()
    store = _make_store()
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_bm25_index()

    assert "using bm25" in str(session.executed[0]).lower()
    assert session.committed == 1


def test_create_bm25_index_raises_and_rolls_back(monkeypatch: Any) -> None:
    session = _FakeSession(fail_on_call=0)
    store = _make_store()
    monkeypatch.setattr(store, "_session", lambda: session)

    with pytest.raises(RuntimeError, match="database error"):
        store._create_bm25_index()

    assert session.rolled_back == 1


def test_initialize_creates_bm25_index(monkeypatch: Any) -> None:
    called = []
    store = _make_store(perform_setup=True)
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )
    monkeypatch.setattr(
        ParadeDBVectorStore, "_create_bm25_index", lambda self: called.append(True)
    )

    store._initialize()

    assert called == [True]


def test_initialize_swallows_bm25_index_error(monkeypatch: Any) -> None:
    def _raise(self: Any) -> None:
        raise RuntimeError("index error")

    store = _make_store(perform_setup=True)
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _raise)

    store._initialize()  # initialization_fail_on_error defaults to False


def test_initialize_reraises_bm25_index_error_when_configured(monkeypatch: Any) -> None:
    def _raise(self: Any) -> None:
        raise RuntimeError("index error")

    store = _make_store(perform_setup=True)
    store.initialization_fail_on_error = True
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _raise)

    with pytest.raises(RuntimeError, match="index error"):
        store._initialize()


def test_initialize_skips_bm25_when_disabled(monkeypatch: Any) -> None:
    called = []
    store = _make_store(use_bm25=False, perform_setup=True)
    monkeypatch.setattr(
        PGVectorStore,
        "_initialize",
        lambda self: setattr(self, "_is_initialized", True),
    )
    monkeypatch.setattr(
        ParadeDBVectorStore, "_create_bm25_index", lambda self: called.append(True)
    )

    store._initialize()

    assert called == []
