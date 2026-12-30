from __future__ import annotations

import asyncio
from collections import namedtuple
from typing import Any

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb.base import (
    ParadeDBVectorStore,
    get_bm25_data_model,
)


_FakeRow = namedtuple("_FakeRow", ["node_id", "text", "metadata_", "rank"])


class _FakeResult:
    def __init__(self, rows: list) -> None:
        self._rows = rows

    def all(self) -> list:
        return self._rows


class _FakeTransaction:
    def __init__(self, session: "_FakeSession") -> None:
        self._session = session

    def __enter__(self) -> "_FakeSession":
        return self._session

    def __exit__(self, *exc_info: Any) -> bool:
        return False


class _FakeSession:
    """Minimal SQLAlchemy session stand-in so unit tests stay database-free."""

    def __init__(self, rows: list | None = None) -> None:
        self._rows = rows or []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> _FakeTransaction:
        return _FakeTransaction(self)

    def execute(self, statement: Any) -> _FakeResult:
        return _FakeResult(self._rows)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


def _build_store(**overrides: Any) -> ParadeDBVectorStore:
    params: dict[str, Any] = {
        "host": "localhost",
        "port": 5432,
        "database": "test_vector_db",
        "user": "postgres",
        "password": "postgres",
        "table_name": "lorem_ipsum",
        "schema_name": "paradedb",
        "use_bm25": True,
        "embed_dim": 2,
    }
    params.update(overrides)
    return ParadeDBVectorStore.from_params(**params)


def test_class_name() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_from_params_without_database() -> None:
    # Building the store must stay offline; only initialization/querying hit the DB.
    store = _build_store(hybrid_search=True)
    try:
        assert isinstance(store, ParadeDBVectorStore)
        assert store.use_bm25 is True
        assert store.table_name == "lorem_ipsum"
        assert store.schema_name == "paradedb"
        assert store._table_class.__tablename__ == "data_lorem_ipsum"
    finally:
        asyncio.run(store.close())


def test_from_params_without_bm25() -> None:
    store = _build_store(use_bm25=False)
    try:
        assert store.use_bm25 is False
        assert store._table_class.__tablename__ == "data_lorem_ipsum"
    finally:
        asyncio.run(store.close())


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        declarative_base(), "docs", "paradedb", False, "english", False
    )
    assert model.__name__ == "Datadocs"
    assert model.__tablename__ == "data_docs"


def test_get_bm25_data_model_jsonb_halfvec_and_metadata_indexes() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "docs_tuned",
        "custom",
        True,
        "english",
        True,
        embed_dim=8,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("author", "text"), ("year", "integer")},
    )
    assert model.__tablename__ == "data_docs_tuned"


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "docs_bad",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys={("bad", "not-a-pg-type")},
        )


def test_create_extension_with_fake_session() -> None:
    store = _build_store()
    try:
        store._session = lambda: _FakeSession()
        store._create_extension()
    finally:
        asyncio.run(store.close())


def test_create_bm25_index_with_fake_session() -> None:
    store = _build_store()
    try:
        store._session = lambda: _FakeSession()
        store._create_bm25_index()
    finally:
        asyncio.run(store.close())


def test_sparse_query_with_rank_with_fake_session() -> None:
    store = _build_store()
    try:
        store._session = lambda: _FakeSession(
            [_FakeRow("node-1", "the fox", {"source": "test"}, 0.9)]
        )
        rows = store._sparse_query_with_rank("fox", 1)
        assert len(rows) == 1
        assert rows[0].node_id == "node-1"
        assert rows[0].similarity == 0.9
    finally:
        asyncio.run(store.close())


def test_build_sparse_query_without_database() -> None:
    store = _build_store()
    try:
        assert store._build_sparse_query("who is the fox?", 2) is not None
        with pytest.raises(ValueError):
            store._build_sparse_query(None, 2)
    finally:
        asyncio.run(store.close())
