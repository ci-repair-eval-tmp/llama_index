"""Unit tests for the ParadeDB BM25 helpers.

These tests only exercise the SQLAlchemy model construction and query building
logic and do not require a running PostgreSQL/ParadeDB instance. The
integration tests that do need a live database live in ``test_paradedb.py``.
"""

from typing import Any, Dict

import pytest
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb.base import (
    ParadeDBVectorStore,
    get_bm25_data_model,
)

PARAMS: Dict[str, Any] = {
    "host": "localhost",
    "port": 5432,
    "database": "test_vector_db",
    "user": "postgres",
    "password": "password",
    "perform_setup": False,
}


def _declarative_base() -> Any:
    return declarative_base()


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        _declarative_base(), "documents", "paradedb", True, "english", True
    )

    assert model.__tablename__ == "data_documents"
    assert model.__name__ == "Datadocuments"
    assert model.__table__.schema == "paradedb"
    assert {"id", "text", "metadata_", "node_id", "embedding"} <= set(
        model.__table__.columns.keys()
    )
    # Metadata is stored as plain JSON unless explicitly requested otherwise.
    assert not isinstance(model.__table__.c.metadata_.type, JSONB)


def test_get_bm25_data_model_jsonb_and_halfvec() -> None:
    model = get_bm25_data_model(
        _declarative_base(),
        "docs_jsonb",
        "public",
        False,
        "english",
        True,
        embed_dim=8,
        use_jsonb=True,
        use_halfvec=True,
    )

    assert model.__tablename__ == "data_docs_jsonb"
    assert isinstance(model.__table__.c.metadata_.type, JSONB)


def test_get_bm25_data_model_indexed_metadata_keys() -> None:
    model = get_bm25_data_model(
        _declarative_base(),
        "docs_indexed",
        "public",
        False,
        "english",
        True,
        indexed_metadata_keys={("category", "text"), ("price", "numeric")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "docs_indexed_idx_category_text" in index_names
    assert "docs_indexed_idx_price_numeric" in index_names
    assert "docs_indexed_idx_1" in index_names


def test_get_bm25_data_model_invalid_metadata_type() -> None:
    with pytest.raises(ValueError):
        get_bm25_data_model(
            _declarative_base(),
            "docs_bad",
            "public",
            False,
            "english",
            True,
            indexed_metadata_keys={("bad", "not_a_type")},
        )


def _make_store(**overrides: Any) -> ParadeDBVectorStore:
    params = dict(PARAMS)
    params.update(overrides)
    return ParadeDBVectorStore.from_params(**params)


def test_class_name() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_from_params_builds_connection_strings_and_bm25_model() -> None:
    store = _make_store(
        table_name="documents",
        schema_name="paradedb",
        hybrid_search=True,
        use_bm25=True,
    )

    assert isinstance(store, ParadeDBVectorStore)
    assert store.table_name == "documents"
    assert store.schema_name == "paradedb"
    assert store.use_bm25 is True
    assert "postgresql+psycopg2" in str(store.connection_string)
    assert "postgresql+asyncpg" in str(store.async_connection_string)
    # When BM25 is enabled the table model is replaced by the BM25 model.
    assert store._table_class.__tablename__ == "data_documents"


def test_from_params_accepts_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://user:pass@localhost:5432/db",
        async_connection_string="postgresql+asyncpg://user:pass@localhost:5432/db",
        table_name="explicit",
        perform_setup=False,
    )

    assert isinstance(store, ParadeDBVectorStore)
    assert (
        store.connection_string
        == "postgresql+psycopg2://user:pass@localhost:5432/db"
    )
    assert store._table_class.__tablename__ == "data_explicit"


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store(use_bm25=True)

    stmt = store._build_sparse_query("who is the fox?", 5)
    sql = str(stmt)

    assert "paradedb.score" in sql
    assert "@@@" in sql
    assert ":limit" in sql


def test_build_sparse_query_with_metadata_filters() -> None:
    store = _make_store(use_bm25=True)

    stmt = store._build_sparse_query("fox", 3, metadata_filters=object())

    assert "paradedb.score" in str(stmt)


def test_build_sparse_query_requires_query_string() -> None:
    store = _make_store(use_bm25=True)

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 3)
