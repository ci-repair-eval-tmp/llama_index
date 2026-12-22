"""Unit tests for the ParadeDB vector store that do not need a live database.

The functional suite in ``test_paradedb.py`` is skipped unless a ParadeDB
instance is reachable on ``localhost:5432`` (see ``tests/README.md``), so CI
never exercises ``llama_index/vector_stores/paradedb/base.py``.  The tests below
cover the model/SQL building logic with mocked sessions, keeping the
integration meaningfully covered without an external service.
"""

import asyncio
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import DBEmbeddingRow, PGVectorStore

TEST_HOST = "localhost"
TEST_USER = "postgres"
TEST_PASSWORD = "mark90"
TEST_PORT = 5432
TEST_DB = "test_vector_db"
TEST_TABLE_NAME = "lorem_ipsum"
TEST_SCHEMA_NAME = "paradedb"
TEST_EMBED_DIM = 2


def _make_store(**overrides: Any) -> ParadeDBVectorStore:
    """Create a store without touching the database (initialization is lazy)."""
    params: Dict[str, Any] = {
        "host": TEST_HOST,
        "user": TEST_USER,
        "password": TEST_PASSWORD,
        "port": TEST_PORT,
        "database": TEST_DB,
        "table_name": TEST_TABLE_NAME,
        "schema_name": TEST_SCHEMA_NAME,
        "hybrid_search": True,
        "use_bm25": True,
        "embed_dim": TEST_EMBED_DIM,
    }
    params.update(overrides)
    return ParadeDBVectorStore.from_params(**params)


def _mock_session(session: Any) -> Any:
    """Wrap a mocked session so ``with self._session() as session`` works."""
    context_manager = MagicMock()
    context_manager.__enter__.return_value = session
    context_manager.__exit__.return_value = False
    session.begin.return_value.__exit__.return_value = False
    return context_manager


def _mock_row(node_id: str, text: str, metadata: Dict[str, Any], rank: float) -> Any:
    row = MagicMock()
    row.node_id = node_id
    row.text = text
    row.metadata_ = metadata
    row.rank = rank
    row._asdict.return_value = {
        "id": 1,
        "node_id": node_id,
        "text": text,
        "metadata_": metadata,
        "rank": rank,
        "page": 3,
    }
    return row


def test_class_name() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_get_bm25_data_model() -> None:
    from sqlalchemy.orm import declarative_base

    model = get_bm25_data_model(
        declarative_base(),
        TEST_TABLE_NAME,
        TEST_SCHEMA_NAME,
        True,
        "english",
        False,
        embed_dim=TEST_EMBED_DIM,
    )

    assert model.__tablename__ == f"data_{TEST_TABLE_NAME}"
    assert model.__name__ == f"Data{TEST_TABLE_NAME}"
    assert model.__table__.schema == TEST_SCHEMA_NAME
    assert {column.name for column in model.__table__.columns} == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }


def test_get_bm25_data_model_rejects_unknown_metadata_types() -> None:
    from sqlalchemy.orm import declarative_base

    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            TEST_TABLE_NAME,
            TEST_SCHEMA_NAME,
            True,
            "english",
            False,
            embed_dim=TEST_EMBED_DIM,
            indexed_metadata_keys={("test_key", "unsupported")},
        )


def test_from_params_creates_bm25_model() -> None:
    store = _make_store()

    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.table_name == TEST_TABLE_NAME
    assert store.schema_name == TEST_SCHEMA_NAME
    assert store.connection_string.startswith("postgresql+psycopg2://")
    assert store.async_connection_string.startswith("postgresql+asyncpg://")
    assert store.client is None
    assert store._table_class.__tablename__ == f"data_{TEST_TABLE_NAME}"


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store()

    statement = store._build_sparse_query("who is the Fox?!", 2)

    sql = str(statement)
    assert "paradedb.score(id)" in sql
    assert "@@@" in sql
    assert f"{TEST_SCHEMA_NAME}.data_{TEST_TABLE_NAME}" in sql
    # special characters are stripped from the text sent to pg_search
    assert statement.compile().params["query"] == "who is the Fox"


def test_build_sparse_query_requires_query_string() -> None:
    store = _make_store()

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_with_metadata_filters() -> None:
    store = _make_store()
    filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    statement = store._build_sparse_query("fox", 3, filters)

    assert "@@@" in str(statement)


def test_build_sparse_query_falls_back_to_ts_vector() -> None:
    store = _make_store()
    store.use_bm25 = False

    with patch.object(PGVectorStore, "_build_sparse_query") as parent:
        parent.return_value = "ts_vector_query"

        assert store._build_sparse_query("fox", 2) == "ts_vector_query"

    parent.assert_called_once_with("fox", 2, None)


def test_create_extension_creates_pg_search() -> None:
    store = _make_store()
    session = MagicMock()
    store._session = MagicMock(return_value=_mock_session(session))

    with patch.object(PGVectorStore, "_create_extension") as parent:
        store._create_extension()

    parent.assert_called_once()
    assert "pg_search" in str(session.execute.call_args[0][0])
    session.commit.assert_called_once()


def test_create_extension_surfaces_errors_as_warning() -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.side_effect = RuntimeError("pg_search is not available")
    store._session = MagicMock(return_value=_mock_session(session))

    with patch.object(PGVectorStore, "_create_extension"):
        store._create_extension()

    session.execute.assert_called_once()


def test_create_bm25_index() -> None:
    store = _make_store()
    session = MagicMock()
    store._session = MagicMock(return_value=_mock_session(session))

    store._create_bm25_index()

    statement = str(session.execute.call_args[0][0])
    assert "USING bm25" in statement
    assert f"{TEST_SCHEMA_NAME}.data_{TEST_TABLE_NAME}" in statement
    assert "key_field" in statement
    session.commit.assert_called_once()


def test_create_bm25_index_raises_on_error() -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.side_effect = RuntimeError("bm25 index failed")
    store._session = MagicMock(return_value=_mock_session(session))

    with pytest.raises(RuntimeError, match="bm25 index failed"):
        store._create_bm25_index()

    session.rollback.assert_called_once()


def test_initialize_creates_bm25_index() -> None:
    store = _make_store()

    with patch.object(PGVectorStore, "_initialize") as parent:
        with patch.object(ParadeDBVectorStore, "_create_bm25_index") as create_index:
            store._initialize()

    parent.assert_called_once()
    create_index.assert_called_once()


def test_initialize_ignores_bm25_index_errors_by_default() -> None:
    store = _make_store()

    with patch.object(PGVectorStore, "_initialize"):
        with patch.object(
            ParadeDBVectorStore, "_create_bm25_index", side_effect=RuntimeError("boom")
        ) as create_index:
            store._initialize()

    create_index.assert_called_once()


def test_initialize_raises_bm25_index_errors_when_configured() -> None:
    store = _make_store()
    store.initialization_fail_on_error = True

    with patch.object(PGVectorStore, "_initialize"):
        with patch.object(
            ParadeDBVectorStore, "_create_bm25_index", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError, match="boom"):
                store._initialize()


def test_sparse_query_with_rank() -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.return_value.all.return_value = [
        _mock_row("aaa", "lorem ipsum", {"test_key": "test_value"}, 0.5)
    ]
    store._session = MagicMock(return_value=_mock_session(session))

    rows = store._sparse_query_with_rank("lorem", 1)

    assert rows == [
        DBEmbeddingRow(
            node_id="aaa",
            text="lorem ipsum",
            metadata={"test_key": "test_value"},
            custom_fields={"page": 3},
            similarity=0.5,
        )
    ]


def test_sparse_query_with_rank_falls_back_to_ts_vector() -> None:
    store = _make_store()
    store.use_bm25 = False

    with patch.object(PGVectorStore, "_sparse_query_with_rank") as parent:
        parent.return_value = ["ts_vector_row"]

        assert store._sparse_query_with_rank("fox", 2) == ["ts_vector_row"]

    parent.assert_called_once_with("fox", 2, None)


def test_async_sparse_query_with_rank() -> None:
    store = _make_store()
    session = MagicMock()
    result = MagicMock()
    result.all.return_value = [_mock_row("aaa", "lorem", {}, 0.25)]
    session.execute = AsyncMock(return_value=result)
    store._async_session = MagicMock()
    store._async_session.return_value.__aenter__ = AsyncMock(return_value=session)

    rows = asyncio.run(store._async_sparse_query_with_rank("lorem", 1))

    assert rows == [
        DBEmbeddingRow(
            node_id="aaa",
            text="lorem",
            metadata={},
            custom_fields={"page": 3},
            similarity=0.25,
        )
    ]


def test_async_sparse_query_with_rank_falls_back_to_ts_vector() -> None:
    store = _make_store()
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_async_sparse_query_with_rank", new_callable=AsyncMock
    ) as parent:
        parent.return_value = ["ts_vector_row"]

        assert asyncio.run(
            store._async_sparse_query_with_rank("fox", 2)
        ) == ["ts_vector_row"]

    parent.assert_called_once_with("fox", 2, None)
