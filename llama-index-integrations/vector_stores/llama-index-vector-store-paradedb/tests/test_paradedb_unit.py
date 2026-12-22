"""Database-free unit tests for the ParadeDB vector store integration."""

import asyncio
from collections import namedtuple
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pgvector.sqlalchemy import HALFVEC
from sqlalchemy.dialects.postgresql import JSON, JSONB
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

CONNECTION_STRING = "postgresql+psycopg2://user:password@localhost:5432/test_db"
ASYNC_CONNECTION_STRING = "postgresql+asyncpg://user:password@localhost:5432/test_db"

ResultRow = namedtuple("ResultRow", ["id", "node_id", "text", "metadata_", "rank"])


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    """Create a store without connecting to a database."""
    params: dict[str, Any] = {
        "connection_string": CONNECTION_STRING,
        "async_connection_string": ASYNC_CONNECTION_STRING,
        "table_name": "docs",
        "schema_name": "paradedb",
        "perform_setup": False,
        "use_bm25": True,
    }
    params.update(kwargs)
    return ParadeDBVectorStore(**params)


def _session_factory(session: MagicMock) -> MagicMock:
    """Return a callable that behaves like ``self._session()``."""
    context = MagicMock()
    context.__enter__.return_value = session
    context.__exit__.return_value = False
    return MagicMock(return_value=context)


def _async_context(enter_value: Any) -> MagicMock:
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=enter_value)
    context.__aexit__ = AsyncMock(return_value=False)
    return context


def _async_session_factory(session: MagicMock) -> MagicMock:
    """Return a callable that behaves like ``self._async_session()``."""
    session.begin = MagicMock(return_value=_async_context(None))
    return MagicMock(return_value=_async_context(session))


def test_get_bm25_data_model_builds_table() -> None:
    model = get_bm25_data_model(
        declarative_base(), "docs", "paradedb", True, "english", False, embed_dim=4
    )

    assert model.__name__ == "Datadocs"
    assert model.__tablename__ == "data_docs"
    assert model.__table__.schema == "paradedb"
    assert "embedding" in model.__table__.c
    assert "text_search_tsv" not in model.__table__.c
    assert isinstance(model.__table__.c.metadata_.type, JSON)


def test_get_bm25_data_model_supports_jsonb_and_halfvec() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "halfvec",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
    )

    assert isinstance(model.__table__.c.metadata_.type, JSONB)
    assert isinstance(model.__table__.c.embedding.type, HALFVEC)


def test_get_bm25_data_model_indexes_metadata_keys() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "indexed",
        "paradedb",
        True,
        "english",
        False,
        indexed_metadata_keys={("author", "text")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "indexed_idx_author_text" in index_names


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "invalid",
            "paradedb",
            True,
            "english",
            False,
            indexed_metadata_keys={("author", "unsupported")},
        )


def test_class_name() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_init_builds_bm25_table_model() -> None:
    store = _make_store()

    assert store.use_bm25 is True
    assert store.schema_name == "paradedb"
    assert store._table_class.__tablename__ == "data_docs"


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port="5432",
        database="test_db",
        user="user",
        password="password",
        perform_setup=False,
    )

    assert store.connection_string == CONNECTION_STRING
    assert store.async_connection_string == ASYNC_CONNECTION_STRING
    assert store.table_name == "llamaindex"
    assert store.use_bm25 is True


def test_create_extension_creates_vector_and_pg_search() -> None:
    store = _make_store()
    session = MagicMock()
    store._session = _session_factory(session)

    store._create_extension()

    assert session.execute.call_count == 2
    assert session.commit.call_count == 2


def test_create_extension_ignores_missing_pg_search() -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.side_effect = Exception("pg_search is not available")
    store._session = _session_factory(session)

    with patch.object(PGVectorStore, "_create_extension", return_value=None):
        store._create_extension()


def test_create_bm25_index_executes_statement() -> None:
    store = _make_store()
    session = MagicMock()
    store._session = _session_factory(session)

    store._create_bm25_index()

    session.execute.assert_called_once()
    session.commit.assert_called_once()


def test_create_bm25_index_rolls_back_on_error() -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.side_effect = Exception("index creation failed")
    store._session = _session_factory(session)

    with pytest.raises(Exception, match="index creation failed"):
        store._create_bm25_index()

    session.rollback.assert_called_once()


def test_initialize_creates_bm25_index() -> None:
    store = _make_store(perform_setup=True)

    with patch.object(PGVectorStore, "_initialize") as super_initialize, patch.object(
        ParadeDBVectorStore, "_create_bm25_index"
    ) as create_bm25_index:
        store._initialize()

    super_initialize.assert_called_once()
    create_bm25_index.assert_called_once()


def test_initialize_swallows_bm25_index_errors_by_default() -> None:
    store = _make_store(perform_setup=True)

    with patch.object(PGVectorStore, "_initialize"), patch.object(
        ParadeDBVectorStore, "_create_bm25_index", side_effect=Exception("no pg_search")
    ):
        store._initialize()


def test_initialize_raises_bm25_index_errors_when_configured() -> None:
    store = _make_store(perform_setup=True, initialization_fail_on_error=True)

    with patch.object(PGVectorStore, "_initialize"), patch.object(
        ParadeDBVectorStore, "_create_bm25_index", side_effect=Exception("no pg_search")
    ):
        with pytest.raises(Exception, match="no pg_search"):
            store._initialize()


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store()

    statement = store._build_sparse_query("who is the fox?", 2)
    sql = str(statement)

    assert "paradedb.score" in sql
    assert "ORDER BY rank DESC" in sql
    assert "LIMIT :limit" in sql


def test_build_sparse_query_requires_query_str() -> None:
    store = _make_store()

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_accepts_metadata_filters() -> None:
    store = _make_store()
    filters = MetadataFilters(filters=[MetadataFilter(key="author", value="me")])

    statement = store._build_sparse_query("fox", 1, filters)

    assert "paradedb.score" in str(statement)


def test_build_sparse_query_delegates_when_bm25_disabled() -> None:
    store = _make_store()
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_build_sparse_query", return_value="sentinel"
    ) as super_build:
        assert store._build_sparse_query("fox", 1) == "sentinel"

    super_build.assert_called_once()


def test_sparse_query_with_rank_maps_rows() -> None:
    store = _make_store()
    session = MagicMock()
    result = MagicMock()
    result.all.return_value = [
        ResultRow(
            id=1, node_id="aaa", text="lorem ipsum", metadata_={"k": "v"}, rank=0.5
        )
    ]
    session.execute.return_value = result
    store._session = _session_factory(session)

    rows = store._sparse_query_with_rank("fox", 1)

    assert len(rows) == 1
    assert rows[0].node_id == "aaa"
    assert rows[0].text == "lorem ipsum"
    assert rows[0].metadata == {"k": "v"}
    assert rows[0].custom_fields == {}
    assert rows[0].similarity == 0.5


def test_sparse_query_with_rank_delegates_when_bm25_disabled() -> None:
    store = _make_store()
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_sparse_query_with_rank", return_value=["sentinel"]
    ) as super_query:
        assert store._sparse_query_with_rank("fox", 1) == ["sentinel"]

    super_query.assert_called_once()


def test_async_sparse_query_with_rank_maps_rows() -> None:
    store = _make_store()
    session = MagicMock()
    result = MagicMock()
    result.all.return_value = [
        ResultRow(id=2, node_id="bbb", text="dolor sit", metadata_={}, rank=0.25)
    ]
    session.execute = AsyncMock(return_value=result)
    store._async_session = _async_session_factory(session)

    rows = asyncio.run(store._async_sparse_query_with_rank("fox", 1))

    assert len(rows) == 1
    assert rows[0].node_id == "bbb"
    assert rows[0].text == "dolor sit"
    assert rows[0].metadata == {}
    assert rows[0].custom_fields == {}
    assert rows[0].similarity == 0.25


def test_async_sparse_query_with_rank_delegates_when_bm25_disabled() -> None:
    store = _make_store()
    store.use_bm25 = False

    with patch.object(
        PGVectorStore,
        "_async_sparse_query_with_rank",
        new=AsyncMock(return_value=["sentinel"]),
    ) as super_query:
        assert (
            asyncio.run(store._async_sparse_query_with_rank("fox", 1)) == ["sentinel"]
        )

    super_query.assert_awaited_once()
