"""Unit tests for ParadeDBVectorStore that do not require a running database."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sqlalchemy
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

PARAMS = {
    "host": "localhost",
    "port": 5432,
    "database": "vector_db",
    "user": "postgres",
    "password": "password",
}


def _make_store(**kwargs):
    kwargs.setdefault("perform_setup", False)
    return ParadeDBVectorStore.from_params(**PARAMS, **kwargs)


def _mock_sync_session(store):
    session = MagicMock()
    session_cm = MagicMock()
    session_cm.__enter__.return_value = session
    store._session = MagicMock(return_value=session_cm)
    return session


class _AsyncContextManager:
    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, *exc_info):
        return False


class _SparseRow:
    node_id = "node-1"
    text = "the quick brown fox"
    metadata_ = {"test_key": "test_value"}
    rank = 0.75

    def _asdict(self):
        return {
            "id": 1,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
        }


def test_from_params_builds_bm25_table_model():
    store = _make_store(table_name="Documents", schema_name="ParadeDB")

    assert store.class_name() == "ParadeDBVectorStore"
    assert store.use_bm25 is True
    assert store.table_name == "documents"
    assert store.schema_name == "paradedb"
    assert store.client is None
    assert store.connection_string.startswith("postgresql+psycopg2://")
    assert store.async_connection_string.startswith("postgresql+asyncpg://")

    table = store._table_class.__table__
    assert store._table_class.__tablename__ == "data_documents"
    assert table.schema == "paradedb"
    assert {"id", "node_id", "text", "metadata_", "embedding"} <= set(
        table.columns.keys()
    )
    assert "text_search_tsv" not in table.columns


def test_from_params_accepts_indexed_metadata_keys():
    store = _make_store(
        table_name="indexed",
        indexed_metadata_keys={("category", "text"), ("views", "integer")},
    )

    assert store._table_class.__tablename__ == "data_indexed"
    assert store.indexed_metadata_keys == {
        ("category", "text"),
        ("views", "integer"),
    }


def test_get_bm25_data_model_supports_jsonb_halfvec_and_indexes():
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "custom_schema",
        False,
        "english",
        False,
        embed_dim=8,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text"), ("views", "integer")},
    )

    table = model.__table__
    assert model.__tablename__ == "data_docs"
    assert table.schema == "custom_schema"
    assert type(table.columns["embedding"].type).__name__ == "HALFVEC"
    index_names = {index.name for index in table.indexes}
    assert {
        "docs_idx_category_text",
        "docs_idx_views_integer",
    } <= index_names


def test_get_bm25_data_model_rejects_unsupported_metadata_type():
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "bad",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys={("category", "not_a_pg_type")},
        )


def test_build_sparse_query_uses_bm25_score_and_sanitizes_term():
    store = _make_store(table_name="items")

    stmt = store._build_sparse_query("who is the fox?", 3)

    sql = str(stmt)
    assert "paradedb.score(id) AS rank" in sql
    assert "text @@@ :query" in sql
    assert "paradedb.data_items" in sql
    params = stmt.compile().params
    assert params["query"] == "who is the fox"
    assert params["limit"] == 3


def test_build_sparse_query_requires_query_str():
    store = _make_store()

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 3)


def test_build_sparse_query_accepts_metadata_filters():
    store = _make_store()
    filters = MetadataFilters(filters=[MetadataFilter(key="test_key", value="value")])

    stmt = store._build_sparse_query("fox", 2, filters)

    assert "LIMIT :limit" in str(stmt)


def test_build_sparse_query_delegates_to_parent_when_bm25_disabled():
    store = _make_store()
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_build_sparse_query", return_value="parent-query"
    ) as parent:
        result = store._build_sparse_query("fox", 2)

    assert result == "parent-query"
    parent.assert_called_once_with("fox", 2, None)


def test_create_bm25_index_executes_ddl():
    store = _make_store()
    session = _mock_sync_session(store)

    store._create_bm25_index()

    session.execute.assert_called_once()
    statement = str(session.execute.call_args.args[0])
    assert "data_llamaindex_bm25_idx" in statement
    assert "USING bm25 (id, text)" in statement
    session.commit.assert_called_once()


def test_create_bm25_index_rolls_back_and_raises_on_failure():
    store = _make_store()
    session = _mock_sync_session(store)
    session.execute.side_effect = sqlalchemy.exc.OperationalError(
        "CREATE INDEX", {}, Exception("boom")
    )

    with pytest.raises(sqlalchemy.exc.OperationalError):
        store._create_bm25_index()

    session.rollback.assert_called_once()


def test_create_extension_creates_pg_search_extension():
    store = _make_store()
    session = _mock_sync_session(store)

    with patch.object(PGVectorStore, "_create_extension", lambda self: None):
        store._create_extension()

    session.execute.assert_called_once()
    assert "pg_search" in str(session.execute.call_args.args[0])


def test_create_extension_swallows_pg_search_failures():
    store = _make_store()
    session = _mock_sync_session(store)
    session.execute.side_effect = sqlalchemy.exc.ProgrammingError(
        "CREATE EXTENSION", {}, Exception("boom")
    )

    with patch.object(PGVectorStore, "_create_extension", lambda self: None):
        store._create_extension()

    session.rollback.assert_not_called()


def test_initialize_creates_bm25_index_when_setup_enabled():
    store = _make_store(perform_setup=True)

    with patch.object(PGVectorStore, "_initialize", lambda self: None):
        with patch.object(ParadeDBVectorStore, "_create_bm25_index") as create_index:
            store._initialize()

    create_index.assert_called_once()


def test_initialize_skips_bm25_index_when_setup_disabled():
    store = _make_store(perform_setup=False)

    with patch.object(PGVectorStore, "_initialize", lambda self: None):
        with patch.object(ParadeDBVectorStore, "_create_bm25_index") as create_index:
            store._initialize()

    create_index.assert_not_called()


def test_initialize_propagates_bm25_index_error_when_configured():
    store = _make_store(perform_setup=True)
    store.initialization_fail_on_error = True

    with patch.object(PGVectorStore, "_initialize", lambda self: None):
        with patch.object(
            ParadeDBVectorStore, "_create_bm25_index", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError):
                store._initialize()


def test_sparse_query_with_rank_maps_bm25_rows():
    store = _make_store()
    session = _mock_sync_session(store)
    session.execute.return_value.all.return_value = [_SparseRow()]

    rows = store._sparse_query_with_rank("fox", 1)

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
    assert rows[0].text == "the quick brown fox"
    assert rows[0].metadata == {"test_key": "test_value"}
    assert rows[0].similarity == 0.75
    assert rows[0].custom_fields == {}


def test_sparse_query_with_rank_delegates_to_parent_when_bm25_disabled():
    store = _make_store()
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_sparse_query_with_rank", return_value=["parent"]
    ) as parent:
        result = store._sparse_query_with_rank("fox", 1)

    assert result == ["parent"]
    parent.assert_called_once_with("fox", 1, None)


def test_async_sparse_query_with_rank_maps_bm25_rows():
    store = _make_store()
    session = MagicMock()
    session.begin.return_value = _AsyncContextManager(None)
    session.execute = AsyncMock(
        return_value=MagicMock(all=MagicMock(return_value=[_SparseRow()]))
    )
    store._async_session = MagicMock(return_value=_AsyncContextManager(session))

    rows = asyncio.run(store._async_sparse_query_with_rank("fox", 1))

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
    assert rows[0].similarity == 0.75
    assert rows[0].custom_fields == {}


def test_async_sparse_query_with_rank_delegates_to_parent_when_bm25_disabled():
    store = _make_store()
    store.use_bm25 = False

    async def parent_query(self, query_str, limit, metadata_filters):
        return ["parent"]

    with patch.object(PGVectorStore, "_async_sparse_query_with_rank", parent_query):
        result = asyncio.run(store._async_sparse_query_with_rank("fox", 1))

    assert result == ["parent"]
