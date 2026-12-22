"""Unit tests for the ParadeDB BM25 implementation.

These tests do not require a running ParadeDB instance: the database session is
replaced with a lightweight fake so the SQL built by ``ParadeDBVectorStore`` can
be inspected directly.
"""

from typing import Any, Dict
from unittest import mock

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

CONNECTION_STRING = "postgresql+psycopg2://postgres:postgres@localhost:5432/test_db"
ASYNC_CONNECTION_STRING = (
    "postgresql+asyncpg://postgres:postgres@localhost:5432/test_db"
)
TABLE_NAME = "lorem_ipsum"
SCHEMA_NAME = "paradedb"
EMBED_DIM = 2


def _build_store(**kwargs: Any) -> ParadeDBVectorStore:
    params: Dict[str, Any] = {
        "host": "localhost",
        "port": 5432,
        "database": "test_db",
        "user": "postgres",
        "password": "postgres",
        "table_name": TABLE_NAME,
        "schema_name": SCHEMA_NAME,
        "embed_dim": EMBED_DIM,
        "hybrid_search": True,
        "use_bm25": True,
        "perform_setup": False,
    }
    params.update(kwargs)
    return ParadeDBVectorStore.from_params(**params)


class _FakeRow:
    """Minimal stand-in for a row returned by a BM25 query."""

    def __init__(
        self,
        node_id: str,
        text: str,
        metadata: Dict[str, Any],
        rank: float,
        **fields: Any,
    ) -> None:
        self.id = 1
        self.node_id = node_id
        self.text = text
        self.metadata_ = metadata
        self.rank = rank
        self._fields = fields

    def _asdict(self) -> Dict[str, Any]:
        data = {
            "id": self.id,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
        }
        data.update(self._fields)
        return data


class _FakeResult:
    def __init__(self, rows: Any) -> None:
        self._rows = rows or []

    def all(self) -> Any:
        return list(self._rows)

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None


class _FakeSession:
    """Sync session double exposing the subset of the API the store uses."""

    def __init__(self, rows: Any = None, error: Any = None) -> None:
        self._rows = rows or []
        self._error = error
        self.executed: Any = []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any, *args: Any, **kwargs: Any) -> _FakeResult:
        if self._error is not None:
            raise self._error
        self.executed.append(statement)
        return _FakeResult(self._rows)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close_all(self) -> None:
        pass


class _FakeAsyncSession:
    """Async session double exposing the subset of the API the store uses."""

    def __init__(self, rows: Any = None) -> None:
        self._rows = rows or []
        self.executed: Any = []

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> _FakeResult:
        self.executed.append(statement)
        return _FakeResult(self._rows)

    async def commit(self) -> None:
        pass

    async def rollback(self) -> None:
        pass


def test_from_params_creates_store_without_database() -> None:
    store = _build_store()

    assert isinstance(store, ParadeDBVectorStore)
    assert isinstance(store, PGVectorStore)
    assert store.class_name() == "ParadeDBVectorStore"
    assert store.connection_string == CONNECTION_STRING
    assert store.async_connection_string == ASYNC_CONNECTION_STRING
    assert store.table_name == TABLE_NAME
    assert store.schema_name == SCHEMA_NAME
    assert store.use_bm25 is True
    assert store._is_initialized is False
    assert store.client is None


def test_table_model_replaces_tsvector_with_bm25_columns() -> None:
    store = _build_store(use_halfvec=True, use_jsonb=True)

    columns = store._table_class.__table__.columns
    assert store._table_class.__tablename__ == f"data_{TABLE_NAME}"
    assert store._table_class.__table__.schema == SCHEMA_NAME
    assert "text_search_tsv" not in columns
    for expected_column in ("id", "text", "metadata_", "node_id", "embedding"):
        assert expected_column in columns


def test_get_bm25_data_model_indexes_metadata_keys() -> None:
    base = declarative_base()

    model = get_bm25_data_model(
        base,
        "test_table",
        SCHEMA_NAME,
        True,
        "english",
        False,
        embed_dim=EMBED_DIM,
        indexed_metadata_keys={("test_key", "text")},
    )

    assert model.__tablename__ == "data_test_table"
    assert "text_search_tsv" not in model.__table__.columns
    index_names = {index.name for index in model.__table__.indexes}
    assert "test_table_idx_test_key_text" in index_names


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    base = declarative_base()

    with pytest.raises(ValueError):
        get_bm25_data_model(
            base,
            "test_table",
            SCHEMA_NAME,
            True,
            "english",
            False,
            embed_dim=EMBED_DIM,
            indexed_metadata_keys={("test_key", "not-a-type")},
        )


def test_build_sparse_query_uses_bm25_scoring() -> None:
    store = _build_store()

    statement = store._build_sparse_query("who is the fox?!", 2)
    sql = str(statement)

    assert "paradedb.score" in sql
    assert "@@@" in sql
    assert f"{SCHEMA_NAME}.data_{TABLE_NAME}" in sql
    assert statement._bindparams["query"].value == "who is the fox"
    assert statement._bindparams["limit"].value == 2


def test_build_sparse_query_warns_about_metadata_filters() -> None:
    store = _build_store()
    filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    statement = store._build_sparse_query("fox", 1, filters)

    assert statement._bindparams["query"].value == "fox"


def test_build_sparse_query_requires_query_string() -> None:
    store = _build_store()

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 1)


def test_sparse_query_with_rank_maps_bm25_rows() -> None:
    store = _build_store()
    session = _FakeSession(
        [_FakeRow("ccc", "The quick brown fox", {"test_key": "test_value"}, 0.42)]
    )
    store._session = lambda: session  # type: ignore[method-assign]

    results = store._sparse_query_with_rank("fox", 2)

    assert len(results) == 1
    assert results[0].node_id == "ccc"
    assert results[0].text == "The quick brown fox"
    assert results[0].metadata == {"test_key": "test_value"}
    assert results[0].similarity == 0.42
    assert results[0].custom_fields == {}
    assert len(session.executed) == 1


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_maps_bm25_rows() -> None:
    store = _build_store()
    session = _FakeAsyncSession(
        [_FakeRow("ddd", "The fox and the hound", {"test_key": "test_value"}, 0.24)]
    )
    store._async_session = lambda: session  # type: ignore[method-assign]

    results = await store._async_sparse_query_with_rank("fox", 2)

    assert len(results) == 1
    assert results[0].node_id == "ddd"
    assert results[0].similarity == 0.24
    assert len(session.executed) == 1


def test_create_extension_creates_vector_and_pg_search() -> None:
    store = _build_store()
    session = _FakeSession()
    store._session = lambda: session  # type: ignore[method-assign]

    store._create_extension()

    statements = [str(statement) for statement in session.executed]
    assert any("vector" in statement for statement in statements)
    assert any("pg_search" in statement for statement in statements)


def test_create_bm25_index_uses_pg_search_index() -> None:
    store = _build_store()
    session = _FakeSession()
    store._session = lambda: session  # type: ignore[method-assign]

    store._create_bm25_index()

    assert len(session.executed) == 1
    sql = str(session.executed[0])
    assert "USING bm25" in sql
    assert f"data_{TABLE_NAME}_bm25_idx" in sql


def test_create_bm25_index_raises_on_failure() -> None:
    store = _build_store()
    session = _FakeSession(error=RuntimeError("bm25 index failed"))
    store._session = lambda: session  # type: ignore[method-assign]

    with pytest.raises(RuntimeError):
        store._create_bm25_index()


def test_initialize_creates_bm25_index_when_setup_enabled() -> None:
    store = _build_store(perform_setup=True)

    with mock.patch.object(PGVectorStore, "_initialize") as parent_initialize, \
        mock.patch.object(
            ParadeDBVectorStore, "_create_bm25_index"
        ) as create_bm25_index:
        store._initialize()

    parent_initialize.assert_called_once_with()
    create_bm25_index.assert_called_once_with()


def test_initialize_skips_bm25_index_without_setup() -> None:
    store = _build_store(perform_setup=False)

    with mock.patch.object(PGVectorStore, "_initialize") as parent_initialize, \
        mock.patch.object(
            ParadeDBVectorStore, "_create_bm25_index"
        ) as create_bm25_index:
        store._initialize()

    parent_initialize.assert_called_once_with()
    create_bm25_index.assert_not_called()


def test_initialize_swallows_bm25_index_errors_by_default() -> None:
    store = _build_store(perform_setup=True)

    with mock.patch.object(PGVectorStore, "_initialize"), \
        mock.patch.object(
            ParadeDBVectorStore, "_create_bm25_index", side_effect=RuntimeError("boom")
        ):
        store._initialize()


def test_initialize_raises_bm25_index_errors_when_configured() -> None:
    store = ParadeDBVectorStore(
        connection_string=CONNECTION_STRING,
        async_connection_string=ASYNC_CONNECTION_STRING,
        table_name=TABLE_NAME,
        schema_name=SCHEMA_NAME,
        embed_dim=EMBED_DIM,
        perform_setup=True,
        initialization_fail_on_error=True,
    )

    with mock.patch.object(PGVectorStore, "_initialize"), \
        mock.patch.object(
            ParadeDBVectorStore, "_create_bm25_index", side_effect=RuntimeError("boom")
        ):
        with pytest.raises(RuntimeError):
            store._initialize()
