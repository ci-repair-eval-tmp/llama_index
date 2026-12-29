"""Unit tests for the ParadeDB BM25 vector store that do not need a database.

The integration tests in ``tests/test_paradedb.py`` require a running
ParadeDB instance and are skipped whenever one is not reachable (which is the
case in CI).  The tests below cover the BM25 specific logic without opening a
database connection: the SQLAlchemy model is built in memory and database
sessions are mocked.  This keeps the package testable in a plain pytest run.
"""

from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest
from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy.dialects.postgresql import JSON, JSONB
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

CONNECTION_STRING = "postgresql+psycopg2://postgres:pw@localhost:5432/test_db"
ASYNC_CONNECTION_STRING = "postgresql+asyncpg://postgres:pw@localhost:5432/test_db"


class _FakeRow:
    """Minimal stand-in for a row of the raw BM25 query result."""

    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)

    def _asdict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class _FakeResult:
    def __init__(self, rows: List[_FakeRow]) -> None:
        self._rows = rows

    def all(self) -> List[_FakeRow]:
        return self._rows


class _ContextManager:
    def __init__(self, value: Any) -> None:
        self._value = value

    def __enter__(self) -> Any:
        return self._value

    def __exit__(self, *exc_info: Any) -> bool:
        return False


class _AsyncContextManager:
    def __init__(self, value: Any) -> None:
        self._value = value

    async def __aenter__(self) -> Any:
        return self._value

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False


def _make_store(**overrides: Any) -> ParadeDBVectorStore:
    """Build a store without touching the database (``perform_setup=False``)."""
    params: Dict[str, Any] = {
        "connection_string": CONNECTION_STRING,
        "async_connection_string": ASYNC_CONNECTION_STRING,
        "table_name": "offline_table",
        "schema_name": "offline_schema",
        "embed_dim": 3,
        "perform_setup": False,
    }
    params.update(overrides)
    return ParadeDBVectorStore(**params)


def _mock_sync_session(store: ParadeDBVectorStore, rows: Any = None) -> MagicMock:
    session = MagicMock()
    session.begin.return_value = _ContextManager(None)
    if rows is not None:
        session.execute.return_value = _FakeResult(rows)
    store._session = lambda: _ContextManager(session)  # type: ignore[assignment]
    return session


def _mock_async_session(store: ParadeDBVectorStore, rows: Any = None) -> MagicMock:
    session = MagicMock()
    session.begin.return_value = _AsyncContextManager(None)
    if rows is not None:
        session.execute = AsyncMock(return_value=_FakeResult(rows))
    store._async_session = lambda: _AsyncContextManager(  # type: ignore[assignment]
        session
    )
    return session


def test_get_bm25_data_model_builds_bm25_table() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "my_index",
        "my_schema",
        False,
        "english",
        False,
        embed_dim=3,
    )

    assert model.__tablename__ == "data_my_index"
    assert model.__name__ == "Datamy_index"
    assert model.__table__.schema == "my_schema"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    # The BM25 table intentionally has no ts_vector column.
    assert "text_search_tsv" not in model.__table__.columns
    assert model.__table__.c.id.primary_key is True
    assert model.__table__.c.text.nullable is False

    metadata_type = model.__table__.c.metadata_.type
    assert isinstance(metadata_type, JSON)
    assert not isinstance(metadata_type, JSONB)

    embedding_type = model.__table__.c.embedding.type
    assert isinstance(embedding_type, Vector)
    assert not isinstance(embedding_type, HALFVEC)
    assert embedding_type.dim == 3


def test_get_bm25_data_model_supports_jsonb_and_halfvec() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "half_index",
        "my_schema",
        True,
        "english",
        False,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
    )

    assert isinstance(model.__table__.c.metadata_.type, JSONB)
    embedding_type = model.__table__.c.embedding.type
    assert isinstance(embedding_type, HALFVEC)
    assert embedding_type.dim == 4


def test_get_bm25_data_model_builds_metadata_indices() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "indexed_index",
        "my_schema",
        False,
        "english",
        False,
        indexed_metadata_keys={("test_key", "text"), ("num_key", "integer")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "indexed_index_idx_test_key_text" in index_names
    assert "indexed_index_idx_num_key_integer" in index_names


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "bad_index",
            "my_schema",
            False,
            "english",
            False,
            indexed_metadata_keys={("bad_key", "not-a-pg-type")},
        )


def test_class_name_and_bases() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"
    base_names = [base.__name__ for base in ParadeDBVectorStore.__mro__]
    assert "PGVectorStore" in base_names


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="test_db",
        user="postgres",
        password="pw",
        table_name="offline_table",
        schema_name="offline_schema",
        embed_dim=3,
        perform_setup=False,
    )

    assert store.connection_string == CONNECTION_STRING
    assert store.async_connection_string == ASYNC_CONNECTION_STRING
    assert store.table_name == "offline_table"
    assert store.schema_name == "offline_schema"
    assert store.embed_dim == 3
    assert store.use_bm25 is True
    assert store.perform_setup is False
    # Nothing was initialized, so no engine exists yet.
    assert store.client is None
    assert store._table_class.__tablename__ == "data_offline_table"


def test_from_params_without_bm25_keeps_pgvector_model() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="test_db",
        user="postgres",
        password="pw",
        table_name="offline_table",
        schema_name="offline_schema",
        embed_dim=3,
        use_bm25=False,
        hybrid_search=True,
        perform_setup=False,
    )

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_offline_table"
    # The inherited PGVectorStore model is kept when BM25 is disabled.
    assert "text_search_tsv" in store._table_class.__table__.columns


def test_build_sparse_query_uses_bm25_scoring() -> None:
    store = _make_store()
    filters = MetadataFilters(filters=[MetadataFilter(key="test_key", value="v")])

    statement = store._build_sparse_query("who is the fox?", 2, filters)

    sql = str(statement)
    assert "paradedb.score(id) AS rank" in sql
    assert "offline_schema.data_offline_table" in sql
    assert "WHERE text @@@ :query" in sql
    assert statement._bindparams["query"].value == "who is the fox"
    assert statement._bindparams["limit"].value == 2


def test_build_sparse_query_strips_special_characters() -> None:
    store = _make_store()

    statement = store._build_sparse_query("   who' &..s |  fox?!!!", 5)

    assert statement._bindparams["query"].value == "who     s    fox"


def test_build_sparse_query_requires_query_str() -> None:
    store = _make_store()

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_delegates_to_pgvector_without_bm25() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)

    statement = store._build_sparse_query("fox", 2)

    sql = str(statement)
    assert "to_tsquery" in sql
    assert "paradedb.score" not in sql


def test_create_extension_creates_vector_and_pg_search() -> None:
    store = _make_store()
    session = _mock_sync_session(store)

    store._create_extension()

    executed = [str(call.args[0]) for call in session.execute.call_args_list]
    assert "CREATE EXTENSION IF NOT EXISTS vector" in executed
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in executed
    assert session.commit.call_count == 2


def test_create_extension_warns_when_pg_search_is_missing() -> None:
    store = _make_store()
    session = _mock_sync_session(store)
    session.execute.side_effect = [None, RuntimeError("pg_search unavailable")]

    # A missing pg_search extension must not abort the setup.
    store._create_extension()

    assert session.execute.call_count == 2


def test_create_bm25_index_creates_bm25_index() -> None:
    store = _make_store()
    session = _mock_sync_session(store)

    store._create_bm25_index()

    statement = str(session.execute.call_args.args[0])
    assert "CREATE INDEX IF NOT EXISTS data_offline_table_bm25_idx" in statement
    assert "ON offline_schema.data_offline_table" in statement
    assert "USING bm25 (id, text)" in statement
    assert "WITH (key_field = 'id')" in statement
    session.commit.assert_called_once()


def test_create_bm25_index_rolls_back_and_reraises() -> None:
    store = _make_store()
    session = _mock_sync_session(store)
    session.execute.side_effect = RuntimeError("bm25 unsupported")

    with pytest.raises(RuntimeError, match="bm25 unsupported"):
        store._create_bm25_index()

    session.rollback.assert_called_once()


def test_initialize_creates_bm25_index(monkeypatch: Any) -> None:
    store = _make_store(perform_setup=True)
    calls: List[str] = []

    monkeypatch.setattr(
        PGVectorStore, "_initialize", lambda self: calls.append("pgvector")
    )
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("bm25"),
    )

    store._initialize()

    assert calls == ["pgvector", "bm25"]


def test_initialize_ignores_bm25_index_errors_by_default(monkeypatch: Any) -> None:
    store = _make_store(perform_setup=True)

    def failing_create(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("bm25 index failed")

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", failing_create)

    store._initialize()  # must not raise


def test_initialize_raises_bm25_index_errors_when_configured(monkeypatch: Any) -> None:
    store = _make_store(perform_setup=True, initialization_fail_on_error=True)

    def failing_create(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("bm25 index failed")

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", failing_create)

    with pytest.raises(RuntimeError, match="bm25 index failed"):
        store._initialize()


def test_sparse_query_with_rank_returns_bm25_rows() -> None:
    store = _make_store()
    row = _FakeRow(
        id=1,
        node_id="aaa",
        text="lorem ipsum",
        metadata_={"test_key": "test_value"},
        rank=0.75,
        custom="value",
    )
    _mock_sync_session(store, rows=[row])

    rows = store._sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "aaa"
    assert rows[0].text == "lorem ipsum"
    assert rows[0].metadata == {"test_key": "test_value"}
    assert rows[0].similarity == 0.75
    assert rows[0].custom_fields == {"custom": "value"}


def test_sparse_query_with_rank_delegates_to_pgvector_without_bm25() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)
    row = _FakeRow(
        id=1,
        node_id="bbb",
        text="dolor sit amet",
        metadata_={},
        rank=0.25,
    )
    _mock_sync_session(store, rows=[row])

    rows = store._sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "bbb"
    assert rows[0].similarity == 0.25


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_returns_bm25_rows() -> None:
    store = _make_store()
    row = _FakeRow(
        id=1,
        node_id="ccc",
        text="The quick brown fox",
        metadata_={"test_key": "test_value"},
        rank=0.5,
    )
    _mock_async_session(store, rows=[row])

    rows = await store._async_sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "ccc"
    assert rows[0].similarity == 0.5
    assert rows[0].custom_fields == {}


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_delegates_without_bm25() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)
    row = _FakeRow(
        id=1,
        node_id="ddd",
        text="The fox and the hound",
        metadata_={},
        rank=0.1,
    )
    _mock_async_session(store, rows=[row])

    rows = await store._async_sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "ddd"
    assert rows[0].similarity == 0.1
