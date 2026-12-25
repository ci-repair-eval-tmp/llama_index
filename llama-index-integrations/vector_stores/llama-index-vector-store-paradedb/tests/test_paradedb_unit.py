"""Unit tests for the ParadeDB vector store.

Unlike ``test_paradedb.py`` these tests do not require a running PostgreSQL /
ParadeDB instance, so they also run in CI where no database is available.  The
database backed integration tests remain in ``test_paradedb.py`` and are skipped
automatically when postgres is not reachable.
"""

from typing import Any, Dict, List, Optional

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

CONNECTION_STRING = "postgresql+psycopg2://postgres:password@localhost:5432/test_db"
ASYNC_CONNECTION_STRING = (
    "postgresql+asyncpg://postgres:password@localhost:5432/test_db"
)


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    """Create a store without performing any database setup or connection."""
    params: Dict[str, Any] = {
        "connection_string": CONNECTION_STRING,
        "async_connection_string": ASYNC_CONNECTION_STRING,
        "table_name": "unit_test",
        "schema_name": "paradedb",
        "perform_setup": False,
    }
    params.update(kwargs)
    return ParadeDBVectorStore(**params)


class _FakeRow:
    """Minimal stand-in for a SQLAlchemy ``Row`` returned by ``session.execute``."""

    def __init__(
        self,
        node_id: str,
        text: str,
        metadata: Dict[str, Any],
        rank: float,
        **custom: Any,
    ) -> None:
        self.node_id = node_id
        self.text = text
        self.metadata_ = metadata
        self.rank = rank
        self._custom = custom

    def _asdict(self) -> Dict[str, Any]:
        values = {
            "id": 1,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
        }
        values.update(self._custom)
        return values


class _FakeResult:
    def __init__(self, rows: Optional[List[_FakeRow]] = None) -> None:
        self._rows = list(rows or [])

    def all(self) -> List[_FakeRow]:
        return self._rows

    def fetchone(self) -> None:
        return None


class _FakeSession:
    """Context manager/session double that records executed statements."""

    def __init__(self, rows: Optional[List[_FakeRow]] = None) -> None:
        self._rows = list(rows or [])
        self.executed: List[str] = []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any, *args: Any, **kwargs: Any) -> _FakeResult:
        self.executed.append(str(statement))
        return _FakeResult(self._rows)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def connection(self) -> Any:
        raise RuntimeError("fake session has no connection")


class _FakeAsyncSession:
    def __init__(self, rows: Optional[List[_FakeRow]] = None) -> None:
        self._rows = list(rows or [])

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> _FakeResult:
        return _FakeResult(self._rows)


def test_class_name() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_inherits_from_pgvector_store() -> None:
    assert issubclass(ParadeDBVectorStore, PGVectorStore)


def test_instance_creation_does_not_connect() -> None:
    store = _make_store()

    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.perform_setup is False
    assert store.schema_name == "paradedb"
    assert store.table_name == "unit_test"
    assert store.text_search_config == "english"
    assert store.embed_dim == 1536
    assert store.use_jsonb is False
    assert store.use_halfvec is False
    # ``client`` stays ``None`` until the store actually connects.
    assert store.client is None


def test_schema_defaults_to_paradedb() -> None:
    store = _make_store(schema_name=None)
    assert store.schema_name == "paradedb"


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="test_db",
        user="postgres",
        password="password",
        table_name="from_params",
        perform_setup=False,
    )

    assert isinstance(store, ParadeDBVectorStore)
    assert store.connection_string == CONNECTION_STRING
    assert store.async_connection_string == ASYNC_CONNECTION_STRING
    assert store.table_name == "from_params"
    assert store.use_bm25 is True


def test_bm25_table_model_replaces_pgvector_model() -> None:
    store = _make_store(hybrid_search=True)

    assert store._table_class.__tablename__ == "data_unit_test"
    columns = set(store._table_class.__table__.columns.keys())
    assert {"id", "text", "metadata_", "node_id", "embedding"} <= columns
    # The BM25 model intentionally omits the tsvector column.
    assert "text_search_tsv" not in columns


def test_get_bm25_data_model_creates_expected_columns() -> None:
    model = get_bm25_data_model(
        declarative_base(), "docs", "public", False, "english", False
    )

    assert model.__tablename__ == "data_docs"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }


def test_get_bm25_data_model_use_jsonb() -> None:
    from sqlalchemy.dialects.postgresql import JSONB

    model = get_bm25_data_model(
        declarative_base(), "docs", "public", False, "english", False, use_jsonb=True
    )

    assert isinstance(model.__table__.c.metadata_.type, JSONB)


def test_get_bm25_data_model_use_halfvec() -> None:
    from pgvector.sqlalchemy import HALFVEC

    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "public",
        False,
        "english",
        False,
        use_halfvec=True,
        embed_dim=8,
    )

    assert isinstance(model.__table__.c.embedding.type, HALFVEC)


def test_get_bm25_data_model_indexes_metadata_keys() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "public",
        False,
        "english",
        False,
        indexed_metadata_keys={("author", "text")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "docs_idx_author_text" in index_names


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "docs",
            "public",
            False,
            "english",
            False,
            indexed_metadata_keys={("author", "not-a-type")},
        )


def test_build_sparse_query_uses_bm25() -> None:
    store = _make_store()

    stmt = store._build_sparse_query("who is the fox?", 5)
    sql = str(stmt)

    assert "paradedb.score" in sql
    assert "@@@" in sql
    assert "data_unit_test" in sql
    params = stmt.compile().params
    assert params["query"] == "who is the fox"
    assert params["limit"] == 5


def test_build_sparse_query_strips_special_characters() -> None:
    store = _make_store()

    stmt = store._build_sparse_query("   who' &..s | (the): <-> **fox**?!!!", 2)
    query = stmt.compile().params["query"]

    for char in ("?", "!", "'", "*", "|", "&"):
        assert char not in query


def test_build_sparse_query_requires_query_string() -> None:
    store = _make_store()

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 5)


def test_build_sparse_query_with_metadata_filters() -> None:
    store = _make_store()

    stmt = store._build_sparse_query(
        "fox", 3, metadata_filters=MetadataFilters(filters=[])
    )

    assert "paradedb.score" in str(stmt)


def test_sparse_query_with_rank_returns_rows() -> None:
    store = _make_store()
    row = _FakeRow("node-1", "fox", {"source": "test"}, 0.75, extra_field="x")
    store._session = lambda: _FakeSession([row])

    result = store._sparse_query_with_rank("fox", 1)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].text == "fox"
    assert result[0].metadata == {"source": "test"}
    assert result[0].similarity == 0.75
    assert result[0].custom_fields == {"extra_field": "x"}


async def test_async_sparse_query_with_rank_returns_rows() -> None:
    store = _make_store()
    row = _FakeRow("node-1", "fox", {"source": "test"}, 0.5)
    store._async_session = lambda: _FakeAsyncSession([row])

    result = await store._async_sparse_query_with_rank("fox", 1)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].similarity == 0.5


def test_create_extension_creates_pg_search() -> None:
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_extension()

    assert any("vector" in stmt for stmt in session.executed)
    assert any("pg_search" in stmt for stmt in session.executed)


def test_create_bm25_index() -> None:
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_bm25_index()

    assert len(session.executed) == 1
    assert "bm25" in session.executed[0]
    assert "data_unit_test_bm25_idx" in session.executed[0]


def test_initialize_creates_bm25_index(monkeypatch: Any) -> None:
    store = _make_store(perform_setup=True)
    session = _FakeSession()

    def _fake_connect(self: ParadeDBVectorStore) -> None:
        self._session = lambda: session

    monkeypatch.setattr(ParadeDBVectorStore, "_connect", _fake_connect)

    store._initialize()

    assert store._is_initialized is True
    assert any("bm25" in stmt for stmt in session.executed)
