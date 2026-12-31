"""
Database-free unit tests for the ParadeDB vector store.

The integration tests in ``test_paradedb.py`` require a live ParadeDB server.
The tests below exercise the model and query construction logic that does not
need a database connection, so they also provide coverage in CI environments
where no ParadeDB instance is available.
"""

from collections import namedtuple
from typing import Any, Optional, cast

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model

PARAMS: dict[str, Any] = {
    "host": "localhost",
    "port": 5432,
    "database": "test_vector_db",
    "user": "postgres",
    "password": "mark90",
}


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    """Build a store without opening a database connection."""
    return ParadeDBVectorStore.from_params(
        **PARAMS,
        table_name="lorem_ipsum",
        schema_name="paradedb",
        perform_setup=False,
        **kwargs,
    )


def test_get_bm25_data_model_defaults() -> None:
    """The BM25 table model has the expected name and columns."""
    model = get_bm25_data_model(
        declarative_base(),
        "lorem_ipsum",
        "paradedb",
        False,
        "english",
        False,
        embed_dim=2,
    )
    assert model.__tablename__ == "data_lorem_ipsum"
    assert model.__name__ == "Datalorem_ipsum"
    assert "embedding" in model.__table__.columns
    assert "text_search_tsv" not in model.__table__.columns


def test_get_bm25_data_model_with_options() -> None:
    """JSONB storage, half vectors, and metadata indexes are supported."""
    model = get_bm25_data_model(
        declarative_base(),
        "lorem_ipsum",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys=cast(Any, {("test_key", "text")}),
    )
    assert model.__tablename__ == "data_lorem_ipsum"
    assert "embedding" in model.__table__.columns
    assert "text_search_tsv" not in model.__table__.columns


def test_get_bm25_data_model_rejects_invalid_metadata_type() -> None:
    """Invalid indexed metadata types raise a clear error."""
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "lorem_ipsum",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys=cast(Any, {("test_key", "not-a-type")}),
        )


def test_from_params_initializes_bm25_table() -> None:
    """from_params builds the BM25 table without connecting."""
    store = _make_store(use_bm25=True)
    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.client is None
    assert store._table_class.__tablename__ == "data_lorem_ipsum"
    assert "text_search_tsv" not in store._table_class.__table__.columns


def test_class_name() -> None:
    """The store reports its ParadeDB class name."""
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_build_sparse_query_uses_bm25() -> None:
    """BM25 sparse queries use ParadeDB scoring."""
    store = _make_store(use_bm25=True)
    stmt = store._build_sparse_query("who is the fox?", 2)
    sql = str(stmt)
    assert "paradedb.score" in sql
    assert "lorem_ipsum" in sql


def test_build_sparse_query_requires_query_string() -> None:
    """A query string is required for sparse queries."""
    store = _make_store(use_bm25=True)
    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_with_metadata_filters() -> None:
    """Metadata filters are accepted for BM25 queries."""
    store = _make_store(use_bm25=True)
    metadata_filter = MetadataFilter(key="test_key", value="test_value")
    filters = MetadataFilters(filters=[metadata_filter])
    stmt = store._build_sparse_query("fox", 2, filters)
    assert "paradedb.score" in str(stmt)


_ROW = namedtuple("_ROW", ["id", "node_id", "text", "metadata_", "rank"])


class _FakeResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return self._rows


class _FakeTransaction:
    def __enter__(self) -> "_FakeTransaction":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


class _FakeSession:
    def __init__(
        self,
        rows: Optional[list[Any]] = None,
        fail_on: Optional[str] = None,
    ) -> None:
        self._result = _FakeResult(rows or [])
        self._fail_on = fail_on
        self.attempted: list[Any] = []
        self.executed: list[Any] = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def begin(self) -> _FakeTransaction:
        return _FakeTransaction()

    def execute(self, statement: Any) -> _FakeResult:
        self.attempted.append(statement)
        if self._fail_on is not None and self._fail_on in str(statement):
            raise RuntimeError("boom")
        self.executed.append(statement)
        return self._result

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


def _bind_session(store: ParadeDBVectorStore, session: _FakeSession) -> None:
    store._session = cast(Any, lambda: session)


def test_sparse_query_with_rank_uses_bm25() -> None:
    """BM25 sparse results are mapped to DBEmbeddingRow instances."""
    row = _ROW(1, "aaa", "lorem", {"k": "v"}, 0.9)
    store = _make_store(use_bm25=True)
    _bind_session(store, _FakeSession(rows=[row]))
    rows = store._sparse_query_with_rank("fox", 2)
    assert len(rows) == 1
    assert rows[0].node_id == "aaa"
    assert rows[0].similarity == 0.9
    assert rows[0].custom_fields == {}


def test_create_bm25_index_executes_ddl() -> None:
    """The BM25 index DDL is executed and committed."""
    store = _make_store(use_bm25=True)
    session = _FakeSession()
    _bind_session(store, session)
    store._create_bm25_index()
    assert session.committed is True
    assert any("bm25" in str(statement) for statement in session.executed)


def test_create_bm25_index_propagates_failures() -> None:
    """Index creation errors roll back and propagate."""
    store = _make_store(use_bm25=True)
    session = _FakeSession(fail_on="bm25")
    _bind_session(store, session)
    with pytest.raises(RuntimeError, match="boom"):
        store._create_bm25_index()
    assert session.rolled_back is True


def test_create_extension_creates_pg_search() -> None:
    """The pg_search extension is created for BM25 stores."""
    store = _make_store(use_bm25=True)
    session = _FakeSession()
    _bind_session(store, session)
    store._create_extension()
    assert any("pg_search" in str(statement) for statement in session.executed)
    assert session.committed is True


def test_create_extension_swallows_pg_search_failure() -> None:
    """A missing pg_search extension does not break store creation."""
    store = _make_store(use_bm25=True)
    session = _FakeSession(fail_on="pg_search")
    _bind_session(store, session)
    store._create_extension()
    assert any("pg_search" in str(statement) for statement in session.attempted)
