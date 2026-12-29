"""Database-free tests for the ParadeDB vector store integration.

``tests/test_paradedb.py`` exercises the integration end to end, but requires a
running ParadeDB instance (see ``tests/README.md``); every test there is
skipped when no database is reachable, which is the case in CI.  The tests
below only touch the deterministic, database-free behaviour of the integration
(parameter plumbing, table/index model construction and SQL building) so the
new code is actually executed by the test suite when ParadeDB is unavailable.
"""

from typing import Any

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model

PARAMS: dict = {
    "host": "localhost",
    "user": "postgres",
    "password": "mark90",
    "port": 5432,
}

TEST_EMBED_DIM = 2


def _make_store(table_name: str = "unit_table", **kwargs: Any) -> ParadeDBVectorStore:
    """Build a store without connecting to (or touching) a database."""
    return ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database="unit_db",
        table_name=table_name,
        schema_name="paradedb",
        embed_dim=TEST_EMBED_DIM,
        perform_setup=False,
        **kwargs,
    )


class _FakeRow:
    """Mimics the ``sqlalchemy.engine.Row`` interface used by the store."""

    def __init__(self, node_id: str, text: str, metadata: dict, rank: float) -> None:
        self.id = 1
        self.node_id = node_id
        self.text = text
        self.metadata_ = metadata
        self.rank = rank

    def _asdict(self) -> dict:
        return {
            "id": self.id,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
        }


class _FakeResult:
    def __init__(self, rows: Any) -> None:
        self._rows = rows

    def all(self) -> Any:
        return list(self._rows)


class _FakeSession:
    """Minimal sync session double: records statements, can fail on demand."""

    def __init__(self, rows: Any = None, fail_on: str = "") -> None:
        self.executed: list = []
        self.commits = 0
        self.rollbacks = 0
        self._rows = rows or []
        self._fail_on = fail_on

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any) -> Any:
        sql = str(statement)
        if self._fail_on and self._fail_on in sql:
            raise RuntimeError(f"statement failed: {sql}")
        self.executed.append(sql)
        return _FakeResult(self._rows)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class _FakeAsyncSession:
    """Minimal async session double used by the async code paths."""

    def __init__(self, rows: Any = None) -> None:
        self._rows = rows or []

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any) -> Any:
        return _FakeResult(self._rows)


def test_class_name() -> None:
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_from_params_builds_connection_strings() -> None:
    store = _make_store()

    assert (
        store.connection_string
        == "postgresql+psycopg2://postgres:mark90@localhost:5432/unit_db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://postgres:mark90@localhost:5432/unit_db"
    )


def test_from_params_prefers_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://user:pw@db:5432/custom",
        async_connection_string="postgresql+asyncpg://user:pw@db:5432/custom",
        table_name="unit_table",
        schema_name="paradedb",
        embed_dim=TEST_EMBED_DIM,
        perform_setup=False,
    )

    assert store.connection_string == "postgresql+psycopg2://user:pw@db:5432/custom"
    assert (
        store.async_connection_string == "postgresql+asyncpg://user:pw@db:5432/custom"
    )


def test_default_store_uses_bm25_table_model() -> None:
    store = _make_store(table_name="Unit_Table", hybrid_search=True)

    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.hybrid_search is True
    assert store.table_name == "unit_table"
    assert store.schema_name == "paradedb"
    assert store.embed_dim == TEST_EMBED_DIM
    assert store.perform_setup is False

    table = store._table_class.__table__
    assert store._table_class.__tablename__ == "data_unit_table"
    assert table.schema == "paradedb"
    # the BM25 model drops the ts_vector column used by PGVectorStore
    assert "text_search_tsv" not in table.columns


def test_use_bm25_false_keeps_the_parent_table_model() -> None:
    store = _make_store(hybrid_search=True, use_bm25=False)

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_unit_table"
    # the inherited model still carries the ts_vector column
    assert "text_search_tsv" in store._table_class.__table__.columns


def test_initialize_wires_engines_without_connecting() -> None:
    store = _make_store(hybrid_search=True)

    assert store.client is None

    store._initialize()

    # engines are created lazily and no connection is opened here
    assert store.client is not None


def test_use_jsonb_and_halfvec_are_propagated() -> None:
    store = _make_store(
        table_name="unit_halfvec",
        hybrid_search=True,
        use_jsonb=True,
        use_halfvec=True,
    )

    assert store.use_jsonb is True
    assert store.use_halfvec is True

    columns = store._table_class.__table__.columns
    assert isinstance(columns["metadata_"].type, JSONB)
    assert type(columns["embedding"].type).__name__ == "HALFVEC"


def test_get_bm25_data_model_creates_expected_table() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "unit_tbl",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=TEST_EMBED_DIM,
    )

    assert model.__tablename__ == "data_unit_tbl"
    assert model.__table__.schema == "paradedb"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    assert "text_search_tsv" not in model.__table__.columns


def test_get_bm25_data_model_rejects_unknown_metadata_types() -> None:
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "unit_tbl",
            "paradedb",
            True,
            "english",
            False,
            embed_dim=TEST_EMBED_DIM,
            indexed_metadata_keys={("test_key", "not-a-pg-type")},
        )


def test_build_sparse_query_uses_bm25_scoring() -> None:
    store = _make_store(hybrid_search=True)

    stmt = store._build_sparse_query("who is the fox?", 2)
    query = str(stmt)

    assert "@@@" in query
    assert "paradedb.score" in query
    assert "paradedb.data_unit_table" in query


def test_build_sparse_query_accepts_metadata_filters() -> None:
    store = _make_store(hybrid_search=True)
    filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    stmt = store._build_sparse_query("fox", 2, metadata_filters=filters)

    assert "@@@" in str(stmt)


def test_build_sparse_query_requires_a_query_string() -> None:
    store = _make_store(hybrid_search=True)

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_falls_back_to_tsvector_when_bm25_is_disabled() -> None:
    store = _make_store(hybrid_search=True, use_bm25=False)

    stmt = store._build_sparse_query("who is the fox?", 2)
    query = str(stmt.compile(dialect=postgresql.dialect()))

    assert "to_tsquery" in query
    assert "ts_rank" in query
    assert "@@" in query


def test_sparse_query_with_rank_requires_a_query_string() -> None:
    store = _make_store(hybrid_search=True)

    with pytest.raises(ValueError):
        store._sparse_query_with_rank(None, 2)


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_requires_a_query_string() -> None:
    store = _make_store(hybrid_search=True)

    with pytest.raises(ValueError):
        await store._async_sparse_query_with_rank(None, 2)

def test_create_extension_creates_vector_and_pg_search() -> None:
    store = _make_store(hybrid_search=True)
    session = _FakeSession()
    store._session = lambda: session

    store._create_extension()

    executed = "\n".join(session.executed)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in executed
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in executed
    assert session.commits >= 2


def test_create_bm25_index_creates_bm25_index() -> None:
    store = _make_store(hybrid_search=True)
    session = _FakeSession()
    store._session = lambda: session

    store._create_bm25_index()

    assert len(session.executed) == 1
    statement = session.executed[0]
    assert "CREATE INDEX IF NOT EXISTS data_unit_table_bm25_idx" in statement
    assert "ON paradedb.data_unit_table" in statement
    assert "USING bm25 (id, text)" in statement
    assert "key_field = 'id'" in statement
    assert session.commits == 1


def test_create_bm25_index_rolls_back_and_reraises() -> None:
    store = _make_store(hybrid_search=True)
    session = _FakeSession(fail_on="CREATE INDEX")
    store._session = lambda: session

    with pytest.raises(RuntimeError):
        store._create_bm25_index()

    assert session.rollbacks == 1


def test_sparse_query_with_rank_maps_rows() -> None:
    store = _make_store(hybrid_search=True)
    rows = [_FakeRow("aaa", "lorem ipsum", {"test_key": "test_value"}, 0.5)]
    store._session = lambda: _FakeSession(rows=rows)

    results = store._sparse_query_with_rank("fox", 2)

    assert [result.node_id for result in results] == ["aaa"]
    assert results[0].text == "lorem ipsum"
    assert results[0].metadata == {"test_key": "test_value"}
    assert results[0].similarity == 0.5
    assert results[0].custom_fields == {}


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_maps_rows() -> None:
    store = _make_store(hybrid_search=True)
    rows = [_FakeRow("bbb", "dolor sit amet", {}, 0.25)]
    store._async_session = lambda: _FakeAsyncSession(rows=rows)

    results = await store._async_sparse_query_with_rank("fox", 2)

    assert [result.node_id for result in results] == ["bbb"]
    assert results[0].similarity == 0.25
