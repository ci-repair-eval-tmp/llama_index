from typing import NamedTuple

import pytest
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb.base import (
    ParadeDBVectorStore,
    get_bm25_data_model,
)
from llama_index.vector_stores.postgres.base import DBEmbeddingRow, PGVectorStore
from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy.dialects.postgresql import JSON, JSONB
from sqlalchemy.orm import declarative_base


class _Row(NamedTuple):
    id: int
    node_id: str
    text: str
    metadata_: dict
    rank: float
    extra: str


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _Begin:
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _AsyncBegin:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class _FakeSession:
    def __init__(self, result=None, error=None, fail_on_execute=None):
        self.result = result
        self.error = error
        self.fail_on_execute = fail_on_execute
        self.statements = []
        self.execute_count = 0
        self.committed = False
        self.rolled_back = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def begin(self):
        return _Begin()

    def execute(self, statement):
        self.execute_count += 1
        self.statements.append(str(statement))
        if self.error is not None and self.execute_count == self.fail_on_execute:
            raise self.error
        return self.result

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class _FakeAsyncSession(_FakeSession):
    def begin(self):
        return _AsyncBegin()

    async def execute(self, statement):
        return super().execute(statement)


class _AsyncSessionContext:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *exc_info):
        return False


def _make_store(**kwargs):
    params = {
        "host": "localhost",
        "port": 5432,
        "database": "paradedb_unit",
        "user": "postgres",
        "password": "postgres",
        "table_name": "unit_docs",
        "schema_name": "paradedb",
        "perform_setup": False,
    }
    params.update(kwargs)
    return ParadeDBVectorStore.from_params(**params)


def test_class_name():
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_from_params_builds_connection_strings():
    store = _make_store(use_halfvec=True, embed_dim=8, hybrid_search=True)

    assert isinstance(store, ParadeDBVectorStore)
    assert store.connection_string == (
        "postgresql+psycopg2://postgres:postgres@localhost:5432/paradedb_unit"
    )
    assert store.async_connection_string == (
        "postgresql+asyncpg://postgres:postgres@localhost:5432/paradedb_unit"
    )
    assert store.table_name == "unit_docs"
    assert store.schema_name == "paradedb"
    assert store.use_bm25 is True
    assert store.embed_dim == 8
    assert store.use_halfvec is True
    assert store.hybrid_search is True
    assert store._table_class.__name__ == "Dataunit_docs"
    assert store._table_class.__tablename__ == "data_unit_docs"


def test_from_params_accepts_explicit_connection_strings():
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql://user:pass@db:5432/custom",
        async_connection_string="postgresql+asyncpg://user:pass@db:5432/custom",
        table_name="Custom_Docs",
        schema_name="Custom_Schema",
        perform_setup=False,
    )

    assert store.connection_string == "postgresql://user:pass@db:5432/custom"
    assert store.async_connection_string == (
        "postgresql+asyncpg://user:pass@db:5432/custom"
    )
    assert store.table_name == "custom_docs"
    assert store.schema_name == "custom_schema"


@pytest.mark.parametrize("use_jsonb,use_halfvec", [(False, False), (True, False), (False, True)])
def test_get_bm25_data_model_options(use_jsonb, use_halfvec):
    base = declarative_base()
    model = get_bm25_data_model(
        base,
        "options_docs",
        "paradedb",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=False,
        embed_dim=4,
        use_jsonb=use_jsonb,
        use_halfvec=use_halfvec,
    )

    assert model.__tablename__ == "data_options_docs"
    assert model.__table__.schema == "paradedb"
    assert list(model.__table__.columns.keys()) == [
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    ]
    assert model.__table__.c.text.nullable is False
    assert isinstance(model.__table__.c.metadata_.type, JSON)
    if use_jsonb:
        assert isinstance(model.__table__.c.metadata_.type, JSONB)
    else:
        assert not isinstance(model.__table__.c.metadata_.type, JSONB)
    if use_halfvec:
        assert isinstance(model.__table__.c.embedding.type, HALFVEC)
    else:
        assert isinstance(model.__table__.c.embedding.type, Vector)
        assert not isinstance(model.__table__.c.embedding.type, HALFVEC)


def test_get_bm25_data_model_creates_metadata_indices():
    base = declarative_base()
    model = get_bm25_data_model(
        base,
        "indexed_docs",
        "paradedb",
        hybrid_search=False,
        text_search_config="english",
        cache_okay=True,
        indexed_metadata_keys={("category", "text"), ("count", "integer")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "indexed_docs_idx_category_text" in index_names
    assert "indexed_docs_idx_count_integer" in index_names


def test_get_bm25_data_model_rejects_unknown_metadata_type():
    base = declarative_base()
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            base,
            "invalid_docs",
            "paradedb",
            hybrid_search=False,
            text_search_config="english",
            cache_okay=False,
            indexed_metadata_keys={("category", "not-a-real-type")},
        )


def test_build_sparse_query_uses_bm25(caplog):
    store = _make_store()
    filters = MetadataFilters(filters=[MetadataFilter(key="category", value="fox")])

    with caplog.at_level("WARNING"):
        stmt = store._build_sparse_query("who is the fox?!", 5, filters)

    sql = str(stmt)
    assert "paradedb.score(id) AS rank" in sql
    assert "FROM paradedb.data_unit_docs" in sql
    assert "WHERE text @@@ :query" in sql
    assert "ORDER BY rank DESC" in sql
    assert dict(stmt.compile().params) == {"query": "who is the fox", "limit": 5}
    assert any(
        "Metadata filters not fully implemented for BM25 raw SQL" in record.getMessage()
        for record in caplog.records
    )


def test_build_sparse_query_requires_query_string():
    store = _make_store()
    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 5)


def test_build_sparse_query_delegates_when_bm25_disabled(monkeypatch):
    store = _make_store()
    store.use_bm25 = False
    calls = []

    def fake_parent(self, query_str, limit, metadata_filters=None, **kwargs):
        calls.append((query_str, limit, metadata_filters, kwargs))
        return "parent-statement"

    monkeypatch.setattr(PGVectorStore, "_build_sparse_query", fake_parent)

    assert store._build_sparse_query("fox", 2, None, extra=True) == "parent-statement"
    assert calls == [("fox", 2, None, {"extra": True})]


def _embedding_row():
    return _Row(
        id=1,
        node_id="node-1",
        text="the quick brown fox",
        metadata_={"category": "animal"},
        rank=0.75,
        extra="kept",
    )


def test_sparse_query_with_rank_uses_bm25():
    store = _make_store()
    session = _FakeSession(result=_Result([_embedding_row()]))
    store._session = lambda: session

    rows = store._sparse_query_with_rank("fox", 2)

    assert rows == [
        DBEmbeddingRow(
            node_id="node-1",
            text="the quick brown fox",
            metadata={"category": "animal"},
            custom_fields={"extra": "kept"},
            similarity=0.75,
        )
    ]


def test_sparse_query_with_rank_delegates_when_bm25_disabled(monkeypatch):
    store = _make_store()
    store.use_bm25 = False
    calls = []

    def fake_parent(self, query_str=None, limit=10, metadata_filters=None):
        calls.append((query_str, limit, metadata_filters))
        return ["parent-row"]

    monkeypatch.setattr(PGVectorStore, "_sparse_query_with_rank", fake_parent)

    assert store._sparse_query_with_rank("fox", 3) == ["parent-row"]
    assert calls == [("fox", 3, None)]


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_uses_bm25():
    store = _make_store()
    session = _FakeAsyncSession(result=_Result([_embedding_row()]))
    store._async_session = lambda: _AsyncSessionContext(session)

    rows = await store._async_sparse_query_with_rank("fox", 2)

    assert rows == [
        DBEmbeddingRow(
            node_id="node-1",
            text="the quick brown fox",
            metadata={"category": "animal"},
            custom_fields={"extra": "kept"},
            similarity=0.75,
        )
    ]


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_delegates_when_bm25_disabled(monkeypatch):
    store = _make_store()
    store.use_bm25 = False
    calls = []

    async def fake_parent(self, query_str=None, limit=10, metadata_filters=None):
        calls.append((query_str, limit, metadata_filters))
        return ["parent-row"]

    monkeypatch.setattr(PGVectorStore, "_async_sparse_query_with_rank", fake_parent)

    assert await store._async_sparse_query_with_rank("fox", 3) == ["parent-row"]
    assert calls == [("fox", 3, None)]


def test_create_extension_creates_pg_search_when_bm25_enabled():
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    store._create_extension()

    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in session.statements)
    assert any("CREATE EXTENSION IF NOT EXISTS pg_search" in sql for sql in session.statements)
    assert session.committed is True


def test_create_extension_skips_pg_search_when_bm25_disabled():
    store = _make_store()
    store.use_bm25 = False
    session = _FakeSession()
    store._session = lambda: session

    store._create_extension()

    assert len(session.statements) == 1
    assert "vector" in session.statements[0]
    assert "pg_search" not in session.statements[0]


def test_create_extension_ignores_pg_search_failure(caplog):
    store = _make_store()
    session = _FakeSession(error=RuntimeError("pg_search unavailable"), fail_on_execute=2)
    store._session = lambda: session

    with caplog.at_level("WARNING"):
        store._create_extension()

    assert any("pg_search extension not created" in record.getMessage() for record in caplog.records)


def test_create_bm25_index_executes_ddl(caplog):
    store = _make_store()
    session = _FakeSession()
    store._session = lambda: session

    with caplog.at_level("INFO"):
        store._create_bm25_index()

    assert len(session.statements) == 1
    assert "USING bm25 (id, text)" in session.statements[0]
    assert "paradedb.data_unit_docs" in session.statements[0]
    assert "data_unit_docs_bm25_idx" in session.statements[0]
    assert session.committed is True
    assert any("BM25 index created" in record.getMessage() for record in caplog.records)


def test_create_bm25_index_rolls_back_and_reraises():
    store = _make_store()
    session = _FakeSession(error=RuntimeError("bm25 failed"), fail_on_execute=1)
    store._session = lambda: session

    with pytest.raises(RuntimeError, match="bm25 failed"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index(monkeypatch):
    store = _make_store(perform_setup=True)
    store._is_initialized = False
    calls = []

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: calls.append("parent"))
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("bm25"),
    )

    store._initialize()

    assert calls == ["parent", "bm25"]


def test_initialize_skips_bm25_index_without_setup(monkeypatch):
    store = _make_store(perform_setup=False)
    store._is_initialized = False
    calls = []

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: calls.append("parent"))
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("bm25"),
    )

    store._initialize()

    assert calls == ["parent"]


def test_initialize_does_nothing_when_already_initialized(monkeypatch):
    store = _make_store(perform_setup=True)
    store._is_initialized = True
    calls = []

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: calls.append("parent"))
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("bm25"),
    )

    store._initialize()

    assert calls == []


def test_initialize_ignores_bm25_index_failure_by_default(monkeypatch):
    store = _make_store(perform_setup=True)
    store._is_initialized = False

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def fail(self):
        raise RuntimeError("bm25 failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", fail)

    store._initialize()


def test_initialize_reraises_bm25_index_failure_when_configured(monkeypatch):
    store = _make_store(perform_setup=True)
    store._is_initialized = False
    store.initialization_fail_on_error = True

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def fail(self):
        raise RuntimeError("bm25 failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", fail)

    with pytest.raises(RuntimeError, match="bm25 failed"):
        store._initialize()
