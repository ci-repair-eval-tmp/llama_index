from collections import namedtuple

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

PARAMS = {
    "host": "localhost",
    "port": 5432,
    "database": "unit_test_db",
    "user": "postgres",
    "password": "mark90",
    "table_name": "unit_test",
    "schema_name": "paradedb",
    "embed_dim": 2,
    "perform_setup": False,
}

ResultRow = namedtuple("ResultRow", ["id", "node_id", "text", "metadata_", "rank"])


def _make_store(**overrides):
    """Build a store without connecting to a database."""
    return ParadeDBVectorStore.from_params(**{**PARAMS, **overrides})


def _set_session(pg, session):
    # PrivateAttr on a pydantic model, so bypass pydantic validation.
    object.__setattr__(pg, "_session", lambda: session)


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _FakeSession:
    """Minimal sync session context manager used by the store internals."""

    def __init__(self, rows=None, fail_on=None, fail_contains=None):
        self.rows = rows or []
        self.fail_on = fail_on
        self.fail_contains = fail_contains
        self.calls = 0
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def begin(self):
        return self

    def execute(self, statement):
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError("fake execute failure")
        if self.fail_contains is not None and self.fail_contains in str(statement):
            raise RuntimeError("fake execute failure")
        self.executed.append(statement)
        return _FakeResult(self.rows)

    def commit(self):
        pass

    def rollback(self):
        pass


class _FakeAsyncSession(_FakeSession):
    """Minimal async session context manager used by the store internals."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False

    async def execute(self, statement):
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError("fake execute failure")
        self.executed.append(statement)
        return _FakeResult(self.rows)


def test_constructor_builds_bm25_table_model():
    pg = _make_store(use_bm25=True)

    assert isinstance(pg, ParadeDBVectorStore)
    assert pg.use_bm25 is True
    assert pg._table_class.__tablename__ == "data_unit_test"


def test_constructor_without_bm25_keeps_parent_model():
    pg = _make_store(use_bm25=False, hybrid_search=True)

    assert pg.use_bm25 is False
    assert pg._table_class.__tablename__ == "data_unit_test"


def test_class_name():
    assert ParadeDBVectorStore.class_name() == "ParadeDBVectorStore"


def test_invalid_indexed_metadata_type_raises():
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "unit_test",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys={("key", "unsupported")},
        )


def test_build_sparse_query_uses_bm25():
    pg = _make_store(use_bm25=True)

    stmt = pg._build_sparse_query("who is the fox?", 2)

    sql = str(stmt)
    assert "paradedb.score" in sql
    assert "data_unit_test" in sql


def test_build_sparse_query_requires_query_str():
    pg = _make_store(use_bm25=True)

    with pytest.raises(ValueError):
        pg._build_sparse_query(None, 2)


def test_build_sparse_query_with_metadata_filters():
    pg = _make_store(use_bm25=True)

    stmt = pg._build_sparse_query("fox", 2, metadata_filters=["key"])

    assert "paradedb.score" in str(stmt)


def test_build_sparse_query_delegates_without_bm25():
    pg = _make_store(use_bm25=False, hybrid_search=True)

    stmt = pg._build_sparse_query("fox", 2)

    assert stmt is not None


def test_create_extension_creates_pg_search_extension():
    pg = _make_store(use_bm25=True)
    session = _FakeSession()
    _set_session(pg, session)

    pg._create_extension()

    # The parent creates the vector extension, then pg_search is created.
    assert session.calls >= 2


def test_create_extension_logs_failure():
    pg = _make_store(use_bm25=True)
    session = _FakeSession(fail_contains="pg_search")
    _set_session(pg, session)

    # A missing pg_search extension is logged, not raised.
    pg._create_extension()

    assert session.calls >= 2


def test_create_bm25_index():
    pg = _make_store(use_bm25=True)
    session = _FakeSession()
    _set_session(pg, session)

    pg._create_bm25_index()

    assert session.calls == 1


def test_create_bm25_index_reraises():
    pg = _make_store(use_bm25=True)
    session = _FakeSession(fail_on=1)
    _set_session(pg, session)

    with pytest.raises(RuntimeError):
        pg._create_bm25_index()


def test_initialize_creates_bm25_index(monkeypatch):
    pg = _make_store(use_bm25=True, perform_setup=True)
    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    session = _FakeSession()
    _set_session(pg, session)
    object.__setattr__(pg, "_is_initialized", False)

    pg._initialize()

    assert session.calls == 1


def test_initialize_warns_and_reraises(monkeypatch):
    pg = _make_store(use_bm25=True, perform_setup=True)
    pg.initialization_fail_on_error = True
    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def _raise(self):
        raise RuntimeError("bm25 index failure")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", _raise)
    object.__setattr__(pg, "_is_initialized", False)

    with pytest.raises(RuntimeError):
        pg._initialize()


def test_sparse_query_with_rank_returns_rows():
    pg = _make_store(use_bm25=True)
    session = _FakeSession(
        rows=[ResultRow(1, "node-1", "hello", {"key": "value"}, 0.5)]
    )
    _set_session(pg, session)

    rows = pg._sparse_query_with_rank("hello", 1)

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
    assert rows[0].similarity == 0.5


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_returns_rows():
    pg = _make_store(use_bm25=True)
    session = _FakeAsyncSession(
        rows=[ResultRow(1, "node-1", "hello", {"key": "value"}, 0.5)]
    )
    object.__setattr__(pg, "_async_session", lambda: session)

    rows = await pg._async_sparse_query_with_rank("hello", 1)

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
