"""Unit tests for the ParadeDB vector store that do not require a database."""

from collections import namedtuple
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import pytest
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore
from sqlalchemy.orm import declarative_base

TEST_EMBED_DIM = 2

_Record = namedtuple(
    "_Record", ["id", "node_id", "text", "metadata_", "rank", "extra"]
)


class _FakeResult:
    def __init__(self, rows: Optional[List[Any]] = None) -> None:
        self._rows = rows or []

    def all(self) -> List[Any]:
        return self._rows


class _FakeTransaction:
    def __enter__(self) -> "_FakeTransaction":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False


class _FakeSession:
    def __init__(self, rows: Optional[List[Any]] = None) -> None:
        self.statements: List[Any] = []
        self.committed = False
        self.rolled_back = False
        self._rows = rows or []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> _FakeTransaction:
        return _FakeTransaction()

    def execute(self, statement: Any) -> _FakeResult:
        self.statements.append(statement)
        return _FakeResult(self._rows)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class _FailingExecuteSession(_FakeSession):
    def execute(self, statement: Any) -> _FakeResult:
        raise RuntimeError("boom")


class _FakeSessionFactory:
    def __init__(self, session: _FakeSession) -> None:
        self.session = session

    def __call__(self) -> _FakeSession:
        return self.session


class _FakeAsyncTransaction:
    async def __aenter__(self) -> "_FakeAsyncTransaction":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False


class _FakeAsyncSession:
    def __init__(self, rows: Optional[List[Any]] = None) -> None:
        self._rows = rows or []

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> _FakeAsyncTransaction:
        return _FakeAsyncTransaction()

    async def execute(self, statement: Any) -> _FakeResult:
        return _FakeResult(self._rows)


class _FakeAsyncSessionFactory:
    def __init__(self, session: _FakeAsyncSession) -> None:
        self.session = session

    def __call__(self) -> _FakeAsyncSession:
        return self.session


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    params: Dict[str, Any] = {
        "table_name": "docs",
        "schema_name": "paradedb",
        "perform_setup": False,
        "embed_dim": TEST_EMBED_DIM,
    }
    params.update(kwargs)
    return ParadeDBVectorStore(**params)


def _row(node_id: str) -> Any:
    return _Record(
        id=1,
        node_id=node_id,
        text=f"text-{node_id}",
        metadata_={"key": "value"},
        rank=0.5,
        extra="custom",
    )


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        declarative_base(), "docs", "paradedb", False, "english", False
    )

    assert model.__tablename__ == "data_docs"
    assert model.__name__ == "Datadocs"
    assert model.__table_args__[-1] == {"schema": "paradedb"}


def test_get_bm25_data_model_options() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "docs",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text"), ("count", "integer")},
    )

    assert model.__tablename__ == "data_docs"
    assert len(model.__table_args__) == 3


def test_get_bm25_data_model_rejects_invalid_indexed_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "docs",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys={("bad", "not-a-type")},  # type: ignore[arg-type]
        )


def test_class_name_and_bm25_model() -> None:
    store = _make_store(use_bm25=True)

    assert store.class_name() == "ParadeDBVectorStore"
    assert store.use_bm25 is True
    assert store._table_class.__tablename__ == "data_docs"


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="db",
        user="user",
        password="password",
        table_name="docs",
        schema_name="paradedb",
        perform_setup=False,
        embed_dim=TEST_EMBED_DIM,
    )

    assert (
        str(store.connection_string)
        == "postgresql+psycopg2://user:password@localhost:5432/db"
    )
    assert (
        str(store.async_connection_string)
        == "postgresql+asyncpg://user:password@localhost:5432/db"
    )
    assert store.use_bm25 is True


def test_from_params_honors_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://explicit/db",
        async_connection_string="postgresql+asyncpg://explicit/db",
        table_name="docs",
        schema_name="paradedb",
        perform_setup=False,
        embed_dim=TEST_EMBED_DIM,
        use_bm25=False,
    )

    assert str(store.connection_string) == "postgresql+psycopg2://explicit/db"
    assert str(store.async_connection_string) == "postgresql+asyncpg://explicit/db"
    assert store.use_bm25 is False


def test_build_sparse_query_bm25() -> None:
    store = _make_store(use_bm25=True, hybrid_search=True)

    statement = store._build_sparse_query("who is the fox?", 5)

    assert "paradedb.score(id) AS rank" in str(statement)
    assert "LIMIT :limit" in str(statement)
    assert statement._bindparams["query"].value == "who is the fox"


def test_build_sparse_query_removes_special_characters() -> None:
    store = _make_store(use_bm25=True, hybrid_search=True)

    statement = store._build_sparse_query("who's &..s (the): **fox**?!!!", 2)

    query = statement._bindparams["query"].value
    assert "fox" in query
    assert "?" not in query
    assert "&" not in query


def test_build_sparse_query_requires_query_str() -> None:
    store = _make_store(use_bm25=True, hybrid_search=True)

    with pytest.raises(ValueError, match="query_str"):
        store._build_sparse_query(None, 5)


def test_build_sparse_query_warns_for_metadata_filters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _make_store(use_bm25=True, hybrid_search=True)
    filters = MetadataFilters(filters=[MetadataFilter(key="category", value="fox")])

    with caplog.at_level("WARNING"):
        statement = store._build_sparse_query("fox", 2, filters)

    assert "Metadata filters not fully implemented" in caplog.text
    assert "LIMIT :limit" in str(statement)


def test_build_sparse_query_delegates_when_bm25_disabled() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)

    statement = store._build_sparse_query("fox", 2)

    assert statement is not None


def test_create_extension_adds_pg_search() -> None:
    store = _make_store(use_bm25=True)
    session = _FakeSession()
    store._session = _FakeSessionFactory(session)  # type: ignore[assignment]

    with patch.object(PGVectorStore, "_create_extension") as parent:
        store._create_extension()

    parent.assert_called_once_with()
    assert any("pg_search" in str(statement) for statement in session.statements)
    assert session.committed is True


def test_create_extension_skips_pg_search_when_bm25_disabled() -> None:
    store = _make_store(use_bm25=False)
    session = _FakeSession()
    store._session = _FakeSessionFactory(session)  # type: ignore[assignment]

    with patch.object(PGVectorStore, "_create_extension") as parent:
        store._create_extension()

    parent.assert_called_once_with()
    assert session.statements == []


def test_create_extension_logs_pg_search_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _make_store(use_bm25=True)
    store._session = _FakeSessionFactory(  # type: ignore[assignment]
        _FailingExecuteSession()
    )

    with patch.object(PGVectorStore, "_create_extension"):
        with caplog.at_level("WARNING"):
            store._create_extension()

    assert "pg_search extension not created" in caplog.text


def test_create_bm25_index_executes_bm25_ddl() -> None:
    store = _make_store(use_bm25=True)
    session = _FakeSession()
    store._session = _FakeSessionFactory(session)  # type: ignore[assignment]

    store._create_bm25_index()

    assert any("USING bm25" in str(statement) for statement in session.statements)
    assert session.committed is True


def test_create_bm25_index_rolls_back_on_error() -> None:
    store = _make_store(use_bm25=True)
    session = _FailingExecuteSession()
    store._session = _FakeSessionFactory(session)  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="boom"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index() -> None:
    store = _make_store(use_bm25=True, perform_setup=True)

    with (
        patch.object(PGVectorStore, "_initialize") as parent_init,
        patch.object(ParadeDBVectorStore, "_create_bm25_index") as create_index,
    ):
        store._initialize()

    parent_init.assert_called_once_with()
    create_index.assert_called_once_with()


def test_initialize_skips_bm25_index_when_disabled() -> None:
    store = _make_store(use_bm25=False, perform_setup=True)

    with (
        patch.object(PGVectorStore, "_initialize") as parent_init,
        patch.object(ParadeDBVectorStore, "_create_bm25_index") as create_index,
    ):
        store._initialize()

    parent_init.assert_called_once_with()
    create_index.assert_not_called()


def test_initialize_logs_bm25_index_error(caplog: pytest.LogCaptureFixture) -> None:
    store = _make_store(use_bm25=True, perform_setup=True)

    with (
        patch.object(PGVectorStore, "_initialize"),
        patch.object(
            ParadeDBVectorStore,
            "_create_bm25_index",
            side_effect=RuntimeError("boom"),
        ),
        caplog.at_level("WARNING"),
    ):
        store._initialize()

    assert "Error creating BM25 index" in caplog.text


def test_initialize_raises_bm25_index_error_when_configured() -> None:
    store = _make_store(
        use_bm25=True,
        perform_setup=True,
        initialization_fail_on_error=True,
    )

    with (
        patch.object(PGVectorStore, "_initialize"),
        patch.object(
            ParadeDBVectorStore,
            "_create_bm25_index",
            side_effect=RuntimeError("boom"),
        ),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            store._initialize()


def test_sparse_query_with_rank_bm25() -> None:
    store = _make_store(use_bm25=True)
    store._session = _FakeSessionFactory(  # type: ignore[assignment]
        _FakeSession([_row("aaa")])
    )

    with patch.object(ParadeDBVectorStore, "_build_sparse_query", return_value="stmt"):
        results = store._sparse_query_with_rank("fox", 2)

    assert len(results) == 1
    assert results[0].node_id == "aaa"
    assert results[0].similarity == 0.5
    assert results[0].custom_fields == {"extra": "custom"}


def test_sparse_query_with_rank_delegates_when_bm25_disabled() -> None:
    store = _make_store(use_bm25=False)

    with patch.object(
        PGVectorStore, "_sparse_query_with_rank", return_value=["sentinel"]
    ) as parent:
        result = store._sparse_query_with_rank("fox", 2)

    parent.assert_called_once_with("fox", 2, None)
    assert result == ["sentinel"]


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_bm25() -> None:
    store = _make_store(use_bm25=True)
    store._async_session = _FakeAsyncSessionFactory(  # type: ignore[assignment]
        _FakeAsyncSession([_row("bbb")])
    )

    with patch.object(ParadeDBVectorStore, "_build_sparse_query", return_value="stmt"):
        results = await store._async_sparse_query_with_rank("fox", 2)

    assert len(results) == 1
    assert results[0].node_id == "bbb"
    assert results[0].similarity == 0.5


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_delegates_when_bm25_disabled() -> None:
    store = _make_store(use_bm25=False)
    parent = AsyncMock(return_value=["sentinel"])

    with patch.object(PGVectorStore, "_async_sparse_query_with_rank", parent):
        result = await store._async_sparse_query_with_rank("fox", 2)

    parent.assert_awaited_once_with("fox", 2, None)
    assert result == ["sentinel"]
