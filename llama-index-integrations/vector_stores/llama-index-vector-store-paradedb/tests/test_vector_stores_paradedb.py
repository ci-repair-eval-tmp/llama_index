from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import DBEmbeddingRow, PGVectorStore
from sqlalchemy.orm import declarative_base


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    params: dict[str, Any] = {
        "host": "localhost",
        "port": 5432,
        "database": "test",
        "user": "postgres",
        "password": "password",
        "table_name": "test_table",
        "schema_name": "paradedb",
        "perform_setup": False,
    }
    params.update(kwargs)
    return ParadeDBVectorStore.from_params(**params)


def _mock_session(store: ParadeDBVectorStore) -> MagicMock:
    session = MagicMock()
    session.begin.return_value.__enter__.return_value = session
    session.begin.return_value.__exit__.return_value = False

    session_cm = MagicMock()
    session_cm.__enter__.return_value = session
    session_cm.__exit__.return_value = False
    setattr(store, "_session", MagicMock(return_value=session_cm))
    return session


def _mock_async_session(store: ParadeDBVectorStore, result: MagicMock) -> MagicMock:
    session = MagicMock()
    session.execute = AsyncMock(return_value=result)
    session.begin.return_value.__aenter__ = AsyncMock(return_value=session)
    session.begin.return_value.__aexit__ = AsyncMock(return_value=False)

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=session)
    session_cm.__aexit__ = AsyncMock(return_value=False)
    setattr(store, "_async_session", MagicMock(return_value=session_cm))
    return session


def _mock_bm25_row() -> MagicMock:
    row = MagicMock()
    row.node_id = "node-1"
    row.text = "hello"
    row.metadata_ = {"key": "value"}
    row.rank = 0.75
    row._asdict.return_value = {
        "id": 1,
        "node_id": "node-1",
        "text": "hello",
        "metadata_": {"key": "value"},
        "rank": 0.75,
        "extra": "kept",
    }
    return row


@pytest.fixture()
def store() -> ParadeDBVectorStore:
    return _make_store()


def test_class():
    names_of_base_classes = [b.__name__ for b in ParadeDBVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


def test_paradedb_default_configuration(store: ParadeDBVectorStore) -> None:
    assert store.use_bm25 is True
    assert store.schema_name == "paradedb"
    assert store.table_name == "test_table"
    assert store.client is None
    assert store.class_name() == "ParadeDBVectorStore"


def test_paradedb_without_bm25_uses_parent_table() -> None:
    store = _make_store(use_bm25=False)

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_test_table"


def test_from_params_prefers_explicit_connection_strings() -> None:
    connection_string = "postgresql://user:pass@host:5432/db"
    async_connection_string = "postgresql+asyncpg://user:pass@host:5432/db"

    store = ParadeDBVectorStore.from_params(
        connection_string=connection_string,
        async_connection_string=async_connection_string,
        table_name="test_table",
        schema_name="paradedb",
        use_bm25=False,
        perform_setup=False,
    )

    assert store.connection_string == connection_string
    assert store.async_connection_string == async_connection_string


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        declarative_base(), "docs", "public", False, "english", False, embed_dim=3
    )

    assert model.__tablename__ == "data_docs"
    assert model.__table__.schema == "public"
    assert model.__table__.c.embedding is not None


def test_get_bm25_data_model_options() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "docs_opts",
        "paradedb",
        True,
        "english",
        True,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text"), ("rating", "numeric")},
    )

    assert model.__tablename__ == "data_docs_opts"
    assert model.__table__.schema == "paradedb"
    assert len(model.__table__.indexes) >= 2


def test_get_bm25_data_model_rejects_invalid_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "docs_invalid",
            "public",
            False,
            "english",
            False,
            indexed_metadata_keys={("invalid", "unsupported")},
        )


def test_create_extension_includes_pg_search(store: ParadeDBVectorStore) -> None:
    session = _mock_session(store)

    with patch.object(PGVectorStore, "_create_extension") as parent_create:
        store._create_extension()

    parent_create.assert_called_once_with()
    statement = session.execute.call_args.args[0]
    assert "pg_search" in str(statement)
    session.commit.assert_called_once_with()


def test_create_extension_handles_pg_search_error(store: ParadeDBVectorStore) -> None:
    session = _mock_session(store)
    session.execute.side_effect = RuntimeError("pg_search unavailable")

    with patch.object(PGVectorStore, "_create_extension"):
        store._create_extension()

    session.commit.assert_not_called()


def test_create_extension_skips_pg_search_when_bm25_disabled() -> None:
    store = _make_store(use_bm25=False)

    with patch.object(PGVectorStore, "_create_extension") as parent_create:
        store._create_extension()

    parent_create.assert_called_once_with()


def test_create_bm25_index(store: ParadeDBVectorStore) -> None:
    session = _mock_session(store)

    store._create_bm25_index()

    statement = session.execute.call_args.args[0]
    assert "USING bm25" in str(statement)
    session.commit.assert_called_once_with()


def test_create_bm25_index_rolls_back_on_error(store: ParadeDBVectorStore) -> None:
    session = _mock_session(store)
    session.execute.side_effect = RuntimeError("index failed")

    with pytest.raises(RuntimeError, match="index failed"):
        store._create_bm25_index()

    session.rollback.assert_called_once_with()


def test_initialize_creates_bm25_index() -> None:
    store = _make_store(perform_setup=True)

    with patch.object(PGVectorStore, "_initialize") as parent_initialize, patch.object(
        ParadeDBVectorStore, "_create_bm25_index"
    ) as create_bm25_index:
        store._initialize()

    parent_initialize.assert_called_once_with()
    create_bm25_index.assert_called_once_with()


def test_initialize_skips_when_already_initialized(store: ParadeDBVectorStore) -> None:
    store._is_initialized = True

    with patch.object(PGVectorStore, "_initialize") as parent_initialize, patch.object(
        ParadeDBVectorStore, "_create_bm25_index"
    ) as create_bm25_index:
        store._initialize()

    parent_initialize.assert_not_called()
    create_bm25_index.assert_not_called()


def test_initialize_skips_bm25_index_when_setup_disabled(
    store: ParadeDBVectorStore,
) -> None:
    with patch.object(PGVectorStore, "_initialize"), patch.object(
        ParadeDBVectorStore, "_create_bm25_index"
    ) as create_bm25_index:
        store._initialize()

    create_bm25_index.assert_not_called()


def test_initialize_logs_bm25_index_error() -> None:
    store = _make_store(perform_setup=True)

    with patch.object(PGVectorStore, "_initialize"), patch.object(
        ParadeDBVectorStore,
        "_create_bm25_index",
        side_effect=RuntimeError("index unavailable"),
    ):
        store._initialize()


def test_initialize_raises_bm25_index_error_when_configured() -> None:
    store = _make_store(perform_setup=True)
    store.initialization_fail_on_error = True

    with patch.object(PGVectorStore, "_initialize"), patch.object(
        ParadeDBVectorStore,
        "_create_bm25_index",
        side_effect=RuntimeError("index unavailable"),
    ):
        with pytest.raises(RuntimeError, match="index unavailable"):
            store._initialize()


def test_build_sparse_query_delegates_when_bm25_disabled(
    store: ParadeDBVectorStore,
) -> None:
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_build_sparse_query", return_value="parent-query"
    ) as parent_query:
        result = store._build_sparse_query("hello", 4)

    assert result == "parent-query"
    parent_query.assert_called_once_with("hello", 4, None)


def test_build_sparse_query_requires_query_str(store: ParadeDBVectorStore) -> None:
    with pytest.raises(ValueError, match="query_str"):
        store._build_sparse_query(None, 4)


def test_build_sparse_query_cleans_and_binds_query(store: ParadeDBVectorStore) -> None:
    statement = store._build_sparse_query(
        "Hello, world!", 5, metadata_filters=MagicMock()
    )
    params = statement.compile().params

    assert params["query"] == "Hello  world"
    assert params["limit"] == 5
    assert "paradedb.score" in str(statement)


def test_sparse_query_with_rank_delegates_when_bm25_disabled(
    store: ParadeDBVectorStore,
) -> None:
    store.use_bm25 = False

    with patch.object(
        PGVectorStore, "_sparse_query_with_rank", return_value=["parent-row"]
    ) as parent_query:
        result = store._sparse_query_with_rank("hello", 2)

    assert result == ["parent-row"]
    parent_query.assert_called_once_with("hello", 2, None)


def test_sparse_query_with_rank_maps_bm25_rows(store: ParadeDBVectorStore) -> None:
    result = MagicMock()
    result.all.return_value = [_mock_bm25_row()]
    session = _mock_session(store)
    session.execute.return_value = result

    with patch.object(ParadeDBVectorStore, "_build_sparse_query", return_value="stmt"):
        rows = store._sparse_query_with_rank("hello", 3)

    assert rows == [
        DBEmbeddingRow("node-1", "hello", {"key": "value"}, {"extra": "kept"}, 0.75)
    ]


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_delegates_when_bm25_disabled(
    store: ParadeDBVectorStore,
) -> None:
    store.use_bm25 = False

    with patch.object(
        PGVectorStore,
        "_async_sparse_query_with_rank",
        new_callable=AsyncMock,
        return_value=["parent-row"],
    ) as parent_query:
        result = await store._async_sparse_query_with_rank("hello", 2)

    assert result == ["parent-row"]
    parent_query.assert_awaited_once_with("hello", 2, None)


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_maps_bm25_rows(
    store: ParadeDBVectorStore,
) -> None:
    result = MagicMock()
    result.all.return_value = [_mock_bm25_row()]
    _mock_async_session(store, result)

    with patch.object(ParadeDBVectorStore, "_build_sparse_query", return_value="stmt"):
        rows = await store._async_sparse_query_with_rank("hello", 3)

    assert rows == [
        DBEmbeddingRow("node-1", "hello", {"key": "value"}, {"extra": "kept"}, 0.75)
    ]
