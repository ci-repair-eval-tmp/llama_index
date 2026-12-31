import logging
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.vector_stores.types import ExactMatchFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore
from sqlalchemy.dialects.postgresql import JSON as PGJSON
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.orm import declarative_base

PARAMS = {
    "host": "localhost",
    "port": 5432,
    "database": "test_db",
    "user": "postgres",
    "password": "postgres",
}


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    params: Dict[str, Any] = {
        **PARAMS,
        "table_name": "lorem",
        "schema_name": "paradedb",
        "embed_dim": 2,
        "perform_setup": False,
    }
    params.update(kwargs)
    return ParadeDBVectorStore.from_params(**params)


def _session_context(session: Any) -> Any:
    context = MagicMock()
    context.__enter__.return_value = session
    context.__exit__.return_value = False
    session.begin.return_value.__exit__.return_value = False
    return context


def test_get_bm25_data_model_builds_table_model() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "lorem",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
    )

    assert model.__name__ == "Datalorem"
    assert model.__tablename__ == "data_lorem"
    assert model.__table__.schema == "paradedb"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    assert not hasattr(model, "text_search_tsv")
    assert isinstance(model.__table__.c.metadata_.type, PGJSON)
    assert not isinstance(model.__table__.c.metadata_.type, PGJSONB)
    assert type(model.__table__.c.embedding.type).__name__ == "Vector"
    assert {index.name for index in model.__table__.indexes} == {"lorem_idx_1"}


def test_get_bm25_data_model_supports_jsonb_and_halfvec() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "lorem",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
        use_jsonb=True,
        use_halfvec=True,
    )

    assert isinstance(model.__table__.c.metadata_.type, PGJSONB)
    assert type(model.__table__.c.embedding.type).__name__ == "HALFVEC"


def test_get_bm25_data_model_indexes_metadata_columns() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "lorem",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=2,
        indexed_metadata_keys={("category", "text"), ("price", "numeric")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "lorem_idx_category_text" in index_names
    assert "lorem_idx_price_numeric" in index_names


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    invalid_keys: Any = {("payload", "blob")}

    with pytest.raises(ValueError, match="Invalid type blob"):
        get_bm25_data_model(
            declarative_base(),
            "lorem",
            "paradedb",
            True,
            "english",
            False,
            indexed_metadata_keys=invalid_keys,
        )


def test_from_params_configures_bm25_store() -> None:
    store = _make_store(hybrid_search=True)

    assert store.class_name() == "ParadeDBVectorStore"
    assert store.use_bm25 is True
    assert store.hybrid_search is True
    assert store.table_name == "lorem"
    assert store.schema_name == "paradedb"
    expected_conn = "postgresql+psycopg2://postgres:postgres@localhost:5432/test_db"
    expected_async_conn = (
        "postgresql+asyncpg://postgres:postgres@localhost:5432/test_db"
    )
    assert store.connection_string == expected_conn
    assert store.async_connection_string == expected_async_conn
    assert store._table_class.__tablename__ == "data_lorem"
    assert not hasattr(store._table_class, "text_search_tsv")
    assert store.client is None


def test_from_params_prefers_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://u:p@h:1/db",
        async_connection_string="postgresql+asyncpg://u:p@h:1/db",
        table_name="lorem",
        perform_setup=False,
        embed_dim=2,
    )

    assert store.connection_string == "postgresql+psycopg2://u:p@h:1/db"
    assert store.async_connection_string == "postgresql+asyncpg://u:p@h:1/db"


def test_build_sparse_query_sanitizes_query_string() -> None:
    stmt = _make_store(hybrid_search=True)._build_sparse_query("who's (the) fox?", 2)

    params = stmt.compile().params
    assert params["query"] == "who s  the  fox"
    assert params["limit"] == 2
    assert "paradedb.score(id) AS rank" in str(stmt)


def test_build_sparse_query_requires_query_string() -> None:
    with pytest.raises(ValueError, match="query_str must be specified"):
        _make_store()._build_sparse_query(None, 2)


def test_build_sparse_query_warns_about_metadata_filters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    filters = MetadataFilters(filters=[ExactMatchFilter(key="k", value="v")])

    with caplog.at_level(logging.WARNING):
        _make_store()._build_sparse_query("fox", 2, filters)

    assert "Metadata filters not fully implemented" in caplog.text


def test_build_sparse_query_delegates_when_bm25_disabled() -> None:
    store = _make_store(hybrid_search=True)
    store.use_bm25 = False
    expected = object()

    with patch.object(
        PGVectorStore, "_build_sparse_query", return_value=expected
    ) as super_query:
        assert store._build_sparse_query("fox", 2) is expected

    super_query.assert_called_once_with("fox", 2, None)


def test_sparse_query_with_rank_delegates_when_bm25_disabled() -> None:
    store = _make_store(hybrid_search=True)
    store.use_bm25 = False
    expected = [object()]

    with patch.object(
        PGVectorStore, "_sparse_query_with_rank", return_value=expected
    ) as super_query:
        assert store._sparse_query_with_rank("fox") is expected

    super_query.assert_called_once_with("fox", 10, None)


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_delegates_when_bm25_disabled() -> None:
    store = _make_store(hybrid_search=True)
    store.use_bm25 = False
    expected = [object()]

    with patch.object(
        PGVectorStore, "_async_sparse_query_with_rank", new_callable=AsyncMock
    ) as super_query:
        super_query.return_value = expected
        assert await store._async_sparse_query_with_rank("fox") is expected


def _bm25_row() -> Any:
    return SimpleNamespace(
        node_id="n1",
        text="lorem ipsum",
        metadata_={"key": "value"},
        rank=0.5,
        _asdict=lambda: {
            "id": 1,
            "node_id": "n1",
            "text": "lorem ipsum",
            "metadata_": {"key": "value"},
            "rank": 0.5,
        },
    )


def test_sparse_query_with_rank_maps_bm25_rows() -> None:
    store = _make_store(hybrid_search=True)
    session = MagicMock()
    session.execute.return_value.all.return_value = [_bm25_row()]

    with patch.object(
        ParadeDBVectorStore, "_session", return_value=_session_context(session)
    ):
        rows = store._sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "n1"
    assert rows[0].similarity == 0.5
    assert rows[0].custom_fields == {}


class _AsyncContext:
    def __init__(self, value: Any) -> None:
        self._value = value

    async def __aenter__(self) -> Any:
        return self._value

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_maps_bm25_rows() -> None:
    store = _make_store(hybrid_search=True)
    session = MagicMock()
    session.begin.return_value = _AsyncContext(None)
    session.execute = AsyncMock(return_value=SimpleNamespace(all=lambda: [_bm25_row()]))

    with patch.object(
        ParadeDBVectorStore, "_async_session", return_value=_AsyncContext(session)
    ):
        rows = await store._async_sparse_query_with_rank("fox", 2)

    assert len(rows) == 1
    assert rows[0].node_id == "n1"
    assert rows[0].similarity == 0.5


def test_create_extension_installs_pg_search() -> None:
    store = _make_store()
    session = MagicMock()

    with patch.object(PGVectorStore, "_create_extension") as super_create:
        with patch.object(
            ParadeDBVectorStore, "_session", return_value=_session_context(session)
        ):
            store._create_extension()

    super_create.assert_called_once()
    statement = str(session.execute.call_args_list[0].args[0])
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in statement
    session.commit.assert_called_once()


def test_create_extension_logs_pg_search_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.side_effect = RuntimeError("pg_search unavailable")

    with caplog.at_level(logging.WARNING):
        with patch.object(PGVectorStore, "_create_extension"):
            with patch.object(
                ParadeDBVectorStore,
                "_session",
                return_value=_session_context(session),
            ):
                store._create_extension()

    assert "pg_search extension not created" in caplog.text


def test_create_bm25_index_issues_paradedb_statement() -> None:
    store = _make_store()
    session = MagicMock()

    with patch.object(
        ParadeDBVectorStore, "_session", return_value=_session_context(session)
    ):
        store._create_bm25_index()

    statement = str(session.execute.call_args_list[0].args[0])
    assert "CREATE INDEX IF NOT EXISTS data_lorem_bm25_idx" in statement
    assert "USING bm25 (id, text)" in statement
    assert "WITH (key_field = 'id')" in statement
    session.commit.assert_called_once()


def test_create_bm25_index_rolls_back_and_reraises() -> None:
    store = _make_store()
    session = MagicMock()
    session.execute.side_effect = RuntimeError("boom")

    with patch.object(
        ParadeDBVectorStore, "_session", return_value=_session_context(session)
    ):
        with pytest.raises(RuntimeError, match="boom"):
            store._create_bm25_index()

    session.rollback.assert_called_once()


def test_initialize_creates_bm25_index() -> None:
    store = _make_store(perform_setup=True)

    with patch.object(PGVectorStore, "_initialize") as super_initialize:
        with patch.object(ParadeDBVectorStore, "_create_bm25_index") as create_index:
            store._initialize()

    super_initialize.assert_called_once()
    create_index.assert_called_once()


def test_initialize_surfaces_bm25_index_error_when_configured() -> None:
    store = ParadeDBVectorStore(
        connection_string="postgresql+psycopg2://u:p@h:1/db",
        async_connection_string="postgresql+asyncpg://u:p@h:1/db",
        table_name="lorem",
        schema_name="paradedb",
        embed_dim=2,
        perform_setup=True,
        initialization_fail_on_error=True,
    )

    with patch.object(PGVectorStore, "_initialize"):
        with patch.object(
            ParadeDBVectorStore,
            "_create_bm25_index",
            side_effect=RuntimeError("index failed"),
        ):
            with pytest.raises(RuntimeError, match="index failed"):
                store._initialize()
