"""Unit tests for ParadeDBVectorStore that do not require a running database.

The integration tests in ``test_paradedb.py`` are skipped unless a ParadeDB
instance is reachable on localhost.  These tests exercise the pure, in-memory
code paths (model construction, ``from_params`` and query building) so that the
integration still has meaningful coverage in CI.
"""

import pytest
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from sqlalchemy.orm import declarative_base


PARAMS = {
    "host": "localhost",
    "user": "postgres",
    "password": "mark90",
    "port": 5432,
}


def test_from_params_builds_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database="test_db",
        table_name="mytable",
        schema_name="myschema",
        hybrid_search=True,
        use_bm25=True,
        embed_dim=4,
    )

    assert isinstance(store, ParadeDBVectorStore)
    assert store.class_name() == "ParadeDBVectorStore"
    assert store.connection_string == (
        "postgresql+psycopg2://postgres:mark90@localhost:5432/test_db"
    )
    assert store.async_connection_string == (
        "postgresql+asyncpg://postgres:mark90@localhost:5432/test_db"
    )
    assert store.table_name == "mytable"
    assert store.schema_name == "myschema"
    assert store.use_bm25 is True
    assert store.hybrid_search is True
    assert store.embed_dim == 4
    # Nothing has been initialised yet, so no engine has been created.
    assert store.client is None
    # The BM25 table model is derived from the configured table name.
    assert store._table_class.__tablename__ == "data_mytable"


def test_from_params_accepts_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://u:p@localhost:5432/db",
        async_connection_string="postgresql+asyncpg://u:p@localhost:5432/db",
        table_name="t",
        schema_name="s",
        use_bm25=True,
        embed_dim=2,
    )

    assert store.connection_string == "postgresql+psycopg2://u:p@localhost:5432/db"
    assert store.async_connection_string == "postgresql+asyncpg://u:p@localhost:5432/db"
    assert store.use_bm25 is True


def test_from_params_without_bm25_uses_parent_model() -> None:
    store = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database="test_db",
        table_name="plain",
        schema_name="public",
        hybrid_search=True,
        use_bm25=False,
        embed_dim=2,
    )

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_plain"


def test_get_bm25_data_model_variants() -> None:
    base = declarative_base()

    model = get_bm25_data_model(
        base,
        "docs",
        "paradedb",
        True,
        "english",
        False,
        embed_dim=3,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("author", "text")},
    )

    assert model.__tablename__ == "data_docs"
    assert "embedding" in model.__table__.columns
    # The BM25 model intentionally drops the generated tsvector column.
    assert "text_search_tsv" not in model.__table__.columns


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    base = declarative_base()

    with pytest.raises(ValueError):
        get_bm25_data_model(
            base,
            "docs",
            "paradedb",
            True,
            "english",
            False,
            indexed_metadata_keys={("author", "unknown")},
        )


@pytest.fixture()
def bm25_store() -> ParadeDBVectorStore:
    return ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database="test_db",
        table_name="lorem_ipsum",
        schema_name="paradedb",
        hybrid_search=True,
        use_bm25=True,
        embed_dim=2,
    )


def test_build_sparse_query_uses_bm25(bm25_store: ParadeDBVectorStore) -> None:
    stmt = bm25_store._build_sparse_query("who is the fox?", 2)

    rendered = str(stmt)
    assert "@@@" in rendered
    assert "paradedb.score" in rendered
    assert "LIMIT :limit" in rendered


def test_build_sparse_query_cleans_special_characters(
    bm25_store: ParadeDBVectorStore,
) -> None:
    stmt = bm25_store._build_sparse_query("   who' &..s |  (the): <-> **fox**?!!!", 2)

    assert "@@@" in str(stmt)


def test_build_sparse_query_with_metadata_filters(
    bm25_store: ParadeDBVectorStore,
) -> None:
    filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    stmt = bm25_store._build_sparse_query("fox", 3, metadata_filters=filters)

    assert "@@@" in str(stmt)


def test_build_sparse_query_requires_query_string(
    bm25_store: ParadeDBVectorStore,
) -> None:
    with pytest.raises(ValueError):
        bm25_store._build_sparse_query(None, 2)


def test_build_sparse_query_falls_back_to_tsvector() -> None:
    store = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database="test_db",
        table_name="tsvec",
        schema_name="public",
        hybrid_search=True,
        use_bm25=False,
        embed_dim=2,
    )

    stmt = store._build_sparse_query("fox", 2)

    assert "to_tsquery" in str(stmt)
