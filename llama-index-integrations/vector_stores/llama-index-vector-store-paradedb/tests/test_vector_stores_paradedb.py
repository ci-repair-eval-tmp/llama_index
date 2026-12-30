import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model


def test_class():
    names_of_base_classes = [b.__name__ for b in ParadeDBVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


def test_bm25_data_model_builds_table() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "documents",
        "paradedb",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=False,
        embed_dim=2,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text")},
    )

    assert model.__tablename__ == "data_documents"
    assert "text_search_tsv" not in model.__table__.columns


def test_bm25_data_model_rejects_invalid_metadata_type() -> None:
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "documents",
            "paradedb",
            hybrid_search=True,
            text_search_config="english",
            cache_okay=False,
            embed_dim=2,
            indexed_metadata_keys={("category", "not_a_type")},
        )


def _make_store(table_name: str, use_bm25: bool) -> ParadeDBVectorStore:
    return ParadeDBVectorStore.from_params(
        host="localhost",
        port=5432,
        database="test_db",
        user="postgres",
        password="postgres",
        table_name=table_name,
        schema_name="paradedb",
        hybrid_search=True,
        use_bm25=use_bm25,
        embed_dim=2,
    )


def test_store_from_params_without_database() -> None:
    store = _make_store("unit_test_table", use_bm25=True)

    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.schema_name == "paradedb"
    assert store.table_name == "unit_test_table"
    assert store.class_name() == "ParadeDBVectorStore"
    assert store._table_class.__tablename__ == "data_unit_test_table"


def test_bm25_sparse_query_sql_without_database() -> None:
    store = _make_store("unit_test_sparse", use_bm25=True)

    stmt = store._build_sparse_query("who is the fox?", 2)
    sql = str(stmt)

    assert "paradedb.data_unit_test_sparse" in sql
    assert "paradedb.score(id)" in sql

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 2)

    filtered = store._build_sparse_query(
        "fox",
        2,
        MetadataFilters(
            filters=[MetadataFilter(key="category", value="animal")]
        ),
    )
    assert "paradedb.data_unit_test_sparse" in str(filtered)

