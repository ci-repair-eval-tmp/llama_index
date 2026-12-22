import asyncio
from typing import Any, Dict, List, NamedTuple, Optional

import pytest
import sqlalchemy
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

PARAMS: Dict[str, Any] = {
    "host": "localhost",
    "port": 5432,
    "database": "vector_db",
    "user": "postgres",
    "password": "password",
}


class FakeRow(NamedTuple):
    id: int
    node_id: str
    text: str
    metadata_: dict
    rank: float


class FakeResult:
    def __init__(self, rows: Optional[List[FakeRow]] = None) -> None:
        self._rows = rows or []

    def all(self) -> List[FakeRow]:
        return self._rows


class FakeSession:
    def __init__(
        self, rows: Optional[List[FakeRow]] = None, error: Optional[Exception] = None
    ) -> None:
        self.rows = rows or []
        self.error = error
        self.executed: List[Any] = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> "FakeSession":
        return self

    def execute(self, statement: Any) -> FakeResult:
        if self.error is not None:
            raise self.error
        self.executed.append(statement)
        return FakeResult(self.rows)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class FakeAsyncSession(FakeSession):
    async def __aenter__(self) -> "FakeAsyncSession":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    async def execute(self, statement: Any) -> FakeResult:
        return super().execute(statement)


def _make_store(table_name: str = "documents", **kwargs: Any) -> ParadeDBVectorStore:
    return ParadeDBVectorStore.from_params(
        **PARAMS,
        table_name=table_name,
        schema_name="paradedb",
        embed_dim=2,
        **kwargs,
    )


def test_class():
    names_of_base_classes = [b.__name__ for b in ParadeDBVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


def test_bm25_data_model_columns():
    model = get_bm25_data_model(
        sqlalchemy.orm.declarative_base(),
        "test_table",
        "paradedb",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=False,
        embed_dim=2,
    )

    assert model.__tablename__ == "data_test_table"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    assert "test_table_idx_1" in {index.name for index in model.__table__.indexes}


def test_bm25_data_model_indexed_metadata_keys():
    model = get_bm25_data_model(
        sqlalchemy.orm.declarative_base(),
        "metadata_table",
        "paradedb",
        hybrid_search=False,
        text_search_config="english",
        cache_okay=False,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("test_key", "text")},
    )

    index_names = {index.name for index in model.__table__.indexes}
    assert "metadata_table_idx_test_key_text" in index_names


def test_bm25_data_model_rejects_unknown_metadata_type():
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            sqlalchemy.orm.declarative_base(),
            "invalid_table",
            "paradedb",
            hybrid_search=False,
            text_search_config="english",
            cache_okay=False,
            indexed_metadata_keys={("test_key", "unknown")},
        )


def test_paradedb_store_initialization_without_database():
    store = ParadeDBVectorStore.from_params(
        **PARAMS,
        table_name="Documents",
        schema_name="ParadeDB",
        hybrid_search=True,
        embed_dim=2,
    )

    assert isinstance(store, ParadeDBVectorStore)
    assert store.use_bm25 is True
    assert store.table_name == "documents"
    assert store.schema_name == "paradedb"
    assert store.client is None
    assert store.class_name() == "ParadeDBVectorStore"
    assert store._table_class.__tablename__ == "data_documents"
    assert "text_search_tsv" not in store._table_class.__table__.columns


def test_build_sparse_query_uses_bm25():
    store = _make_store(table_name="QueryTable")

    stmt = store._build_sparse_query("who is the fox?!", 3)
    str_stmt = str(stmt)

    assert "paradedb.score(id)" in str_stmt
    assert "FROM paradedb.data_querytable" in str_stmt
    assert "@@@" in str_stmt
    params = stmt.compile().params
    assert params["query"] == "who is the fox"
    assert params["limit"] == 3


def test_build_sparse_query_requires_query_str():
    store = _make_store(table_name="QueryTable")

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 3)


def test_build_sparse_query_with_metadata_filters():
    store = _make_store(table_name="QueryTable")
    metadata_filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    stmt = store._build_sparse_query("fox", 2, metadata_filters)

    assert "paradedb.score(id)" in str(stmt)


def test_build_sparse_query_without_bm25_delegates_to_parent(monkeypatch):
    store = _make_store()
    store.use_bm25 = False
    monkeypatch.setattr(
        PGVectorStore, "_build_sparse_query", lambda *args, **kwargs: "parent"
    )

    assert store._build_sparse_query("fox", 2) == "parent"


def test_create_extension_creates_pg_search_extension(monkeypatch):
    store = _make_store()
    session = FakeSession()
    store._session = lambda: session
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    store._create_extension()

    assert session.committed is True
    assert "pg_search" in str(session.executed[0])


def test_create_extension_ignores_errors(monkeypatch):
    store = _make_store()
    session = FakeSession(error=RuntimeError("pg_search unavailable"))
    store._session = lambda: session
    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    store._create_extension()

    assert session.committed is False


def test_create_bm25_index_creates_index():
    store = _make_store()
    session = FakeSession()
    store._session = lambda: session

    store._create_bm25_index()

    assert session.committed is True
    statement = str(session.executed[0])
    assert "USING bm25 (id, text)" in statement
    assert "data_documents_bm25_idx" in statement


def test_create_bm25_index_rolls_back_and_raises():
    store = _make_store()
    session = FakeSession(error=RuntimeError("invalid index"))
    store._session = lambda: session

    with pytest.raises(RuntimeError, match="invalid index"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index(monkeypatch):
    store = _make_store()
    calls = []
    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)
    monkeypatch.setattr(
        ParadeDBVectorStore, "_create_bm25_index", lambda self: calls.append(True)
    )

    store._initialize()

    assert calls == [True]


def test_initialize_raises_when_configured(monkeypatch):
    store = _make_store()
    store.initialization_fail_on_error = True

    def raise_error(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("bm25 index failed")

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", raise_error)

    with pytest.raises(RuntimeError, match="bm25 index failed"):
        store._initialize()


def test_sparse_query_with_rank_maps_rows():
    store = _make_store()
    row = FakeRow(id=1, node_id="node-1", text="hello", metadata_={"k": "v"}, rank=0.5)
    store._session = lambda: FakeSession(rows=[row])

    rows = store._sparse_query_with_rank("hello", 1)

    assert len(rows) == 1
    assert rows[0].node_id == "node-1"
    assert rows[0].text == "hello"
    assert rows[0].metadata == {"k": "v"}
    assert rows[0].custom_fields == {}
    assert rows[0].similarity == 0.5


def test_sparse_query_with_rank_without_bm25_delegates_to_parent(monkeypatch):
    store = _make_store()
    store.use_bm25 = False
    monkeypatch.setattr(
        PGVectorStore, "_sparse_query_with_rank", lambda *args, **kwargs: ["parent"]
    )

    assert store._sparse_query_with_rank("hello", 1) == ["parent"]


def test_async_sparse_query_with_rank_maps_rows():
    store = _make_store()
    row = FakeRow(id=2, node_id="node-2", text="world", metadata_={"k": "v"}, rank=0.25)
    store._async_session = lambda: FakeAsyncSession(rows=[row])

    rows = asyncio.run(store._async_sparse_query_with_rank("world", 1))

    assert len(rows) == 1
    assert rows[0].node_id == "node-2"
    assert rows[0].custom_fields == {}
    assert rows[0].similarity == 0.25


def test_async_sparse_query_with_rank_without_bm25_delegates_to_parent(monkeypatch):
    store = _make_store()
    store.use_bm25 = False

    async def parent_sparse_query(*args: Any, **kwargs: Any) -> List[str]:
        return ["parent"]

    monkeypatch.setattr(
        PGVectorStore, "_async_sparse_query_with_rank", parent_sparse_query
    )

    assert asyncio.run(store._async_sparse_query_with_rank("hello", 1)) == ["parent"]
