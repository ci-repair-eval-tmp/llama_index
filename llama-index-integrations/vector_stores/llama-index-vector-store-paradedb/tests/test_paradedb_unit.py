from typing import Any, Dict, List, Optional, Set, Tuple

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.paradedb.base import (
    ParadeDBVectorStore,
    get_bm25_data_model,
)
from llama_index.vector_stores.postgres.base import DBEmbeddingRow, PGVectorStore


class FakeRow:
    """A row-like object returned by a mocked SQLAlchemy result."""

    def __init__(
        self,
        node_id: str,
        text: str,
        metadata: Dict[str, Any],
        rank: float,
        extra: str = "extra-value",
    ) -> None:
        self.id = 1
        self.node_id = node_id
        self.text = text
        self.metadata_ = metadata
        self.rank = rank
        self.extra = extra

    def _asdict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
            "extra": self.extra,
        }


class FakeResult:
    """A SQLAlchemy result with the subset of behavior used by the store."""

    def __init__(self, rows: List[FakeRow]) -> None:
        self._rows = rows

    def all(self) -> List[FakeRow]:
        return self._rows


class FakeSession:
    """A synchronous session and transaction context manager."""

    def __init__(
        self,
        result: Optional[FakeResult] = None,
        fail_on_execute: Optional[int] = None,
    ) -> None:
        self.result = result
        self.fail_on_execute = fail_on_execute
        self.statements: List[Any] = []
        self.commits = 0
        self.rollbacks = 0

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def begin(self) -> "FakeSession":
        return self

    def execute(self, statement: Any) -> Any:
        self.statements.append(statement)
        if self.fail_on_execute == len(self.statements):
            raise RuntimeError("database error")
        return self.result

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class FakeAsyncSession:
    """An asynchronous session and transaction context manager."""

    def __init__(
        self,
        result: Optional[FakeResult] = None,
        fail_on_execute: Optional[int] = None,
    ) -> None:
        self.result = result
        self.fail_on_execute = fail_on_execute
        self.statements: List[Any] = []
        self.commits = 0
        self.rollbacks = 0

    async def __aenter__(self) -> "FakeAsyncSession":
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    def begin(self) -> "FakeAsyncSession":
        return self

    async def execute(self, statement: Any) -> Any:
        self.statements.append(statement)
        if self.fail_on_execute == len(self.statements):
            raise RuntimeError("database error")
        return self.result

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    params: Dict[str, Any] = {
        "connection_string": "postgresql+psycopg2://user:pass@localhost:5432/db",
        "async_connection_string": "postgresql+asyncpg://user:pass@localhost:5432/db",
        "table_name": "documents",
        "schema_name": "paradedb",
        "perform_setup": False,
        "use_bm25": True,
    }
    params.update(kwargs)
    return ParadeDBVectorStore(**params)


def test_get_bm25_data_model() -> None:
    base = declarative_base()
    model = get_bm25_data_model(
        base,
        "documents",
        "paradedb",
        True,
        "english",
        False,
    )

    assert model.__tablename__ == "data_documents"
    assert model.__table__.schema == "paradedb"
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    assert "text_search_tsv" not in model.__table__.columns


def test_get_bm25_data_model_options() -> None:
    base = declarative_base()
    indexed_metadata_keys: Set[Tuple[str, Any]] = {
        ("category", "text"),
        ("score", "int"),
    }
    model = get_bm25_data_model(
        base,
        "documents",
        "paradedb",
        False,
        "english",
        False,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys=indexed_metadata_keys,
    )

    assert model.__tablename__ == "data_documents"
    assert type(model.__table__.c.metadata_.type).__name__ == "JSONB"


def test_get_bm25_data_model_rejects_invalid_metadata_type() -> None:
    base = declarative_base()
    invalid_keys: Set[Tuple[str, Any]] = {("category", "unsupported")}

    with pytest.raises(ValueError, match="Invalid type unsupported"):
        get_bm25_data_model(
            base,
            "documents",
            "paradedb",
            False,
            "english",
            False,
            indexed_metadata_keys=invalid_keys,
        )


def test_from_params_builds_connection_strings_and_bm25_model() -> None:
    store = ParadeDBVectorStore.from_params(
        host="localhost",
        port="5432",
        database="db",
        user="user",
        password="pass",
        table_name="Documents",
        schema_name="ParadeDB",
        perform_setup=False,
        use_bm25=True,
    )

    assert store.class_name() == "ParadeDBVectorStore"
    assert (
        store.connection_string
        == "postgresql+psycopg2://user:pass@localhost:5432/db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://user:pass@localhost:5432/db"
    )
    assert store.table_name == "documents"
    assert store.schema_name == "paradedb"
    assert store._table_class.__tablename__ == "data_documents"


def test_constructor_without_bm25_uses_parent_model() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_documents"


def test_build_sparse_query() -> None:
    store = _make_store()
    filters = MetadataFilters(filters=[MetadataFilter(key="category", value="fox")])

    stmt = store._build_sparse_query("  who's the FOX?!  ", 3, filters)
    params = stmt.compile().params

    assert params["query"] == "who s the FOX"
    assert params["limit"] == 3
    assert "paradedb.score" in str(stmt)


def test_build_sparse_query_requires_query_string() -> None:
    store = _make_store()

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 3)


def test_build_sparse_query_falls_back_to_parent() -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)

    stmt = store._build_sparse_query("fox", 3)

    assert "ts_rank" in str(stmt)


def test_sparse_query_with_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store()
    row = FakeRow("node-1", "the fox", {"category": "animal"}, 0.75)
    session = FakeSession(FakeResult([row]))
    monkeypatch.setattr(store, "_session", lambda: session)

    result = store._sparse_query_with_rank("fox", 2)

    assert result == [
        DBEmbeddingRow(
            node_id="node-1",
            text="the fox",
            metadata={"category": "animal"},
            custom_fields={"extra": "extra-value"},
            similarity=0.75,
        )
    ]


def test_sparse_query_with_rank_falls_back_to_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)
    row = FakeRow("node-1", "the fox", {}, 0.5)
    session = FakeSession(FakeResult([row]))
    monkeypatch.setattr(store, "_session", lambda: session)

    result = store._sparse_query_with_rank("fox", 2)

    assert result[0].node_id == "node-1"
    assert result[0].similarity == 0.5


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store()
    row = FakeRow("node-1", "the fox", {"category": "animal"}, 0.75)
    session = FakeAsyncSession(FakeResult([row]))
    monkeypatch.setattr(store, "_async_session", lambda: session)

    result = await store._async_sparse_query_with_rank("fox", 2)

    assert result == [
        DBEmbeddingRow(
            node_id="node-1",
            text="the fox",
            metadata={"category": "animal"},
            custom_fields={"extra": "extra-value"},
            similarity=0.75,
        )
    ]


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_falls_back_to_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(use_bm25=False, hybrid_search=True)
    row = FakeRow("node-1", "the fox", {}, 0.5)
    session = FakeAsyncSession(FakeResult([row]))
    monkeypatch.setattr(store, "_async_session", lambda: session)

    result = await store._async_sparse_query_with_rank("fox", 2)

    assert result[0].node_id == "node-1"
    assert result[0].similarity == 0.5


def test_create_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store()
    session = FakeSession()
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_extension()

    statements = [str(statement) for statement in session.statements]
    assert len(statements) == 2
    assert "CREATE EXTENSION IF NOT EXISTS vector" in statements[0]
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in statements[1]


def test_create_extension_without_bm25(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store(use_bm25=False)
    session = FakeSession()
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_extension()

    assert len(session.statements) == 1
    assert "vector" in str(session.statements[0])


def test_create_extension_ignores_pg_search_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store()
    session = FakeSession(fail_on_execute=2)
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_extension()

    assert len(session.statements) == 2
    assert session.commits == 1


def test_create_bm25_index(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store()
    session = FakeSession()
    monkeypatch.setattr(store, "_session", lambda: session)

    store._create_bm25_index()

    assert len(session.statements) == 1
    assert "USING bm25" in str(session.statements[0])
    assert session.commits == 1


def test_create_bm25_index_rolls_back_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store()
    session = FakeSession(fail_on_execute=1)
    monkeypatch.setattr(store, "_session", lambda: session)

    with pytest.raises(RuntimeError, match="database error"):
        store._create_bm25_index()

    assert session.rollbacks == 1


def test_initialize_creates_bm25_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: List[bool] = []

    def parent_initialize(self: PGVectorStore) -> None:
        pass

    def create_index(self: ParadeDBVectorStore) -> None:
        created.append(True)

    monkeypatch.setattr(PGVectorStore, "_initialize", parent_initialize)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", create_index)
    store = _make_store(perform_setup=True)

    store._initialize()

    assert created == [True]


def test_initialize_skips_bm25_index_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: List[bool] = []

    def parent_initialize(self: PGVectorStore) -> None:
        pass

    def create_index(self: ParadeDBVectorStore) -> None:
        created.append(True)

    monkeypatch.setattr(PGVectorStore, "_initialize", parent_initialize)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", create_index)
    store = _make_store(use_bm25=False, perform_setup=True)

    store._initialize()

    assert created == []


def test_initialize_skips_when_already_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: List[bool] = []

    def parent_initialize(self: PGVectorStore) -> None:
        created.append(True)

    monkeypatch.setattr(PGVectorStore, "_initialize", parent_initialize)
    store = _make_store(perform_setup=True)
    store._is_initialized = True

    store._initialize()

    assert created == []


def test_initialize_ignores_bm25_index_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def parent_initialize(self: PGVectorStore) -> None:
        pass

    def create_index(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("index error")

    monkeypatch.setattr(PGVectorStore, "_initialize", parent_initialize)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", create_index)
    store = _make_store(perform_setup=True)

    store._initialize()


def test_initialize_raises_bm25_index_failure_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def parent_initialize(self: PGVectorStore) -> None:
        pass

    def create_index(self: ParadeDBVectorStore) -> None:
        raise RuntimeError("index error")

    monkeypatch.setattr(PGVectorStore, "_initialize", parent_initialize)
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", create_index)
    store = _make_store(perform_setup=True, initialization_fail_on_error=True)

    with pytest.raises(RuntimeError, match="index error"):
        store._initialize()
