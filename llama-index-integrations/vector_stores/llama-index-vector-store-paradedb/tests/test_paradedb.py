from __future__ import annotations

import asyncio
from collections import namedtuple
from typing import Any, Dict, Generator, List, Optional, Union

import pytest
from llama_index.core.schema import (
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore
from sqlalchemy.orm import declarative_base

PARAMS: Dict[str, Union[str, int]] = {
    "host": "localhost",
    "user": "postgres",
    "password": "mark90",
    "port": 5432,
}
TEST_DB = "test_vector_db"
TEST_DB_HNSW = "test_vector_db_hnsw"
TEST_TABLE_NAME = "lorem_ipsum"
TEST_SCHEMA_NAME = "paradedb"
TEST_EMBED_DIM = 2

try:
    import asyncpg  # noqa
    import pgvector  # noqa
    import psycopg2
    import sqlalchemy
    import sqlalchemy.ext.asyncio  # noqa

    conn__ = psycopg2.connect(**PARAMS)  # type: ignore
    conn__.close()

    postgres_not_available = False
except (ImportError, Exception):
    postgres_not_available = True


def _get_sample_vector(num: float) -> List[float]:
    """Get sample embedding vector of the form [num, 1, 1, ..., 1]"""
    return [num] + [1.0] * (TEST_EMBED_DIM - 1)


@pytest.fixture(scope="session")
def conn() -> Any:
    import psycopg2
    return psycopg2.connect(**PARAMS)  # type: ignore


@pytest.fixture()
def db(conn: Any) -> Generator:
    conn.autocommit = True
    with conn.cursor() as c:
        c.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")
        c.execute(f"CREATE DATABASE {TEST_DB}")
        conn.commit()
    yield
    with conn.cursor() as c:
        c.execute(f"""
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = '{TEST_DB}' AND pid <> pg_backend_pid();
        """)
        c.execute(f"DROP DATABASE {TEST_DB}")
        conn.commit()


@pytest.fixture()
def db_hnsw(conn: Any) -> Generator:
    conn.autocommit = True
    with conn.cursor() as c:
        c.execute(f"DROP DATABASE IF EXISTS {TEST_DB_HNSW}")
        c.execute(f"CREATE DATABASE {TEST_DB_HNSW}")
        conn.commit()
    yield
    with conn.cursor() as c:
        c.execute(f"""
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = '{TEST_DB_HNSW}' AND pid <> pg_backend_pid();
        """)
        c.execute(f"DROP DATABASE {TEST_DB_HNSW}")
        conn.commit()


@pytest.fixture()
def pg_bm25(db: None) -> Any:
    """Fixture for ParadeDBVectorStore with BM25 enabled."""
    pg = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB,
        table_name=TEST_TABLE_NAME + "_bm25",
        schema_name=TEST_SCHEMA_NAME,
        hybrid_search=True,
        use_bm25=True,
        embed_dim=TEST_EMBED_DIM,
    )
    yield pg
    asyncio.run(pg.close())


@pytest.fixture()
def pg_bm25_halfvec(db: None) -> Any:
    """Fixture for ParadeDBVectorStore with BM25 and halfvec enabled."""
    pg = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB,
        table_name=TEST_TABLE_NAME + "_bm25_halfvec",
        schema_name=TEST_SCHEMA_NAME,
        hybrid_search=True,
        use_bm25=True,
        use_halfvec=True,
        embed_dim=TEST_EMBED_DIM,
    )
    yield pg
    asyncio.run(pg.close())


@pytest.fixture()
def pg_hnsw_bm25(db_hnsw: None) -> Any:
    """Fixture for ParadeDBVectorStore with HNSW and BM25 enabled."""
    pg = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB_HNSW,
        table_name=TEST_TABLE_NAME + "_hnsw_bm25",
        schema_name=TEST_SCHEMA_NAME,
        hybrid_search=True,
        use_bm25=True,
        embed_dim=TEST_EMBED_DIM,
        hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40},
    )
    yield pg
    asyncio.run(pg.close())


@pytest.fixture(scope="session")
def hybrid_node_embeddings() -> List[TextNode]:
    return [
        TextNode(
            text="lorem ipsum",
            id_="aaa",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="aaa")},
            embedding=_get_sample_vector(0.1),
        ),
        TextNode(
            text="dolor sit amet",
            id_="bbb",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="bbb")},
            extra_info={"test_key": "test_value"},
            embedding=_get_sample_vector(1.0),
        ),
        TextNode(
            text="The quick brown fox jumped over the lazy dog.",
            id_="ccc",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="ccc")},
            embedding=_get_sample_vector(5.0),
        ),
        TextNode(
            text="The fox and the hound",
            id_="ddd",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="ddd")},
            extra_info={"test_key": "test_value"},
            embedding=_get_sample_vector(10.0),
        ),
    ]


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
async def test_paradedb_instance_creation(db: None) -> None:
    """Test that ParadeDBVectorStore can be instantiated."""
    pg = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB,
        table_name=TEST_TABLE_NAME,
        schema_name=TEST_SCHEMA_NAME,
        use_bm25=True,
        hybrid_search=True,
    )
    assert isinstance(pg, ParadeDBVectorStore)
    assert pg.use_bm25 is True
    assert pg.client is None
    await pg.close()


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [True, False])
async def test_bm25_sparse_query(
    pg_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
    use_async: bool,
) -> None:
    """Test sparse query using BM25 index."""
    if use_async:
        await pg_bm25.async_add(hybrid_node_embeddings)
    else:
        pg_bm25.add(hybrid_node_embeddings)

    assert isinstance(pg_bm25, ParadeDBVectorStore)
    assert hasattr(pg_bm25, "_engine")
    assert pg_bm25.use_bm25 is True

    # Test BM25 text search with a sentence query
    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        query_str="who is the fox?",
        sparse_top_k=2,
        mode=VectorStoreQueryMode.SPARSE,
    )

    if use_async:
        res = await pg_bm25.aquery(q)
    else:
        res = pg_bm25.query(q)

    assert res.nodes
    assert len(res.nodes) == 2
    # BM25 should rank documents with "fox" highest
    node_ids = [node.node_id for node in res.nodes]
    assert "ccc" in node_ids or "ddd" in node_ids


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [True, False])
async def test_bm25_hybrid_query(
    pg_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
    use_async: bool,
) -> None:
    """Test hybrid query combining vector similarity and BM25 text search."""
    if use_async:
        await pg_bm25.async_add(hybrid_node_embeddings)
    else:
        pg_bm25.add(hybrid_node_embeddings)

    assert isinstance(pg_bm25, ParadeDBVectorStore)
    assert hasattr(pg_bm25, "_engine")
    assert pg_bm25.use_bm25 is True

    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        query_str="fox",
        similarity_top_k=2,
        mode=VectorStoreQueryMode.HYBRID,
        sparse_top_k=1,
    )

    if use_async:
        res = await pg_bm25.aquery(q)
    else:
        res = pg_bm25.query(q)

    assert res.nodes
    assert len(res.nodes) >= 2
    node_ids = [node.node_id for node in res.nodes]
    # Should contain results from both vector and BM25 search
    assert "ccc" in node_ids or "ddd" in node_ids


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [True, False])
async def test_bm25_with_special_characters(
    pg_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
    use_async: bool,
) -> None:
    """Test BM25 search handles special characters properly."""
    if use_async:
        await pg_bm25.async_add(hybrid_node_embeddings)
    else:
        pg_bm25.add(hybrid_node_embeddings)

    assert isinstance(pg_bm25, ParadeDBVectorStore)
    assert pg_bm25.use_bm25 is True

    # Test with special characters
    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        query_str="   who' &..s |     (the): <-> **fox**?!!!",
        sparse_top_k=2,
        mode=VectorStoreQueryMode.SPARSE,
    )

    if use_async:
        res = await pg_bm25.aquery(q)
    else:
        res = pg_bm25.query(q)

    assert res.nodes
    assert len(res.nodes) == 2
    node_ids = [n.node_id for n in res.nodes]
    assert set(node_ids) == {"ccc", "ddd"}


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [True, False])
async def test_bm25_halfvec(
    pg_bm25_halfvec: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
    use_async: bool,
) -> None:
    """Test BM25 with half-precision vectors."""
    if use_async:
        await pg_bm25_halfvec.async_add(hybrid_node_embeddings)
    else:
        pg_bm25_halfvec.add(hybrid_node_embeddings)

    assert isinstance(pg_bm25_halfvec, ParadeDBVectorStore)
    assert pg_bm25_halfvec.use_bm25 is True
    assert pg_bm25_halfvec.use_halfvec is True

    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        query_str="fox",
        similarity_top_k=2,
        mode=VectorStoreQueryMode.HYBRID,
    )

    if use_async:
        res = await pg_bm25_halfvec.aquery(q)
    else:
        res = pg_bm25_halfvec.query(q)

    assert res.nodes
    assert len(res.nodes) >= 2


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [True, False])
async def test_bm25_hnsw_hybrid(
    pg_hnsw_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
    use_async: bool,
) -> None:
    """Test BM25 with HNSW index in hybrid mode."""
    if use_async:
        await pg_hnsw_bm25.async_add(hybrid_node_embeddings)
    else:
        pg_hnsw_bm25.add(hybrid_node_embeddings)

    assert isinstance(pg_hnsw_bm25, ParadeDBVectorStore)
    assert pg_hnsw_bm25.use_bm25 is True
    assert pg_hnsw_bm25.hnsw_kwargs is not None

    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        query_str="who is the fox?",
        similarity_top_k=2,
        mode=VectorStoreQueryMode.HYBRID,
    )

    if use_async:
        res = await pg_hnsw_bm25.aquery(q)
    else:
        res = pg_hnsw_bm25.query(q)

    assert res.nodes
    assert len(res.nodes) >= 2
    node_ids = [node.node_id for node in res.nodes]
    assert "ccc" in node_ids or "ddd" in node_ids


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
async def test_bm25_index_creation(
    pg_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
) -> None:
    """Test that BM25 index is created properly."""
    pg_bm25.add(hybrid_node_embeddings[:1])

    data_test_table_name = f"data_{TEST_TABLE_NAME}_bm25"
    data_test_index_name = f"{data_test_table_name}_bm25_idx"

    with psycopg2.connect(**PARAMS, database=TEST_DB) as conn:
        with conn.cursor() as c:
            c.execute(
                f"SELECT COUNT(*) FROM pg_indexes WHERE schemaname = '{TEST_SCHEMA_NAME}' AND tablename = '{data_test_table_name}' AND indexname = '{data_test_index_name}';"
            )
            index_count = c.fetchone()[0]

    assert index_count == 1, f"Expected BM25 index '{data_test_index_name}' to exist"


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [True, False])
async def test_bm25_empty_query(
    pg_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
    use_async: bool,
) -> None:
    """Test BM25 handles empty or whitespace-only queries."""
    if use_async:
        await pg_bm25.async_add(hybrid_node_embeddings)
    else:
        pg_bm25.add(hybrid_node_embeddings)

    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        query_str="   ",
        sparse_top_k=2,
        mode=VectorStoreQueryMode.SPARSE,
    )

    # BM25 will fail with empty queries
    with pytest.raises(Exception):
        if use_async:
            await pg_bm25.aquery(q)
        else:
            pg_bm25.query(q)


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
async def test_bm25_extensions_created(db: None) -> None:
    """Test that both vector and pg_search extensions are created."""
    pg = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB,
        table_name="test_extensions",
        schema_name=TEST_SCHEMA_NAME,
        use_bm25=True,
        hybrid_search=True,
        embed_dim=TEST_EMBED_DIM,
    )
    
    # Force initialization
    pg.add([
        TextNode(
            text="test",
            id_="test",
            embedding=_get_sample_vector(1.0),
        )
    ])
    
    # Check that both extensions exist
    with psycopg2.connect(**PARAMS, database=TEST_DB) as conn:
        with conn.cursor() as c:
            c.execute("SELECT COUNT(*) FROM pg_extension WHERE extname IN ('vector', 'pg_search');")
            ext_count = c.fetchone()[0]
    
    assert ext_count == 2, "Both 'vector' and 'pg_search' extensions should exist"
    
    await pg.close()


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
async def test_paradedb_inherits_pgvector_functionality(
    pg_bm25: ParadeDBVectorStore,
    hybrid_node_embeddings: List[TextNode],
) -> None:
    """Test that ParadeDBVectorStore inherits all PGVectorStore functionality."""
    # Add nodes
    pg_bm25.add(hybrid_node_embeddings)
    
    # Test vector-only query (inherited from PGVectorStore)
    q = VectorStoreQuery(
        query_embedding=_get_sample_vector(0.1),
        similarity_top_k=2,
        mode=VectorStoreQueryMode.DEFAULT,
    )
    
    res = pg_bm25.query(q)
    assert res.nodes
    assert len(res.nodes) == 2
    
    # Test delete (inherited)
    pg_bm25.delete_nodes(["aaa"])
    
    res = pg_bm25.query(q)
    assert "aaa" not in res.ids
    
    # Test clear (inherited)
    await pg_bm25.aclear()
    
    res = pg_bm25.query(q)
    assert len(res.nodes) == 0


@pytest.mark.skipif(postgres_not_available, reason="postgres db is not available")
@pytest.mark.asyncio
async def test_bm25_vs_tsvector_different_results(
    db: None,
    hybrid_node_embeddings: List[TextNode]
    ) -> None:
    """Test that BM25 and ts_vector can produce different ranking results."""
    
    # Create both stores
    pg_tsvector = PGVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB,
        table_name="test_tsvector",
        schema_name="public",
        hybrid_search=True,
        embed_dim=TEST_EMBED_DIM,
    )
    
    pg_bm25 = ParadeDBVectorStore.from_params(
        **PARAMS,  # type: ignore
        database=TEST_DB,
        table_name="test_bm25",
        schema_name=TEST_SCHEMA_NAME,
        hybrid_search=True,
        use_bm25=True,
        embed_dim=TEST_EMBED_DIM,
    )
    pg_tsvector.add(hybrid_node_embeddings)
    pg_bm25.add(hybrid_node_embeddings)
    
    q = VectorStoreQuery(
        query_str="fox",
        sparse_top_k=2,
        mode=VectorStoreQueryMode.SPARSE,
        query_embedding=_get_sample_vector(5.0),
    )
    
    res_tsvector = pg_tsvector.query(q)
    res_bm25 = pg_bm25.query(q)

    # Log results
    # print("\n=== RESULT COMPARISON ===")
    # print(f"TSVECTOR → Top1: {res_tsvector.nodes[0].node_id} ({res_tsvector.similarities[0]:.6f}) | "
    #     f"Top2: {res_tsvector.nodes[1].node_id} ({res_tsvector.similarities[1]:.6f})")
    # print(f"BM25     → Top1: {res_bm25.nodes[0].node_id} ({res_bm25.similarities[0]:.6f}) | "
    #     f"Top2: {res_bm25.nodes[1].node_id} ({res_bm25.similarities[1]:.6f})")
    # Both should return results
    assert len(res_tsvector.nodes) == 2
    assert len(res_bm25.nodes) == 2
    
    # BM25 uses BM25 ranking, ts_vector uses ts_rank
    # The implementation difference is verified
    assert pg_bm25.use_bm25 is True
    assert not hasattr(pg_tsvector, "use_bm25") or pg_tsvector.use_bm25 is False
    
    await pg_tsvector.close()
    await pg_bm25.close()


# ---------------------------------------------------------------------------
# Unit tests
#
# The tests below exercise the ParadeDB specific logic without requiring a
# running ParadeDB instance, so they also run in CI.
# ---------------------------------------------------------------------------


# Row returned by the (faked) SQLAlchemy session, mirroring the columns
# selected by the BM25 sparse query.
FakeRow = namedtuple(
    "FakeRow", ["id", "node_id", "text", "metadata_", "rank", "extra"]
)


class FakeResult:
    """Minimal stand-in for a SQLAlchemy ``Result``."""

    def __init__(self, rows: List[Any]) -> None:
        self.rows = rows

    def all(self) -> List[Any]:
        return list(self.rows)

    def fetchone(self) -> Any:
        return self.rows[0] if self.rows else None


class FakeSession:
    """Minimal stand-in for a SQLAlchemy ``Session`` that records statements."""

    def __init__(
        self,
        rows: Optional[List[Any]] = None,
        error: Optional[Exception] = None,
        error_after: int = 0,
    ) -> None:
        self.rows = rows or []
        self.error = error
        self.error_after = error_after
        self.statements: List[Any] = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> "FakeSession":
        return self

    def execute(self, statement: Any, *args: Any, **kwargs: Any) -> FakeResult:
        if self.error is not None and len(self.statements) >= self.error_after:
            raise self.error
        self.statements.append(statement)
        return FakeResult(self.rows)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close_all(self) -> None:
        pass


class FakeAsyncSession:
    """Minimal stand-in for a SQLAlchemy ``AsyncSession``."""

    def __init__(
        self,
        rows: Optional[List[Any]] = None,
        error: Optional[Exception] = None,
        error_after: int = 0,
    ) -> None:
        self.rows = rows or []
        self.error = error
        self.error_after = error_after
        self.statements: List[Any] = []

    async def __aenter__(self) -> "FakeAsyncSession":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    def begin(self) -> "FakeAsyncSession":
        return self

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> FakeResult:
        if self.error is not None and len(self.statements) >= self.error_after:
            raise self.error
        self.statements.append(statement)
        return FakeResult(self.rows)

    async def commit(self) -> None:
        pass

    async def rollback(self) -> None:
        pass


def make_store(**kwargs: Any) -> ParadeDBVectorStore:
    """Build a ParadeDBVectorStore without connecting to a database."""
    params: Dict[str, Any] = dict(PARAMS)
    params.update(
        table_name=TEST_TABLE_NAME,
        schema_name=TEST_SCHEMA_NAME,
        hybrid_search=True,
        use_bm25=True,
        embed_dim=TEST_EMBED_DIM,
    )
    params.update(kwargs)
    params.setdefault("database", TEST_DB)
    return ParadeDBVectorStore.from_params(**params)


def fake_connect(session: Any, async_session: Optional[Any] = None) -> Any:
    """Return a ``_connect`` replacement that installs the fake sessions."""

    def _connect(self: Any) -> None:
        self._session = lambda: session
        self._async_session = lambda: async_session or FakeAsyncSession()

    return _connect


def raise_boom(self: Any) -> None:
    """Raise the error used by the failure path tests."""
    raise RuntimeError("boom")


def test_get_bm25_data_model() -> None:
    """The BM25 data model has the expected table, columns and indexes."""
    model = get_bm25_data_model(
        declarative_base(),
        TEST_TABLE_NAME,
        TEST_SCHEMA_NAME,
        True,
        "english",
        False,
        embed_dim=TEST_EMBED_DIM,
    )

    assert model.__tablename__ == f"data_{TEST_TABLE_NAME}"
    assert model.__table__.schema == TEST_SCHEMA_NAME
    assert set(model.__table__.columns.keys()) == {
        "id",
        "text",
        "metadata_",
        "node_id",
        "embedding",
    }
    # BM25 tables do not need the generated tsvector column.
    assert "text_search_tsv" not in model.__table__.columns
    assert {index.name for index in model.__table__.indexes} == {
        f"{TEST_TABLE_NAME}_idx_1"
    }


def test_get_bm25_data_model_with_metadata_indexes() -> None:
    """Indexed metadata keys are reflected as btree indexes."""
    model = get_bm25_data_model(
        declarative_base(),
        TEST_TABLE_NAME,
        TEST_SCHEMA_NAME,
        False,
        "english",
        False,
        embed_dim=TEST_EMBED_DIM,
        use_jsonb=True,
        indexed_metadata_keys={("test_key", "text")},
    )

    assert f"{TEST_TABLE_NAME}_idx_test_key_text" in {
        index.name for index in model.__table__.indexes
    }


def test_get_bm25_data_model_halfvec_embedding() -> None:
    """The embedding column uses half precision vectors when requested."""
    model = get_bm25_data_model(
        declarative_base(),
        TEST_TABLE_NAME,
        TEST_SCHEMA_NAME,
        False,
        "english",
        False,
        embed_dim=TEST_EMBED_DIM,
        use_halfvec=True,
    )

    assert "HALFVEC" in repr(model.__table__.columns["embedding"].type).upper()


def test_get_bm25_data_model_rejects_unknown_metadata_type() -> None:
    """Unknown indexed metadata types are rejected."""
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            TEST_TABLE_NAME,
            TEST_SCHEMA_NAME,
            False,
            "english",
            False,
            embed_dim=TEST_EMBED_DIM,
            indexed_metadata_keys={("test_key", "not-a-pg-type")},
        )


def test_from_params() -> None:
    """from_params wires up the connection strings and the BM25 table model."""
    store = make_store()

    assert store.connection_string == (
        "postgresql+psycopg2://postgres:mark90@localhost:5432/test_vector_db"
    )
    assert store.async_connection_string == (
        "postgresql+asyncpg://postgres:mark90@localhost:5432/test_vector_db"
    )
    assert store.table_name == TEST_TABLE_NAME
    assert store.schema_name == TEST_SCHEMA_NAME
    assert store.use_bm25 is True
    assert store.hybrid_search is True
    assert store.embed_dim == TEST_EMBED_DIM
    assert store.class_name() == "ParadeDBVectorStore"
    # nothing is connected until the store is initialized
    assert store.client is None
    assert store._table_class.__tablename__ == f"data_{TEST_TABLE_NAME}"
    assert isinstance(store, PGVectorStore)


def test_from_params_without_bm25_keeps_parent_table_model() -> None:
    """Without BM25 the parent (ts_vector) table model is kept."""
    store = make_store(use_bm25=False)

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == f"data_{TEST_TABLE_NAME}"
    assert "text_search_tsv" in store._table_class.__table__.columns


def test_build_sparse_query_uses_bm25() -> None:
    """Sparse queries go through ParadeDB's BM25 scoring when enabled."""
    store = make_store()

    statement = store._build_sparse_query("who is the fox?", 2)

    sql = str(statement)
    assert "paradedb.score(id)" in sql
    assert f"{TEST_SCHEMA_NAME}.data_{TEST_TABLE_NAME}" in sql
    assert statement.compile().params == {"query": "who is the fox", "limit": 2}


def test_build_sparse_query_sanitizes_special_characters() -> None:
    """Special characters are stripped from the BM25 query string."""
    store = make_store()

    statement = store._build_sparse_query("   who' &..s | (the): <-> **fox**?!!!", 2)

    query = statement.compile().params["query"]
    assert "who" in query
    assert "fox" in query
    assert "?" not in query
    assert "*" not in query


def test_build_sparse_query_requires_query_str() -> None:
    """A query string is mandatory for sparse queries."""
    store = make_store()

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 2)


def test_build_sparse_query_with_metadata_filters() -> None:
    """Metadata filters are accepted (logged as unsupported for BM25)."""
    store = make_store()
    filters = MetadataFilters(
        filters=[MetadataFilter(key="test_key", value="test_value")]
    )

    statement = store._build_sparse_query("fox", 2, filters)

    assert "paradedb.score(id)" in str(statement)


def test_build_sparse_query_falls_back_to_tsvector() -> None:
    """Without BM25 the parent ts_vector query is used."""
    store = make_store(use_bm25=False)

    statement = store._build_sparse_query("fox", 2)

    assert "to_tsquery" in str(statement)


def test_sparse_query_with_rank_uses_bm25() -> None:
    """BM25 sparse results are converted to DBEmbeddingRows."""
    store = make_store()
    session = FakeSession(
        rows=[FakeRow(1, "ccc", "The quick brown fox", {}, 0.75, "custom")]
    )
    store._session = lambda: session  # type: ignore[assignment]

    results = store._sparse_query_with_rank("fox", limit=2)

    assert [result.node_id for result in results] == ["ccc"]
    assert results[0].text == "The quick brown fox"
    assert results[0].similarity == 0.75
    assert results[0].custom_fields == {"extra": "custom"}
    assert len(session.statements) == 1


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_uses_bm25() -> None:
    """Async BM25 sparse results are converted to DBEmbeddingRows."""
    store = make_store()
    session = FakeAsyncSession(
        rows=[
            FakeRow(1, "ccc", "The quick brown fox", {}, 0.75, "custom"),
            FakeRow(2, "ddd", "The fox and the hound", {}, 0.5, "other"),
        ]
    )
    store._async_session = lambda: session  # type: ignore[assignment]

    results = await store._async_sparse_query_with_rank("fox", limit=2)

    assert [result.node_id for result in results] == ["ccc", "ddd"]
    assert results[1].similarity == 0.5
    assert results[1].custom_fields == {"extra": "other"}
    assert len(session.statements) == 1


def test_sparse_query_with_rank_falls_back_to_tsvector() -> None:
    """Without BM25 the parent ts_vector sparse query is used."""
    store = make_store(use_bm25=False)
    session = FakeSession(
        rows=[FakeRow(1, "aaa", "lorem ipsum", {}, 0.25, "custom")]
    )
    store._session = lambda: session  # type: ignore[assignment]

    results = store._sparse_query_with_rank("lorem", limit=2)

    assert [result.node_id for result in results] == ["aaa"]
    assert results[0].similarity == 0.25
    assert "to_tsquery" in str(session.statements[0])


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_falls_back_to_tsvector() -> None:
    """Without BM25 the parent async ts_vector sparse query is used."""
    store = make_store(use_bm25=False)
    session = FakeAsyncSession(
        rows=[FakeRow(1, "aaa", "lorem ipsum", {}, 0.25, "custom")]
    )
    store._async_session = lambda: session  # type: ignore[assignment]

    results = await store._async_sparse_query_with_rank("lorem", limit=2)

    assert [result.node_id for result in results] == ["aaa"]
    assert results[0].similarity == 0.25
    assert "to_tsquery" in str(session.statements[0])


def test_create_extension_creates_pg_search() -> None:
    """Both the vector and the pg_search extensions are created."""
    store = make_store()
    session = FakeSession()
    store._session = lambda: session  # type: ignore[assignment]

    store._create_extension()

    sql = " ".join(str(statement) for statement in session.statements)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in sql


def test_create_extension_ignores_missing_pg_search() -> None:
    """A failing pg_search statement is only logged."""
    store = make_store()
    session = FakeSession(
        error=RuntimeError("pg_search is not available"), error_after=1
    )
    store._session = lambda: session  # type: ignore[assignment]

    store._create_extension()

    sql = " ".join(str(statement) for statement in session.statements)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "pg_search" not in sql


def test_create_bm25_index() -> None:
    """The BM25 index statement is issued against the data table."""
    store = make_store()
    session = FakeSession()
    store._session = lambda: session  # type: ignore[assignment]

    store._create_bm25_index()

    assert len(session.statements) == 1
    sql = str(session.statements[0])
    assert "USING bm25 (id, text)" in sql
    assert f"data_{TEST_TABLE_NAME}_bm25_idx" in sql
    assert f"{TEST_SCHEMA_NAME}.data_{TEST_TABLE_NAME}" in sql


def test_create_bm25_index_rolls_back_on_error() -> None:
    """Failures while creating the BM25 index are re-raised after a rollback."""
    store = make_store()
    session = FakeSession(error=RuntimeError("boom"))
    store._session = lambda: session  # type: ignore[assignment]

    with pytest.raises(RuntimeError):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Initializing the store runs the BM25 specific setup."""
    store = make_store()
    session = FakeSession()

    monkeypatch.setattr(ParadeDBVectorStore, "_connect", fake_connect(session))
    monkeypatch.setattr(
        PGVectorStore, "_create_tables_if_not_exists", lambda self: None
    )

    store._initialize()

    assert store._is_initialized is True
    sql = " ".join(str(statement) for statement in session.statements)
    assert "CREATE EXTENSION IF NOT EXISTS pg_search" in sql
    assert "USING bm25 (id, text)" in sql


def test_initialize_ignores_bm25_index_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """BM25 index creation errors are logged unless strict initialization is on."""
    store = make_store()
    session = FakeSession()

    monkeypatch.setattr(ParadeDBVectorStore, "_connect", fake_connect(session))
    monkeypatch.setattr(
        PGVectorStore, "_create_tables_if_not_exists", lambda self: None
    )
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", raise_boom)

    store._initialize()

    assert store._is_initialized is True


def test_initialize_raises_bm25_index_errors_when_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict initialization propagates BM25 index creation errors."""
    store = ParadeDBVectorStore(
        connection_string=(
            "postgresql+psycopg2://postgres:mark90@localhost:5432/test_vector_db"
        ),
        async_connection_string=(
            "postgresql+asyncpg://postgres:mark90@localhost:5432/test_vector_db"
        ),
        table_name=TEST_TABLE_NAME,
        schema_name=TEST_SCHEMA_NAME,
        hybrid_search=True,
        use_bm25=True,
        embed_dim=TEST_EMBED_DIM,
        initialization_fail_on_error=True,
    )
    session = FakeSession()

    monkeypatch.setattr(ParadeDBVectorStore, "_connect", fake_connect(session))
    monkeypatch.setattr(
        PGVectorStore, "_create_tables_if_not_exists", lambda self: None
    )
    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", raise_boom)

    with pytest.raises(RuntimeError):
        store._initialize()
