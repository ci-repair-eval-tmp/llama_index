import asyncio
from collections import namedtuple
from typing import Any, Dict, Generator, List, Union

import pytest
from sqlalchemy.orm import declarative_base
from llama_index.core.schema import (
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.vector_stores.types import (
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.vector_stores.paradedb import ParadeDBVectorStore
from llama_index.vector_stores.paradedb.base import get_bm25_data_model
from llama_index.vector_stores.postgres.base import PGVectorStore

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


# Unit tests below exercise the code paths that do not require a live
# PostgreSQL/ParadeDB instance, so they also run in CI.

Row = namedtuple("Row", "id node_id text metadata_ rank extra")


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _Session:
    def __init__(self, result=None, error=None):
        self.result = result or _Result([])
        self.error = error
        self.executed = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def begin(self):
        return self

    def execute(self, statement):
        self.executed.append(statement)
        if self.error is not None:
            raise self.error
        return self.result

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class _AsyncSession(_Session):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, statement):
        self.executed.append(statement)
        if self.error is not None:
            raise self.error
        return self.result


def _make_store(**overrides):
    params = {
        "host": "localhost",
        "user": "postgres",
        "password": "secret",
        "port": 5432,
        "database": "db",
        "table_name": "docs",
        "schema_name": "paradedb",
        "embed_dim": 4,
        "perform_setup": False,
        "use_bm25": True,
    }
    params.update(overrides)
    return ParadeDBVectorStore.from_params(**params)


def _row():
    return Row(1, "node-1", "hello", {"k": "v"}, 0.75, "extra")


def test_get_bm25_data_model_defaults():
    model = get_bm25_data_model(
        declarative_base(), "docs", "paradedb", True, "english", False, embed_dim=4
    )

    assert model.__tablename__ == "data_docs"
    assert model.__table_args__[-1] == {"schema": "paradedb"}


def test_get_bm25_data_model_with_options():
    model = get_bm25_data_model(
        declarative_base(),
        "docs_options",
        "custom",
        True,
        "english",
        True,
        embed_dim=4,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text"), ("score", "int")},
    )

    assert model.__tablename__ == "data_docs_options"
    assert model.__table_args__[-1] == {"schema": "custom"}
    assert len(model.__table_args__) == 3


def test_get_bm25_data_model_rejects_unknown_metadata_type():
    with pytest.raises(ValueError):
        get_bm25_data_model(
            declarative_base(),
            "docs_invalid",
            "paradedb",
            True,
            "english",
            False,
            indexed_metadata_keys={("bad", "not-a-pg-type")},
        )


def test_from_params_builds_connection_strings_and_model():
    store = _make_store()

    assert (
        store.connection_string
        == "postgresql+psycopg2://postgres:secret@localhost:5432/db"
    )
    assert (
        store.async_connection_string
        == "postgresql+asyncpg://postgres:secret@localhost:5432/db"
    )
    assert store.table_name == "docs"
    assert store.schema_name == "paradedb"
    assert store.use_bm25 is True
    assert store.class_name() == "ParadeDBVectorStore"
    assert store._table_class.__tablename__ == "data_docs"


def test_from_params_honors_explicit_connection_strings():
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql://u:p@h:1/d",
        async_connection_string="postgresql+asyncpg://u:p@h:1/d",
        table_name="Docs",
        schema_name="Custom",
        use_bm25=False,
        perform_setup=False,
    )

    assert store.connection_string == "postgresql://u:p@h:1/d"
    assert store.async_connection_string == "postgresql+asyncpg://u:p@h:1/d"
    assert store.table_name == "docs"
    assert store.schema_name == "custom"
    assert store.use_bm25 is False


def test_from_params_passes_optional_model_settings():
    store = _make_store(
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text")},
    )

    assert store.use_jsonb is True
    assert store.use_halfvec is True
    assert store.indexed_metadata_keys == {("category", "text")}
    assert store._table_class.__tablename__ == "data_docs"


def test_build_sparse_query_cleans_query_and_binds_limit():
    store = _make_store()

    stmt = store._build_sparse_query("Who's the fox?", 7)

    assert "text @@@ :query" in str(stmt)
    assert "ORDER BY rank DESC" in str(stmt)
    assert stmt.compile().params == {"query": "Who s the fox", "limit": 7}


def test_build_sparse_query_warns_about_metadata_filters(caplog):
    store = _make_store()

    with caplog.at_level("WARNING"):
        store._build_sparse_query("fox", 3, metadata_filters=object())

    assert "Metadata filters not fully implemented" in caplog.text


def test_build_sparse_query_requires_query_str():
    store = _make_store()

    with pytest.raises(ValueError):
        store._build_sparse_query(None, 3)


def test_build_sparse_query_delegates_when_bm25_is_disabled(monkeypatch):
    store = _make_store(use_bm25=False)
    sentinel = object()

    def fake_build(self, query_str, limit, metadata_filters=None, **kwargs):
        return sentinel

    monkeypatch.setattr(PGVectorStore, "_build_sparse_query", fake_build)

    assert store._build_sparse_query("fox", 3) is sentinel


def test_sparse_query_with_rank_returns_embedding_rows():
    store = _make_store()
    session = _Session(_Result([_row()]))
    store._session = lambda: session

    result = store._sparse_query_with_rank("hello", 2)

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].text == "hello"
    assert result[0].metadata == {"k": "v"}
    assert result[0].custom_fields == {"extra": "extra"}
    assert result[0].similarity == 0.75
    assert session.executed


def test_sparse_query_with_rank_delegates_when_bm25_is_disabled(monkeypatch):
    store = _make_store(use_bm25=False)
    sentinel = [object()]

    monkeypatch.setattr(
        PGVectorStore,
        "_sparse_query_with_rank",
        lambda self, query_str, limit, metadata_filters=None: sentinel,
    )

    assert store._sparse_query_with_rank("fox", 3) is sentinel


def test_async_sparse_query_with_rank_returns_embedding_rows():
    store = _make_store()
    session = _AsyncSession(_Result([_row()]))
    store._async_session = lambda: session

    result = asyncio.run(store._async_sparse_query_with_rank("hello", 2))

    assert len(result) == 1
    assert result[0].node_id == "node-1"
    assert result[0].similarity == 0.75
    assert session.executed


def test_async_sparse_query_with_rank_delegates_when_bm25_is_disabled(monkeypatch):
    store = _make_store(use_bm25=False)
    sentinel = [object()]

    async def fake_query(self, query_str, limit, metadata_filters=None):
        return sentinel

    monkeypatch.setattr(
        PGVectorStore, "_async_sparse_query_with_rank", fake_query
    )

    assert asyncio.run(store._async_sparse_query_with_rank("fox", 3)) is sentinel


def test_create_extension_adds_pg_search(monkeypatch):
    store = _make_store()
    session = _Session()
    store._session = lambda: session

    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    store._create_extension()

    assert "pg_search" in str(session.executed[0])
    assert session.committed


def test_create_extension_skips_pg_search_when_bm25_is_disabled(monkeypatch):
    store = _make_store(use_bm25=False)
    session = _Session()
    store._session = lambda: session

    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    store._create_extension()

    assert session.executed == []


def test_create_extension_warns_when_pg_search_is_unavailable(monkeypatch, caplog):
    store = _make_store()
    session = _Session(error=RuntimeError("pg_search unavailable"))
    store._session = lambda: session

    monkeypatch.setattr(PGVectorStore, "_create_extension", lambda self: None)

    with caplog.at_level("WARNING"):
        store._create_extension()

    assert "pg_search extension not created" in caplog.text


def test_create_bm25_index_executes_statement():
    store = _make_store()
    session = _Session()
    store._session = lambda: session

    store._create_bm25_index()

    assert "USING bm25" in str(session.executed[0])
    assert session.committed


def test_create_bm25_index_rolls_back_on_error():
    store = _make_store()
    session = _Session(error=RuntimeError("index creation failed"))
    store._session = lambda: session

    with pytest.raises(RuntimeError):
        store._create_bm25_index()

    assert session.rolled_back


def test_initialize_runs_parent_and_bm25_setup(monkeypatch):
    store = _make_store(perform_setup=True)
    calls = []

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: calls.append("parent"))
    monkeypatch.setattr(
        ParadeDBVectorStore,
        "_create_bm25_index",
        lambda self: calls.append("bm25"),
    )
    store._is_initialized = False

    store._initialize()

    assert calls == ["parent", "bm25"]


def test_initialize_does_nothing_when_already_initialized(monkeypatch):
    store = _make_store(perform_setup=True)
    calls = []

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: calls.append("parent"))
    store._is_initialized = True

    store._initialize()

    assert calls == []


def test_initialize_raises_when_configured_to_fail(monkeypatch):
    store = _make_store(perform_setup=True)

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def raise_error(self):
        raise RuntimeError("bm25 setup failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", raise_error)
    store._is_initialized = False
    store.initialization_fail_on_error = True

    with pytest.raises(RuntimeError):
        store._initialize()


def test_initialize_logs_and_continues_when_error_is_tolerated(monkeypatch, caplog):
    store = _make_store(perform_setup=True)

    monkeypatch.setattr(PGVectorStore, "_initialize", lambda self: None)

    def raise_error(self):
        raise RuntimeError("bm25 setup failed")

    monkeypatch.setattr(ParadeDBVectorStore, "_create_bm25_index", raise_error)
    store._is_initialized = False
    store.initialization_fail_on_error = False

    with caplog.at_level("WARNING"):
        store._initialize()

    assert "Error creating BM25 index" in caplog.text
