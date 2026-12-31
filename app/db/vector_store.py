from typing import Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from langchain_core.documents import Document
from langchain_postgres import PGVector

from app.core.config import settings
from app.db.session import engine
from app.services.embedding_factory import (
    clear_embeddings_cache,
    get_embeddings,
    sanitize_collection_name,
)

_vector_store_cache: Dict[str, PGVector] = {}


def clear_vector_store_cache() -> None:
    """Limpa caches de PGVector, modelos de embeddings e sessões FlashRank em memória."""
    _vector_store_cache.clear()
    clear_embeddings_cache()
    try:
        from app.services.retrieval_service import clear_reranker_cache

        clear_reranker_cache()
    except Exception:
        pass


def get_collection_vector_dim(collection_name: str) -> Optional[int]:
    """Consulta a dimensionalidade real dos vetores já persistidos em uma coleção pgvector."""
    sql = """
        SELECT vector_dims(e.embedding)
        FROM langchain_pg_embedding e
        INNER JOIN langchain_pg_collection c ON c.uuid = e.collection_id
        WHERE c.name = :collection_name
        LIMIT 1
    """
    try:
        with engine.connect() as conn:
            val = conn.execute(text(sql), {"collection_name": collection_name}).scalar()
            return int(val) if val is not None else None
    except SQLAlchemyError:
        return None


def verify_collection_compatibility(
    collection_name: str,
    expected_dim: Optional[int],
) -> None:
    """Garante que não haja mistura incompatível de dimensões vetoriais na mesma coleção pgvector."""
    if expected_dim is None:
        return
    existing_dim = get_collection_vector_dim(collection_name)
    if existing_dim is not None and existing_dim != expected_dim:
        raise ValueError(
            f"Incompatibilidade de dimensão na coleção pgvector '{collection_name}': "
            f"vetores persistidos possuem {existing_dim}d, mas o modelo/configuração atual exige {expected_dim}d. "
            "Use uma coleção dedicada (via sanitize_collection_name) ou recrie o índice (--reindex)."
        )


def _patch_langchain_postgres_metadata() -> None:
    """Evita erro 'Table langchain_pg_collection is already defined' em reloads do Uvicorn."""
    try:
        import langchain_postgres.vectorstores as _lp_vstore
        if getattr(_lp_vstore, "_classes", None) is None:
            for _tname in ("langchain_pg_embedding", "langchain_pg_collection"):
                if _tname in _lp_vstore.Base.metadata.tables:
                    _lp_vstore.Base.metadata.remove(_lp_vstore.Base.metadata.tables[_tname])
    except Exception:
        pass


def get_vector_store(
    embedding_model: Optional[str] = None,
    embedding_dim: Optional[int] = None,
    collection_name: Optional[str] = None,
    device: Optional[str] = None,
    dtype: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> PGVector:
    """Retorna o Vector Store PostgreSQL + pgvector isolado por modelo/dimensão."""
    resolved_collection = collection_name or sanitize_collection_name(
        model_name=embedding_model,
        embedding_dim=embedding_dim,
    )

    if resolved_collection in _vector_store_cache:
        return _vector_store_cache[resolved_collection]

    _patch_langchain_postgres_metadata()

    embeddings = get_embeddings(
        model_name=embedding_model,
        embedding_dim=embedding_dim,
        device=device,
        dtype=dtype,
        batch_size=batch_size,
    )

    store = PGVector(
        embeddings=embeddings,
        collection_name=resolved_collection,
        connection=settings.DATABASE_URL,
        use_jsonb=True,
    )
    _vector_store_cache[resolved_collection] = store
    return store


def get_all_indexed_documents(
    doc_type_filter: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> List[Document]:
    """Lê todos os chunks persistidos no pgvector para indexação lexical (BM25)."""
    resolved_collection = collection_name or sanitize_collection_name()

    sql = """
        SELECT e.document, e.cmetadata
        FROM langchain_pg_embedding e
        INNER JOIN langchain_pg_collection c ON c.uuid = e.collection_id
        WHERE c.name = :collection_name
    """
    params = {"collection_name": resolved_collection}

    if doc_type_filter:
        sql += " AND e.cmetadata ->> 'doc_type' = :doc_type"
        params["doc_type"] = doc_type_filter

    try:
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params).fetchall()
    except SQLAlchemyError:
        return []

    return [
        Document(
            page_content=row[0] or "",
            metadata=dict(row[1] or {}),
        )
        for row in rows
        if row[0]
    ]
