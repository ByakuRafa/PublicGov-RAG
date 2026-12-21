import hashlib
import logging
import time
from typing import Any, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.schemas.query import (
    QueryRequest,
    QueryResponse,
    SearchChunkResult,
    SearchRequest,
    SearchResponse,
)
from app.services.rag_service import answer_question
from app.services.retrieval_service import get_retrieval_mode, hybrid_retrieve_and_rerank
from app.db.models import QueryLogModel

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/ask", response_model=QueryResponse)
async def ask_oracle(request: QueryRequest, db: Session = Depends(get_db)):
    try:
        return await answer_question(
            question=request.question,
            doc_type_filter=request.doc_type_filter,
            db=db
        )
    except Exception as exc:
        logger.exception("Erro ao processar consulta legislativa no Oráculo: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Falha ao processar consulta: {str(exc)}",
        )


def _parse_page(raw_page: Any) -> int:
    if raw_page is None or isinstance(raw_page, bool):
        return 0
    try:
        return int(raw_page)
    except (TypeError, ValueError):
        return 0


def _parse_optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_chunk_id(metadata: dict, source_file: str, doc_type: str, page: int, content: str) -> str:
    explicit = metadata.get("chunk_id") or metadata.get("id")
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    digest_input = f"{source_file}|{doc_type}|{page}|{content}".encode("utf-8")
    return hashlib.sha256(digest_input).hexdigest()[:24]


@router.post("/search", response_model=SearchResponse)
def search_chunks(request: SearchRequest):
    """Executa busca híbrida (pgvector + BM25 + RRF/Rerank) retornando trechos sem síntese LLM."""
    clean_query = request.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="O campo 'query' não pode ser vazio.",
        )

    single_filter, multi_filter = request.resolve_doc_type_filters()
    started = time.perf_counter()
    try:
        docs = hybrid_retrieve_and_rerank(
            query=clean_query,
            doc_type_filter=single_filter,
            doc_types=multi_filter,
            top_n=request.top_k,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        retrieval_mode = get_retrieval_mode(use_hybrid=True)

        results = []
        for doc in docs:
            raw_meta = dict(doc.metadata or {})
            source_file = str(raw_meta.get("source_file") or "Desconhecido")
            doc_type = str(raw_meta.get("doc_type") or "Desconhecido")
            page = _parse_page(raw_meta.get("page"))
            content = doc.page_content or ""
            chunk_id = _build_chunk_id(raw_meta, source_file, doc_type, page, content)

            rrf_score = _parse_optional_float(raw_meta.get("rrf_score"))
            rerank_score = _parse_optional_float(raw_meta.get("rerank_score"))
            fallback_score = _parse_optional_float(raw_meta.get("score"))
            score = (
                rerank_score
                if rerank_score is not None
                else (rrf_score if rrf_score is not None else (fallback_score if fallback_score is not None else 0.0))
            )

            results.append(
                SearchChunkResult(
                    chunk_id=chunk_id,
                    content=content,
                    score=score,
                    doc_type=doc_type,
                    source_file=source_file,
                    page=page,
                    metadata=raw_meta,
                    rrf_score=rrf_score,
                    rerank_score=rerank_score,
                )
            )

        total_hits = len(results)
        return SearchResponse(
            query=clean_query,
            retrieval_mode=retrieval_mode,
            latency_ms=latency_ms,
            total_hits=total_hits,
            total_results=total_hits,
            results=results,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Erro na busca híbrida direta: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Falha na busca híbrida: {str(exc)}",
        )

@router.get("/history")
def get_query_history(limit: int = 10, db: Session = Depends(get_db)):
    """Retorna o histórico de auditoria das perguntas feitas ao sistema."""
    logs = db.query(QueryLogModel).order_by(QueryLogModel.created_at.desc()).limit(limit).all()
    return logs


@router.get("/metrics")
def get_query_metrics(db: Session = Depends(get_db)):
    """Retorna métricas agregadas de telemetria (latência, tokens e custo estimado)."""
    row = db.query(
        func.count(QueryLogModel.id).label("total_queries"),
        func.avg(QueryLogModel.latency_ms).label("avg_latency_ms"),
        func.sum(QueryLogModel.prompt_tokens).label("total_prompt_tokens"),
        func.sum(QueryLogModel.completion_tokens).label("total_completion_tokens"),
        func.sum(QueryLogModel.estimated_cost_usd).label("total_estimated_cost_usd"),
    ).one()
    return {
        "total_queries": int(row.total_queries or 0),
        "avg_latency_ms": round(float(row.avg_latency_ms), 2) if row.avg_latency_ms is not None else 0.0,
        "total_prompt_tokens": int(row.total_prompt_tokens or 0),
        "total_completion_tokens": int(row.total_completion_tokens or 0),
        "total_estimated_cost_usd": round(float(row.total_estimated_cost_usd or 0.0), 6),
    }