from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.constants import DOC_TYPES, DOC_TYPE_ALIASES
from app.core.observability import is_langfuse_enabled
from app.db.models import Base, DocumentModel, ensure_query_logs_schema
from app.db.session import engine
from app.mcp_server import mcp
from app.services.embedding_factory import validate_embedding_config
from app.services.retrieval_service import get_retrieval_mode

logger = logging.getLogger(__name__)

# Cria aplicação ASGI do servidor MCP e integra seu lifespan ao FastAPI
mcp_app = mcp.http_app(path="/")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    ensure_query_logs_schema(engine)
    validate_embedding_config(raise_on_missing_token=False)
    async with mcp_app.lifespan(app):
        yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "API e Servidor MCP para consulta e análise de legislação e matérias legislativas "
        "da Câmara de Vereadores de Santana do Livramento utilizando Busca Híbrida, Reranking e LangGraph."
    ),
    lifespan=lifespan,
)

app.include_router(api_router, prefix="/api/v1")
app.mount("/mcp", mcp_app)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_workbench():
    return FileResponse(STATIC_DIR / "index.html")


def _get_corpus_coverage(db: Optional[Session]) -> Tuple[int, Dict[str, int]]:
    coverage: Dict[str, int] = {dt: 0 for dt in DOC_TYPES}
    if db is None:
        return 0, coverage
    try:
        rows = (
            db.query(DocumentModel.doc_type, func.count(DocumentModel.id))
            .group_by(DocumentModel.doc_type)
            .all()
        )
    except SQLAlchemyError as exc:
        logger.warning("Não foi possível consultar cobertura do acervo em /health: %s", exc)
        return 0, coverage

    total_documents = 0
    for raw_doc_type, count in rows:
        cnt = int(count or 0)
        total_documents += cnt
        canonical = DOC_TYPE_ALIASES.get(raw_doc_type, raw_doc_type)
        coverage[canonical] = coverage.get(canonical, 0) + cnt
    return total_documents, coverage


@app.get("/health", tags=["Health Check"])
def health_check(db: Session = Depends(get_db)):
    total_documents, coverage_by_doc_type = _get_corpus_coverage(db)
    return {
        "status": "healthy",
        "version": settings.VERSION,
        "llm_model": settings.GEMINI_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_dim": settings.EMBEDDING_DIM,
        "vector_backend": "pgvector",
        "reranker_enabled": settings.ENABLE_RERANKER,
        "retrieval_mode": get_retrieval_mode(use_hybrid=True),
        "total_documents": total_documents,
        "coverage_by_doc_type": coverage_by_doc_type,
        "langfuse_enabled": is_langfuse_enabled(),
    }
