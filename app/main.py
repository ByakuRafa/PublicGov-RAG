from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.core.config import settings
from app.core.hardware import (
    apply_early_process_env,
    configure_cpu_runtime,
    detect_hardware_capabilities,
    resolve_embedding_runtime,
)

# Garante TOKENIZERS_PARALLELISM antes de inicializar tokenizers/FastAPI
apply_early_process_env(tokenizers_parallelism=settings.TOKENIZERS_PARALLELISM)

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.api.v1.router import api_router
from app.core.constants import DOC_TYPES, DOC_TYPE_ALIASES
from app.core.observability import is_langfuse_enabled
from app.db.models import Base, DocumentModel, ensure_query_logs_schema
from app.db.session import engine
from app.mcp_server import mcp
from app.services.embedding_factory import (
    get_loaded_embedding_diagnostics,
    validate_embedding_config,
)
from app.services.retrieval_service import get_retrieval_mode

logger = logging.getLogger(__name__)

# Cria aplicação ASGI do servidor MCP e integra seu lifespan ao FastAPI
mcp_app = mcp.http_app(path="/")


def _resolve_startup_runtime_summary() -> Dict[str, Any]:
    """Resolve diagnóstico de hardware/embeddings sem baixar pesos na inicialização."""
    loaded = get_loaded_embedding_diagnostics()
    if loaded is not None:
        return {
            "hardware_profile": loaded.get("hardware_profile"),
            "embedding_device": loaded.get("device"),
            "embedding_dtype_requested": loaded.get("requested_dtype"),
            "embedding_dtype_effective": loaded.get("effective_dtype"),
            "embedding_param_dtype": loaded.get("actual_param_dtype"),
            "embedding_batch_size": loaded.get("batch_size"),
            "embedding_text_only_requested": loaded.get("text_only_requested"),
            "embedding_text_only_effective": loaded.get("text_only_effective"),
        }

    try:
        caps = detect_hardware_capabilities()
        runtime = resolve_embedding_runtime(
            model_name=settings.EMBEDDING_MODEL,
            requested_device=settings.EMBEDDING_DEVICE,
            requested_dtype=settings.EMBEDDING_DTYPE,
            configured_batch_size=settings.EMBEDDING_BATCH_SIZE,
            text_only=settings.EMBEDDING_TEXT_ONLY,
            configured_cpu_threads=settings.CPU_NUM_THREADS,
            configured_interop_threads=settings.CPU_NUM_INTEROP_THREADS,
            capabilities=caps,
        )
        return {
            "hardware_profile": runtime.profile.value,
            "embedding_device": runtime.device,
            "embedding_dtype_requested": runtime.requested_dtype,
            "embedding_dtype_effective": runtime.effective_dtype_name,
            "embedding_param_dtype": None,
            "embedding_batch_size": runtime.batch_size,
            "embedding_text_only_requested": runtime.text_only_requested,
            "embedding_text_only_effective": None,
        }
    except Exception as exc:
        logger.warning("Não foi possível resolver perfil de hardware de embeddings: %s", exc)
        return {
            "hardware_profile": "invalid_config",
            "embedding_device": settings.EMBEDDING_DEVICE,
            "embedding_dtype_requested": settings.EMBEDDING_DTYPE,
            "embedding_dtype_effective": None,
            "embedding_param_dtype": None,
            "embedding_batch_size": settings.EMBEDDING_BATCH_SIZE,
            "embedding_text_only_requested": settings.EMBEDDING_TEXT_ONLY,
            "embedding_text_only_effective": None,
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    ensure_query_logs_schema(engine)
    validate_embedding_config(raise_on_missing_token=False)

    caps = detect_hardware_capabilities()
    runtime = resolve_embedding_runtime(
        model_name=settings.EMBEDDING_MODEL,
        requested_device=settings.EMBEDDING_DEVICE,
        requested_dtype=settings.EMBEDDING_DTYPE,
        configured_batch_size=settings.EMBEDDING_BATCH_SIZE,
        text_only=settings.EMBEDDING_TEXT_ONLY,
        configured_cpu_threads=settings.CPU_NUM_THREADS,
        configured_interop_threads=settings.CPU_NUM_INTEROP_THREADS,
        capabilities=caps,
    )
    cpu_cfg = None
    if runtime.device == "cpu":
        cpu_cfg = configure_cpu_runtime(
            num_threads=runtime.cpu_num_threads,
            num_interop_threads=runtime.cpu_num_interop_threads or 1,
            tokenizers_parallelism=settings.TOKENIZERS_PARALLELISM,
            capabilities=caps,
        )

    logger.info(
        "Runtime ML inicializado | profile=%s device=%s dtype_req=%s dtype_eff=%s "
        "batch_size=%d text_only_req=%s cpu_isa=%s phys_cores=%d ram_avail_gb=%s cpu_cfg=%s",
        runtime.profile.value,
        runtime.device,
        runtime.requested_dtype,
        runtime.effective_dtype_name,
        runtime.batch_size,
        runtime.text_only_requested,
        caps.cpu_isa,
        caps.physical_cores,
        caps.ram_available_gb,
        cpu_cfg,
    )
    if settings.ENABLE_RERANKER and runtime.device == "cpu":
        logger.warning(
            "ENABLE_RERANKER=true em host CPU-only (%s). O Cross-Encoder FlashRank ('%s') "
            "executa via ONNX Runtime CPU e pode degradar significativamente a latência de consulta.",
            runtime.profile.value,
            settings.RERANKER_MODEL,
        )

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
    runtime_summary = _resolve_startup_runtime_summary()
    return {
        "status": "healthy",
        "version": settings.VERSION,
        "llm_model": settings.GEMINI_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_dim": settings.EMBEDDING_DIM,
        **runtime_summary,
        "vector_backend": "pgvector",
        "reranker_enabled": settings.ENABLE_RERANKER,
        "retrieval_mode": get_retrieval_mode(use_hybrid=True),
        "total_documents": total_documents,
        "coverage_by_doc_type": coverage_by_doc_type,
        "langfuse_enabled": is_langfuse_enabled(),
    }
