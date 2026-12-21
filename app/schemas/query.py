from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator

from app.core.constants import DOC_TYPES, DOC_TYPE_ALIASES


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        description="Pergunta do cidadão ou servidor público sobre a legislação e matérias da Câmara.",
        examples=["que informações relacionadas ao Dagberto Reis você tem?"],
    )
    doc_type_filter: Optional[str] = Field(
        default=None,
        description=(
            "Filtro opcional por tipo de documento legislativo. Categorias oficiais: "
            + ", ".join(DOC_TYPES)
        ),
        json_schema_extra={
            "examples": [None, "Projeto_de_Lei", "Pauta_Sessao", "Mocao"],
        },
    )

    @field_validator("doc_type_filter", mode="before")
    @classmethod
    def sanitize_doc_type_filter(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, str):
            v_clean = v.strip()
            # Swagger UI / OpenAPI frequentemente envia "string" como placeholder padrão
            if not v_clean or v_clean.lower() in ("string", "null", "none"):
                return None
            if v_clean in DOC_TYPE_ALIASES:
                return DOC_TYPE_ALIASES[v_clean]
            return v_clean
        return v


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    tools_used: List[str] = Field(default_factory=list)
    latency_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Termos ou pergunta para busca híbrida direta no acervo.")
    doc_type: Optional[str] = Field(
        default=None,
        description="Filtro único por doc_type (aceita aliases como Pauta_Legislativa -> Pauta_Sessao).",
    )
    doc_type_filter: Optional[str] = Field(
        default=None,
        description="Alias retrocompatível para doc_type.",
    )
    doc_types: Optional[List[str]] = Field(
        default=None,
        description="Lista opcional de doc_types permitidos.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Quantidade máxima de trechos retornados.")

    @field_validator("doc_type", "doc_type_filter", mode="before")
    @classmethod
    def sanitize_search_doc_type(cls, v: Optional[str]) -> Optional[str]:
        return QueryRequest.sanitize_doc_type_filter(v)

    @field_validator("doc_types", mode="before")
    @classmethod
    def sanitize_search_doc_types(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if not v:
            return None
        cleaned: List[str] = []
        for item in v:
            sanitized = QueryRequest.sanitize_doc_type_filter(item) if isinstance(item, str) else None
            if sanitized and sanitized not in cleaned:
                cleaned.append(sanitized)
        return cleaned or None

    def resolve_doc_type_filters(self) -> Tuple[Optional[str], Optional[List[str]]]:
        """Resolve doc_type, doc_type_filter e doc_types em (single_filter, multi_filter)."""
        merged: List[str] = []
        for candidate in (self.doc_type, self.doc_type_filter, *(self.doc_types or [])):
            if candidate and candidate not in merged:
                merged.append(candidate)
        if not merged:
            return None, None
        if len(merged) == 1:
            return merged[0], None
        return None, merged


class SearchChunkResult(BaseModel):
    chunk_id: str
    content: str
    score: float
    doc_type: str
    source_file: str
    page: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    retrieval_mode: str
    latency_ms: float
    total_hits: int
    total_results: int
    results: List[SearchChunkResult] = Field(default_factory=list)
