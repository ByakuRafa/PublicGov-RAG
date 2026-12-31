from typing import Optional
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "PublicGov-RAG API"
    VERSION: str = "2.0.0"

    # Banco Relacional e Vetorial Unificado (PostgreSQL + pgvector)
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/publicgov"
    UPLOAD_DIR: str = "./storage/uploads"

    # LLM Google Gemini
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    LLM_INPUT_COST_PER_1M_USD: Optional[float] = None
    LLM_OUTPUT_COST_PER_1M_USD: Optional[float] = None

    # Embeddings configuráveis (ex.: MiniLM ou google/embeddinggemma-2)
    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    EMBEDDING_DIM: Optional[int] = None  # Matryoshka para EmbeddingGemma 2: 128, 256, 512, 768
    EMBEDDING_DEVICE: str = "auto"  # auto | cuda | cuda:<idx> | mps | cpu
    EMBEDDING_DTYPE: str = "auto"  # auto | bfloat16 | float16 | float32
    EMBEDDING_BATCH_SIZE: Optional[int] = None  # None = adaptativo por perfil de hardware
    EMBEDDING_TEXT_ONLY: bool = True  # Desabilita torres vision/audio em checkpoints multimodais (ex.: EmbeddingGemma 2)
    EMBEDDING_CACHE_MAXSIZE: int = 1  # 1 evita manter múltiplos modelos grandes simultaneamente em 16 GiB RAM
    HF_TOKEN: str = ""

    # Runtime CPU & Paralelismo
    CPU_NUM_THREADS: Optional[int] = None  # None = heurística conservadora baseada em núcleos físicos
    CPU_NUM_INTEROP_THREADS: int = 1
    TOKENIZERS_PARALLELISM: bool = False

    # Busca Híbrida & Reranking
    RETRIEVAL_TOP_K: int = 10
    RERANK_TOP_N: int = 4
    ENABLE_RERANKER: bool = False
    RERANKER_MODEL: str = "ms-marco-MultiBERT-L-12"

    # Observabilidade Langfuse (via .env)
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    @field_validator("EMBEDDING_DIM", "EMBEDDING_BATCH_SIZE", "CPU_NUM_THREADS", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
