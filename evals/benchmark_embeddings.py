import argparse
import gc
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.core.hardware import (
    apply_early_process_env,
    collect_runtime_fingerprint,
    configure_cpu_runtime,
    detect_hardware_capabilities,
    resolve_embedding_runtime,
)

# Garante TOKENIZERS_PARALLELISM=false antes de qualquer inicialização de tokenizers/PyTorch
apply_early_process_env(tokenizers_parallelism=settings.TOKENIZERS_PARALLELISM)

import numpy as np
from langchain_core.documents import Document
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import engine
from app.db.vector_store import (
    clear_vector_store_cache,
    get_all_indexed_documents,
    get_vector_store,
    verify_collection_compatibility,
)
from app.services.embedding_factory import (
    get_loaded_embedding_diagnostics,
    sanitize_collection_name,
)
from app.services.retrieval_service import (
    clear_reranker_cache,
    hybrid_retrieve_and_rerank,
    invalidate_bm25_cache,
)

EVALS_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVALS_DIR / "dataset.json"
CORPUS_PATH = EVALS_DIR / "sample_corpus.json"
RESULTS_DIR = EVALS_DIR / "results"


@dataclass
class EmbeddingCandidate:
    label: str
    model_name: str
    embedding_dim: Optional[int]


DEFAULT_CANDIDATES: Dict[str, EmbeddingCandidate] = {
    "minilm": EmbeddingCandidate(
        label="MiniLM-L12-v2 (384d)",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        embedding_dim=None,
    ),
    "gemma-768": EmbeddingCandidate(
        label="EmbeddingGemma-2 (768d)",
        model_name="google/embeddinggemma-2",
        embedding_dim=768,
    ),
    "gemma-256": EmbeddingCandidate(
        label="EmbeddingGemma-2 (256d MRL)",
        model_name="google/embeddinggemma-2",
        embedding_dim=256,
    ),
}

RETRIEVAL_MODES = [
    ("vector_only", False, False),
    ("hybrid_rrf", True, False),
    ("hybrid_rrf_rerank", True, True),
]


def _find_populated_source_collection() -> Optional[tuple[str, int]]:
    """Encontra a maior coleção principal não-vazia (excluindo coleções bench_*) no pgvector."""
    sql = """
        SELECT c.name, COUNT(e.id) AS total
        FROM langchain_pg_collection c
        INNER JOIN langchain_pg_embedding e ON e.collection_id = c.uuid
        WHERE c.name NOT LIKE 'bench_%'
        GROUP BY c.name
        HAVING COUNT(e.id) > 0
        ORDER BY total DESC
        LIMIT 1
    """
    try:
        with engine.connect() as conn:
            row = conn.execute(text(sql)).fetchone()
            if row:
                return str(row[0]), int(row[1])
    except Exception:
        return None
    return None


def _load_corpus(from_db: bool, source_collection: Optional[str] = None) -> List[Document]:
    if from_db:
        docs = get_all_indexed_documents(collection_name=source_collection)
        if not docs and source_collection is None:
            fallback = _find_populated_source_collection()
            if fallback:
                fallback_name, fallback_count = fallback
                expected_name = sanitize_collection_name()
                print(
                    f"ℹ️ Coleção ativa '{expected_name}' vazia; carregando corpus de "
                    f"'{fallback_name}' ({fallback_count} chunks)."
                )
                docs = get_all_indexed_documents(collection_name=fallback_name)
        if not docs:
            target = source_collection or sanitize_collection_name()
            raise RuntimeError(
                f"Nenhum documento encontrado na coleção '{target}' do pgvector para --from-db. "
                "Use --source-collection <nome> ou omita --from-db para usar evals/sample_corpus.json."
            )
        return docs

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Corpus de exemplo não encontrado em {CORPUS_PATH}")

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    return [
        Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
        for item in raw
    ]


def _collection_count(collection_name: str) -> int:
    sql = """
        SELECT COUNT(*)
        FROM langchain_pg_embedding e
        INNER JOIN langchain_pg_collection c ON c.uuid = e.collection_id
        WHERE c.name = :name
    """
    try:
        with engine.connect() as conn:
            return int(conn.execute(text(sql), {"name": collection_name}).scalar() or 0)
    except Exception:
        return 0


def _drop_collection(collection_name: str) -> None:
    sql = "DELETE FROM langchain_pg_collection WHERE name = :name"
    try:
        with engine.begin() as conn:
            conn.execute(text(sql), {"name": collection_name})
    except SQLAlchemyError:
        pass


def _derive_mrl_collection_from_768d(
    source_collection: str,
    target_collection: str,
    target_dim: int,
    expected_count: int,
) -> Optional[int]:
    """Deriva coleção Matryoshka (MRL) fatiando e renormalizando vetores 768d já salvos."""
    if _collection_count(source_collection) < expected_count:
        return None

    try:
        with engine.begin() as conn:
            target_uuid = conn.execute(
                text("SELECT uuid FROM langchain_pg_collection WHERE name = :name"),
                {"name": target_collection},
            ).scalar()
            if not target_uuid:
                return None

            rows = conn.execute(
                text(
                    """
                    SELECT e.embedding::text, e.document, e.cmetadata
                    FROM langchain_pg_embedding e
                    INNER JOIN langchain_pg_collection c ON c.uuid = e.collection_id
                    WHERE c.name = :source_name
                    """
                ),
                {"source_name": source_collection},
            ).fetchall()

            if not rows:
                return None

            payload: List[Dict[str, Any]] = []
            for emb_text, doc_text, cmetadata in rows:
                vec = np.fromstring(emb_text.strip("[]"), sep=",", dtype=np.float64)[:target_dim]
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec = vec / norm
                vec_literal = "[" + ",".join(f"{val:.8f}" for val in vec.tolist()) + "]"
                payload.append(
                    {
                        "id": str(uuid.uuid4()),
                        "collection_id": target_uuid,
                        "embedding": vec_literal,
                        "document": doc_text,
                        "cmetadata": json.dumps(cmetadata or {}, ensure_ascii=False),
                    }
                )

            insert_sql = text(
                """
                INSERT INTO langchain_pg_embedding (id, collection_id, embedding, document, cmetadata)
                VALUES (:id, :collection_id, CAST(:embedding AS vector), :document, CAST(:cmetadata AS jsonb))
                """
            )
            batch_size = 500
            for start in range(0, len(payload), batch_size):
                conn.execute(insert_sql, payload[start : start + batch_size])
            return len(payload)
    except Exception:
        return None


def _compute_recall_and_mrr(
    retrieved_docs: List[Document],
    expected_source: str,
) -> tuple[float, float]:
    seen_sources: List[str] = []
    for doc in retrieved_docs:
        src = doc.metadata.get("source_file", "")
        if src and src not in seen_sources:
            seen_sources.append(src)

    if expected_source not in seen_sources:
        return 0.0, 0.0

    rank = seen_sources.index(expected_source) + 1
    return 1.0, 1.0 / rank


def render_benchmark_markdown(payload: Dict[str, Any]) -> str:
    """Renderiza relatório Markdown reproduzível com Runtime Fingerprint e alertas de comparação."""
    fp = payload.get("runtime_fingerprint") or {}
    hw = fp.get("hardware") or {}
    summary_rows = payload.get("results") or []
    skipped = payload.get("skipped") or []
    skipped_modes = payload.get("skipped_modes") or []

    gpu_desc = (
        f"{hw.get('cuda_device_name')} (cc={hw.get('cuda_compute_capability')}, native_bf16={hw.get('cuda_native_bf16')})"
        if hw.get("cuda_available")
        else ("Apple Silicon MPS" if hw.get("mps_available") else "Nenhum (CPU-only)")
    )
    ram_desc = (
        f"{hw.get('ram_total_gb')} GiB total ({hw.get('ram_available_gb')} GiB disponível)"
        if hw.get("ram_total_gb") is not None
        else "N/A"
    )

    md_lines = [
        "# Benchmark de Embeddings e Estratégias de Retrieval — PublicGov-RAG\n",
        "## Ambiente de Execução (Runtime Fingerprint)",
        f"- **Data (UTC):** `{fp.get('captured_at_utc', 'N/A')}`",
        f"- **Perfil de Hardware:** `{fp.get('hardware_profile', 'N/A')}` (`device={fp.get('device', 'N/A')}`, `dtype_req={fp.get('requested_dtype', 'N/A')}`, `dtype_eff={fp.get('effective_dtype', 'N/A')}`)",
        f"- **SO / Arquitetura:** `{hw.get('os_name', 'N/A')} {hw.get('os_release', '')} ({hw.get('arch', 'N/A')})`",
        f"- **CPU:** `{hw.get('cpu_model', 'N/A')}` | Núcleos: `{hw.get('physical_cores', 'N/A')} físicos / {hw.get('logical_cores', 'N/A')} lógicos` | ISA: `{hw.get('cpu_isa', 'N/A')}` | `cpu_native_bf16={hw.get('cpu_native_bf16', False)}`",
        f"- **Acelerador GPU/MPS:** `{gpu_desc}`",
        f"- **RAM:** `{ram_desc}`",
        f"- **Stack ML:** `torch={hw.get('torch_version', 'N/A')}`, `transformers={hw.get('transformers_version', 'N/A')}`, `sentence-transformers={hw.get('sentence_transformers_version', 'N/A')}`",
        f"- **Runtime CPU / Batch:** `batch_size={fp.get('batch_size', 'adaptativo')}`, `cpu_num_threads={fp.get('cpu_num_threads', 'N/A')}`, `tokenizers_parallelism={fp.get('tokenizers_parallelism', 'unset')}`",
        "",
        "> **Nota de Comparabilidade:** Latências (`ms`) e tempos de indexação (`s`) dependem diretamente do perfil de hardware, `dtype` e estado de cache da coleção (`index_cached`). Não compare latências entre hosts distintos (ex.: Apple M1 Pro MPS vs. CPU AVX2).",
        "",
        "| Embedding | Modo de Busca | Device / Dtype | Text-Only | Batch | Recall@4 | MRR@4 | Latência Média (ms) | Indexação (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        dev_dtype = f"`{r.get('device', 'N/A')}/{r.get('effective_dtype', 'N/A')}`"
        text_only_str = "sim" if r.get("text_only_effective") else "não"
        idx_str = f"{r['index_time_s']} (cache)" if r.get("index_cached") else str(r["index_time_s"])
        md_lines.append(
            f"| {r['embedding']} | `{r['mode']}` | {dev_dtype} | {text_only_str} | "
            f"{r.get('batch_size', '-')} | {r['recall_at_4']:.2%} | "
            f"{r['mrr_at_4']:.4f} | {r['avg_latency_ms']} | {idx_str} |"
        )

    if skipped_modes:
        md_lines.append("\n## Modos Pulados")
        for sm in skipped_modes:
            md_lines.append(f"- **{sm['embedding']}** (`{sm['mode']}`): `{sm['reason']}`")

    if skipped:
        md_lines.append("\n## Modelos Pulados")
        for s in skipped:
            md_lines.append(f"- **{s['embedding']}**: `{s['reason']}`")

    return "\n".join(md_lines) + "\n"


def run_benchmark(
    selected_keys: List[str],
    from_db: bool = False,
    reindex: bool = False,
    source_collection: Optional[str] = None,
    device: Optional[str] = None,
    dtype: Optional[str] = None,
    batch_size: Optional[int] = None,
    include_reranker: bool = False,
    output_suffix: Optional[str] = None,
) -> Dict[str, Any]:
    caps = detect_hardware_capabilities()
    first_model = DEFAULT_CANDIDATES[selected_keys[0]].model_name if selected_keys else settings.EMBEDDING_MODEL
    base_runtime = resolve_embedding_runtime(
        model_name=first_model,
        requested_device=device if device is not None else settings.EMBEDDING_DEVICE,
        requested_dtype=dtype if dtype is not None else settings.EMBEDDING_DTYPE,
        configured_batch_size=batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE,
        text_only=settings.EMBEDDING_TEXT_ONLY,
        configured_cpu_threads=settings.CPU_NUM_THREADS,
        configured_interop_threads=settings.CPU_NUM_INTEROP_THREADS,
        capabilities=caps,
    )
    if base_runtime.device == "cpu":
        configure_cpu_runtime(
            num_threads=base_runtime.cpu_num_threads,
            num_interop_threads=base_runtime.cpu_num_interop_threads or 1,
            tokenizers_parallelism=settings.TOKENIZERS_PARALLELISM,
            capabilities=caps,
        )

    runtime_fingerprint = collect_runtime_fingerprint(
        runtime=base_runtime,
        capabilities=caps,
    )

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset_items = [item for item in json.load(f) if item.get("in_scope") and item.get("expected_source")]

    corpus = _load_corpus(from_db=from_db, source_collection=source_collection)
    reranker_active_in_bench = bool(include_reranker or settings.ENABLE_RERANKER)
    print(
        f"Hardware: {base_runtime.profile.value} | device={base_runtime.device} | "
        f"dtype={base_runtime.effective_dtype_name} | CPU ISA={caps.cpu_isa} | "
        f"RAM avail={caps.ram_available_gb} GiB"
    )
    print(
        f"Corpus carregado: {len(corpus)} chunks | Perguntas in-scope: {len(dataset_items)} | "
        f"Reranker ativo no benchmark: {reranker_active_in_bench}"
    )

    summary_rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    skipped_modes: List[Dict[str, str]] = []
    candidate_fingerprints: Dict[str, Dict[str, Any]] = {}

    for key in selected_keys:
        candidate = DEFAULT_CANDIDATES[key]
        collection_name = f"bench_{sanitize_collection_name(candidate.model_name, candidate.embedding_dim)}"
        print(f"\n>>> Testando {candidate.label} (coleção: {collection_name})")

        vector_store = None
        try:
            if reindex:
                _drop_collection(collection_name)

            existing_count = _collection_count(collection_name)
            index_time_s = 0.0
            index_cached = existing_count > 0

            if index_cached:
                verify_collection_compatibility(
                    collection_name=collection_name,
                    expected_dim=candidate.embedding_dim or 384,
                )

            vector_store = get_vector_store(
                embedding_model=candidate.model_name,
                embedding_dim=candidate.embedding_dim,
                collection_name=collection_name,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
            )

            cand_diag = get_loaded_embedding_diagnostics() or {}
            candidate_fingerprints[key] = cand_diag

            if existing_count == 0:
                t0 = time.perf_counter()
                derived_count = None
                if (
                    "embeddinggemma-2" in candidate.model_name.lower()
                    and candidate.embedding_dim is not None
                    and candidate.embedding_dim < 768
                ):
                    parent_collection = f"bench_{sanitize_collection_name(candidate.model_name, 768)}"
                    derived_count = _derive_mrl_collection_from_768d(
                        source_collection=parent_collection,
                        target_collection=collection_name,
                        target_dim=candidate.embedding_dim,
                        expected_count=len(corpus),
                    )

                if derived_count:
                    index_time_s = round(time.perf_counter() - t0, 2)
                    print(
                        f"    Derivados {derived_count} vetores {candidate.embedding_dim}d MRL "
                        f"a partir de '{parent_collection}' em {index_time_s}s."
                    )
                else:
                    vector_store.add_documents(corpus)
                    index_time_s = round(time.perf_counter() - t0, 2)
                    print(f"    Indexados {len(corpus)} chunks em {index_time_s}s.")
            else:
                print(f"    Coleção já possui {existing_count} chunks indexados (use --reindex para recriar).")

            invalidate_bm25_cache()

            # Warmup não medido para evitar viés de cold-start na primeira modalidade
            if dataset_items:
                vector_store.similarity_search(dataset_items[0]["question"], k=1)

            for mode_name, use_hybrid, use_reranker in RETRIEVAL_MODES:
                if use_reranker and not reranker_active_in_bench:
                    reason = "ENABLE_RERANKER=false e --include-reranker não informado"
                    skipped_modes.append(
                        {
                            "embedding": candidate.label,
                            "mode": mode_name,
                            "reason": reason,
                        }
                    )
                    print(f"    [{mode_name:17s}] PULADO ({reason})")
                    continue

                recalls: List[float] = []
                mrrs: List[float] = []
                latencies_ms: List[float] = []

                for item in dataset_items:
                    t_q = time.perf_counter()
                    docs = hybrid_retrieve_and_rerank(
                        query=item["question"],
                        top_k=10,
                        top_n=4,
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        force_reranker=bool(use_reranker and include_reranker),
                        embedding_model=candidate.model_name,
                        embedding_dim=candidate.embedding_dim,
                        collection_name=collection_name,
                        corpus_override=corpus if use_hybrid else None,
                        device=device,
                        dtype=dtype,
                        batch_size=batch_size,
                    )
                    latencies_ms.append((time.perf_counter() - t_q) * 1000.0)
                    rec, mrr = _compute_recall_and_mrr(docs, item["expected_source"])
                    recalls.append(rec)
                    mrrs.append(mrr)

                row = {
                    "embedding": candidate.label,
                    "model_id": candidate.model_name,
                    "dim": candidate.embedding_dim or 384,
                    "mode": mode_name,
                    "device": cand_diag.get("device", base_runtime.device),
                    "requested_dtype": cand_diag.get("requested_dtype", base_runtime.requested_dtype),
                    "effective_dtype": cand_diag.get("effective_dtype", base_runtime.effective_dtype_name),
                    "actual_param_dtype": cand_diag.get("actual_param_dtype"),
                    "batch_size": cand_diag.get("batch_size", base_runtime.batch_size),
                    "text_only_requested": cand_diag.get("text_only_requested", False),
                    "text_only_effective": cand_diag.get("text_only_effective", True),
                    "recall_at_4": round(sum(recalls) / len(recalls), 4),
                    "mrr_at_4": round(sum(mrrs) / len(mrrs), 4),
                    "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 1),
                    "index_time_s": index_time_s,
                    "index_cached": index_cached,
                }
                summary_rows.append(row)
                print(
                    f"    [{mode_name:17s}] Recall@4={row['recall_at_4']:.2%} | "
                    f"MRR@4={row['mrr_at_4']:.4f} | Latência={row['avg_latency_ms']}ms"
                )
        except Exception as exc:
            msg = str(exc)
            print(f"    [PULADO] Falha ao carregar/executar {candidate.label}: {msg}")
            skipped.append({"embedding": candidate.label, "reason": msg})
        finally:
            # Remove referência local ANTES de limpar caches para evitar dois modelos simultâneos na RAM
            vector_store = None
            invalidate_bm25_cache()
            clear_reranker_cache()
            clear_vector_store_cache()
            gc.collect()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = f"_{output_suffix.strip('_')}" if output_suffix else ""
    json_out = RESULTS_DIR / f"benchmark_embeddings{suffix}.json"
    md_out = RESULTS_DIR / f"benchmark_embeddings{suffix}.md"

    payload = {
        "runtime_fingerprint": runtime_fingerprint,
        "candidate_fingerprints": candidate_fingerprints,
        "results": summary_rows,
        "skipped_modes": skipped_modes,
        "skipped": skipped,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(md_out, "w", encoding="utf-8") as f:
        f.write(render_benchmark_markdown(payload))

    print(f"\nRelatórios salvos em:\n- {json_out}\n- {md_out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark comparativo entre MiniLM e EmbeddingGemma 2 (Full e Matryoshka) no pgvector."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(DEFAULT_CANDIDATES.keys()),
        default=list(DEFAULT_CANDIDATES.keys()),
        help="Modelos a incluir no benchmark.",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Lê chunks da coleção ativa do pgvector em vez de evals/sample_corpus.json.",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Recria as coleções de benchmark no pgvector antes de testar.",
    )
    parser.add_argument(
        "--source-collection",
        default=None,
        help="Nome explícito da coleção pgvector de origem ao usar --from-db.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override de EMBEDDING_DEVICE para este benchmark (auto|cuda|mps|cpu).",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Override de EMBEDDING_DTYPE para este benchmark (auto|float32|bfloat16|float16).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override explícito de batch_size para este benchmark.",
    )
    parser.add_argument(
        "--include-reranker",
        action="store_true",
        help="Habilita explicitamente o modo hybrid_rrf_rerank mesmo com ENABLE_RERANKER=false.",
    )
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="Sufixo opcional para os arquivos de saída (ex.: cpu_avx2 -> benchmark_embeddings_cpu_avx2.md).",
    )
    args = parser.parse_args()
    run_benchmark(
        selected_keys=args.models,
        from_db=args.from_db,
        reindex=args.reindex,
        source_collection=args.source_collection,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        include_reranker=args.include_reranker,
        output_suffix=args.output_suffix,
    )


if __name__ == "__main__":
    main()
