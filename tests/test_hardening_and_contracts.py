import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from langchain_core.documents import Document
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.v1.query import search_chunks
from app.core.config import Settings, settings
from app.core.constants import DOC_TYPES
from app.db.models import Base, DocumentModel
from app.main import health_check
from app.schemas.query import SearchRequest
from app.services.agent_service import AGENT_PROMPT_V1, AGENT_PROMPT_V2
from app.services.embedding_factory import (
    FALLBACK_OPEN_EMBEDDING_MODEL,
    is_gated_embedding_model,
    sanitize_collection_name,
    validate_embedding_config,
)
from app.services.retrieval_service import (
    get_retrieval_mode,
    rerank_documents,
)
from batch_upload import descobrir_arquivos_para_upload, resolve_default_api_url
from sapl_downloader import (
    LookupCatalog,
    SaplClient,
    classify_materia,
    classify_norma,
    collect_materias,
    collect_normas,
    collect_sessoes,
)


class RerankerAndEmbeddingHardeningTests(unittest.TestCase):
    def test_enable_reranker_defaults_to_false(self):
        # Ignora .env local para verificar o default explícito da classe Settings
        with patch.dict(os.environ, {}, clear=True):
            fresh_settings = Settings(_env_file=None)
        self.assertFalse(fresh_settings.ENABLE_RERANKER)

    def test_rerank_documents_skips_flashrank_when_disabled(self):
        docs = [
            Document(page_content="Trecho A", metadata={"source_file": "a.pdf", "rrf_score": 0.03}),
            Document(page_content="Trecho B", metadata={"source_file": "b.pdf", "rrf_score": 0.02}),
        ]
        with patch.object(settings, "ENABLE_RERANKER", False), patch(
            "app.services.retrieval_service._get_reranker"
        ) as mock_get_reranker:
            out = rerank_documents("consulta teste", docs, top_n=1)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].page_content, "Trecho A")
            mock_get_reranker.assert_not_called()
            self.assertEqual(get_retrieval_mode(), "hybrid_rrf")

    def test_rerank_documents_lazy_loads_when_enabled(self):
        docs = [
            Document(page_content="Trecho A", metadata={"source_file": "a.pdf"}),
            Document(page_content="Trecho B", metadata={"source_file": "b.pdf"}),
        ]
        fake_ranker = MagicMock()
        fake_ranker.rerank.return_value = [
            {"id": 1, "text": "Trecho B", "meta": {"source_file": "b.pdf"}, "score": 0.9123456},
        ]
        fake_flashrank = MagicMock()
        fake_flashrank.RerankRequest.side_effect = lambda query, passages: {"query": query, "passages": passages}

        with patch.object(settings, "ENABLE_RERANKER", True), patch.dict(
            sys.modules, {"flashrank": fake_flashrank}
        ), patch("app.services.retrieval_service._get_reranker", return_value=fake_ranker) as mock_get:
            out = rerank_documents("consulta teste", docs, top_n=1)
            mock_get.assert_called_once_with(settings.RERANKER_MODEL)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].metadata["source_file"], "b.pdf")
            self.assertEqual(out[0].metadata["rerank_score"], 0.912346)
            self.assertEqual(get_retrieval_mode(), "hybrid_rrf_rerank")

    def test_gated_embedding_validation_warns_or_raises_without_hf_token(self):
        self.assertTrue(is_gated_embedding_model("google/embeddinggemma-2"))
        self.assertFalse(is_gated_embedding_model(FALLBACK_OPEN_EMBEDDING_MODEL))

        with patch.object(settings, "HF_TOKEN", ""), patch.dict(
            os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}, clear=False
        ):
            msg = validate_embedding_config(model_name="google/embeddinggemma-2", hf_token="")
            self.assertIsNotNone(msg)
            self.assertIn("HF_TOKEN", msg)
            self.assertIn(FALLBACK_OPEN_EMBEDDING_MODEL, msg)

            with self.assertRaises(RuntimeError) as ctx:
                validate_embedding_config(
                    model_name="google/embeddinggemma-2",
                    hf_token="",
                    raise_on_missing_token=True,
                )
            self.assertIn("HF_TOKEN", str(ctx.exception))

        ok_msg = validate_embedding_config(model_name="google/embeddinggemma-2", hf_token="hf_valid_token")
        self.assertIsNone(ok_msg)

    def test_sanitize_collection_name_isolates_minilm_and_embeddinggemma(self):
        with patch.object(settings, "EMBEDDING_DIM", None):
            c_minilm = sanitize_collection_name(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                embedding_dim=None,
            )
            c_gemma_full = sanitize_collection_name("google/embeddinggemma-2", embedding_dim=None)
            c_gemma_768 = sanitize_collection_name("google/embeddinggemma-2", embedding_dim=768)
            c_gemma_256 = sanitize_collection_name("google/embeddinggemma-2", embedding_dim=256)

        collections = {c_minilm, c_gemma_full, c_gemma_768, c_gemma_256}
        self.assertEqual(len(collections), 4)
        self.assertEqual(c_minilm, "publicgov_paraphrase_multilingual_minilm_l12_v2")
        self.assertEqual(c_gemma_full, "publicgov_embeddinggemma_2")
        self.assertEqual(c_gemma_768, "publicgov_embeddinggemma_2_d768")
        self.assertEqual(c_gemma_256, "publicgov_embeddinggemma_2_d256")


class MissingSaplDocTypesTests(unittest.TestCase):
    def setUp(self):
        self.catalog = LookupCatalog(
            tipos_materia={
                19: {"id": 19, "sigla": "OF", "descricao": "Ofícios"},
                36: {"id": 36, "sigla": "OfCam", "descricao": "Ofício Câmara"},
                24: {"id": 24, "sigla": "RELME", "descricao": "Resolução de Mesa"},
                4: {"id": 4, "sigla": "MSG", "descricao": "Mensagem"},
            },
            tipos_documento_acessorio={},
            tipos_norma={
                1: {"id": 1, "sigla": "LEI", "descricao": "Lei"},
                2: {"id": 2, "sigla": "LC", "descricao": "Lei Complementar"},
                6: {"id": 6, "sigla": "ELO", "descricao": "Emenda a Lei Orgânica"},
            },
            tipos_sessao={1: {"id": 1, "nome": "Ordinária"}},
        )

    def test_sample_sapl_payloads_map_to_missing_doc_types(self):
        client = SaplClient("https://sapl.santanadolivramento.rs.leg.br", delay_seconds=0)

        sessao_rows = [
            {
                "id": 1269,
                "numero": 45,
                "data_inicio": "2025-05-12",
                "upload_pauta": None,
                "upload_ata": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/sessaoplenaria/1269/ata/ata_dia_12.pdf",
                "data_ultima_atualizacao": "2025-05-13T10:00:00-03:00",
            },
            {
                "id": 1232,
                "numero": 8,
                "data_inicio": "2025-02-05",
                "upload_pauta": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/sessaoplenaria/1232/pauta/537.pdf",
                "upload_ata": None,
                "data_ultima_atualizacao": "2025-02-05T09:00:00-03:00",
            },
        ]
        norma_rows = [
            {
                "id": 10119,
                "tipo": 1,
                "numero": "8507",
                "ano": 2025,
                "data": "2025-12-19",
                "data_vigencia": None,
                "ementa": "Estima a Receita e Fixa a Despesa do Município para 2026.",
                "texto_integral": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/normajuridica/2025/10119/lei_8507.pdf",
                "data_ultima_atualizacao": "2026-02-13T11:50:29-03:00",
                "materia": 35001,
            },
            {
                "id": 10010,
                "tipo": 6,
                "numero": "42",
                "ano": 2025,
                "ementa": "Altera dispositivo da Lei Orgânica Municipal.",
                "texto_integral": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/normajuridica/2025/10010/elo_42.pdf",
                "data_ultima_atualizacao": "2025-09-01T10:00:00-03:00",
            },
        ]
        materia_rows = [
            {
                "id": 36001,
                "tipo": 19,
                "numero": 10,
                "ano": 2026,
                "texto_original": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/materialegislativa/2026/36001/of_10.pdf",
                "data_ultima_atualizacao": "2026-02-01T10:00:00-03:00",
            },
            {
                "id": 36002,
                "tipo": 36,
                "numero": 11,
                "ano": 2026,
                "texto_original": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/materialegislativa/2026/36002/ofcam_11.pdf",
                "data_ultima_atualizacao": "2026-02-02T10:00:00-03:00",
            },
            {
                "id": 36003,
                "tipo": 24,
                "numero": 3,
                "ano": 2025,
                "texto_original": "http://sapl.santanadolivramento.rs.leg.br/media/sapl/public/materialegislativa/2025/36003/relme_3.pdf",
                "data_ultima_atualizacao": "2025-06-01T10:00:00-03:00",
            },
        ]

        with patch.object(client, "iter_paginated", return_value=iter(sessao_rows)):
            sessao_tasks = collect_sessoes(client, ano=2025, since=None, max_pages=1)
        self.assertEqual({t.doc_type for t in sessao_tasks}, {"Ata_Sessao", "Pauta_Sessao"})
        ata_task = [t for t in sessao_tasks if t.doc_type == "Ata_Sessao"][0]
        self.assertTrue(ata_task.file_url.startswith("https://"))
        self.assertEqual(ata_task.updated_at, "2025-05-13T10:00:00-03:00")

        with patch.object(client, "iter_paginated", return_value=iter(norma_rows)):
            norma_tasks = collect_normas(client, self.catalog, ano=2025, since=None, max_pages=1)
        self.assertEqual([t.doc_type for t in norma_tasks], ["Lei_Municipal", "Regimento_e_LOM"])
        self.assertEqual(norma_tasks[0].metadata["data"], "2025-12-19")
        self.assertEqual(classify_norma({"tipo": 6, "ementa": ""}, self.catalog), "Regimento_e_LOM")

        unmapped = {}
        with patch.object(client, "iter_paginated", return_value=iter(materia_rows)):
            materia_tasks = collect_materias(client, self.catalog, ano=2026, since=None, max_pages=1, unmapped_counter=unmapped)
        self.assertEqual(
            [t.doc_type for t in materia_tasks],
            ["Materia_Legislativa", "Materia_Legislativa", "Lei_Municipal"],
        )
        self.assertEqual(unmapped, {})
        self.assertEqual(classify_materia(24, self.catalog), "Lei_Municipal")
        self.assertEqual(classify_materia(19, self.catalog), "Materia_Legislativa")

    def test_batch_upload_discovers_all_three_missing_categories_and_resolves_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for category, fname in (
                ("Ata_Sessao", "ATA_SESSAO_1269_N45_2025-05-12.pdf"),
                ("Lei_Municipal", "LEI_8507_2025_id10119.pdf"),
                ("Materia_Legislativa", "OF_10_2026_id36001.pdf"),
            ):
                (root / category).mkdir(parents=True, exist_ok=True)
                (root / category / fname).write_bytes(b"%PDF-1.4\n%test")

            discovered = descobrir_arquivos_para_upload(root, "Pauta_Sessao")
            found_map = {dt: p.name for p, dt in discovered}
            self.assertEqual(found_map["Ata_Sessao"], "ATA_SESSAO_1269_N45_2025-05-12.pdf")
            self.assertEqual(found_map["Lei_Municipal"], "LEI_8507_2025_id10119.pdf")
            self.assertEqual(found_map["Materia_Legislativa"], "OF_10_2026_id36001.pdf")

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_default_api_url(), "http://127.0.0.1:8001/api/v1/documents/upload")
        with patch.dict(os.environ, {"API_PORT": "8099"}, clear=True):
            self.assertEqual(resolve_default_api_url(), "http://127.0.0.1:8099/api/v1/documents/upload")
        with patch.dict(
            os.environ,
            {"API_PORT": "8099", "API_URL": "http://127.0.0.1:9000/api/v1/documents/upload"},
            clear=True,
        ):
            self.assertEqual(resolve_default_api_url(), "http://127.0.0.1:9000/api/v1/documents/upload")


class ExternalConsumerContractsTests(unittest.TestCase):
    def test_search_request_resolves_doc_type_and_aliases(self):
        req_single = SearchRequest(query="orçamento", doc_type="Pauta_Legislativa")
        self.assertEqual(req_single.resolve_doc_type_filters(), ("Pauta_Sessao", None))

        req_legacy = SearchRequest(query="orçamento", doc_type_filter="Lei_Municipal")
        self.assertEqual(req_legacy.resolve_doc_type_filters(), ("Lei_Municipal", None))

        req_multi = SearchRequest(
            query="orçamento",
            doc_type="Lei_Municipal",
            doc_types=["Pauta_Legislativa", "Ata_Sessao", "string"],
        )
        self.assertEqual(
            req_multi.resolve_doc_type_filters(),
            (None, ["Lei_Municipal", "Pauta_Sessao", "Ata_Sessao"]),
        )

    def test_search_chunks_returns_deterministic_non_null_contract(self):
        mock_docs = [
            Document(
                page_content="Art. 1º Fica aberto crédito especial de R$ 700.000,00.",
                metadata={
                    "source_file": "LEI_8506_2025_id10118.pdf",
                    "doc_type": "Lei_Municipal",
                    "page": None,
                    "rrf_score": 0.032787,
                    "status": "vigente",
                    "data": "2025-12-18",
                },
            )
        ]

        req = SearchRequest(query="crédito especial", doc_types=["Lei_Municipal", "Projeto_de_Lei"], top_k=5)
        with patch.object(settings, "ENABLE_RERANKER", False), patch(
            "app.api.v1.query.hybrid_retrieve_and_rerank",
            return_value=mock_docs,
        ) as mock_retrieve:
            res1 = search_chunks(req)
            res2 = search_chunks(req)

        mock_retrieve.assert_called_with(
            query="crédito especial",
            doc_type_filter=None,
            doc_types=["Lei_Municipal", "Projeto_de_Lei"],
            top_n=5,
        )
        self.assertEqual(res1.retrieval_mode, "hybrid_rrf")
        self.assertGreaterEqual(res1.latency_ms, 0.0)
        self.assertEqual(res1.total_hits, 1)
        self.assertEqual(res1.total_results, 1)

        hit1 = res1.results[0]
        hit2 = res2.results[0]
        self.assertEqual(hit1.chunk_id, hit2.chunk_id)
        self.assertTrue(len(hit1.chunk_id) >= 16)
        self.assertEqual(hit1.page, 0)
        self.assertAlmostEqual(hit1.score, 0.032787, places=6)
        self.assertEqual(hit1.doc_type, "Lei_Municipal")
        self.assertEqual(hit1.source_file, "LEI_8506_2025_id10118.pdf")
        self.assertEqual(hit1.metadata["status"], "vigente")
        self.assertEqual(hit1.metadata["data"], "2025-12-18")

    def test_health_endpoint_exposes_retrieval_mode_and_full_doc_type_coverage(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(bind=engine)
        db = SessionLocal()
        try:
            db.add(DocumentModel(filename="lei_1.pdf", doc_type="Lei_Municipal", chunks_count=10))
            db.add(DocumentModel(filename="ata_1.pdf", doc_type="Ata_Sessao", chunks_count=4))
            db.add(DocumentModel(filename="pauta_1.pdf", doc_type="Pauta_Legislativa", chunks_count=3))
            db.commit()

            with patch.object(settings, "ENABLE_RERANKER", False):
                payload = health_check(db=db)

            self.assertEqual(payload["status"], "healthy")
            self.assertFalse(payload["reranker_enabled"])
            self.assertEqual(payload["retrieval_mode"], "hybrid_rrf")
            self.assertEqual(payload["total_documents"], 3)
            coverage = payload["coverage_by_doc_type"]
            for dt in DOC_TYPES:
                self.assertIn(dt, coverage)
            self.assertEqual(coverage["Lei_Municipal"], 1)
            self.assertEqual(coverage["Ata_Sessao"], 1)
            self.assertEqual(coverage["Pauta_Sessao"], 1)
            self.assertEqual(coverage["Materia_Legislativa"], 0)
        finally:
            db.close()

    def test_agent_prompt_v1_preserved_and_v2_direct_answer_rules_present(self):
        self.assertIn("Oráculo PublicGov", AGENT_PROMPT_V1)
        self.assertNotIn("Fonte: <arquivo>.pdf", AGENT_PROMPT_V1)
        self.assertIn("primeira frase", AGENT_PROMPT_V2.lower())
        self.assertIn("Fonte: <arquivo>.pdf", AGENT_PROMPT_V2)
        self.assertIn("NÃO inclua `Fonte:`", AGENT_PROMPT_V2)


if __name__ == "__main__":
    unittest.main()
