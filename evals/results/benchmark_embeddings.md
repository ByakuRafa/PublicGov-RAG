# Benchmark de Embeddings e Estratégias de Retrieval — PublicGov-RAG

| Embedding | Modo de Busca | Recall@4 | MRR@4 | Latência Média (ms) | Indexação (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MiniLM-L12-v2 (384d) | `vector_only` | 40.00% | 0.3222 | 40.4 | 9.45 |
| MiniLM-L12-v2 (384d) | `hybrid_rrf` | 86.67% | 0.6056 | 146.1 | 9.45 |
| MiniLM-L12-v2 (384d) | `hybrid_rrf_rerank` | 86.67% | 0.6056 | 151.2 | 9.45 |

## Modelos Pulados
- **EmbeddingGemma-2 (768d)**: `The model 'google/embeddinggemma-2' requires:
- sentence-transformers>=6.1.0, but sentence-transformers==6.0.0 is installed. Older versions ignore the order of multimodal dict inputs and cannot put several images or texts into a single embedding.
Install compatible versions with:
    pip install -U "sentence-transformers>=6.1.0"`
- **EmbeddingGemma-2 (256d MRL)**: `The model 'google/embeddinggemma-2' requires:
- sentence-transformers>=6.1.0, but sentence-transformers==6.0.0 is installed. Older versions ignore the order of multimodal dict inputs and cannot put several images or texts into a single embedding.
Install compatible versions with:
    pip install -U "sentence-transformers>=6.1.0"`
