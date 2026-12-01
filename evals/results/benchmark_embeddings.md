# Benchmark de Embeddings e Estratégias de Retrieval — PublicGov-RAG

| Embedding | Modo de Busca | Recall@4 | MRR@4 | Latência Média (ms) | Indexação (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MiniLM-L12-v2 (384d) | `vector_only` | 40.00% | 0.3222 | 2497.8 | 19.05 |
| MiniLM-L12-v2 (384d) | `hybrid_rrf` | 86.67% | 0.6056 | 309.0 | 19.05 |
| MiniLM-L12-v2 (384d) | `hybrid_rrf_rerank` | 60.00% | 0.3944 | 1355.8 | 19.05 |
| EmbeddingGemma-2 (768d) | `vector_only` | 73.33% | 0.6667 | 190.5 | 0.0 |
| EmbeddingGemma-2 (768d) | `hybrid_rrf` | 93.33% | 0.7889 | 216.1 | 0.0 |
| EmbeddingGemma-2 (768d) | `hybrid_rrf_rerank` | 73.33% | 0.6167 | 13407.6 | 0.0 |
| EmbeddingGemma-2 (256d MRL) | `vector_only` | 60.00% | 0.5167 | 255.1 | 3.02 |
| EmbeddingGemma-2 (256d MRL) | `hybrid_rrf` | 80.00% | 0.7000 | 203.3 | 3.02 |
| EmbeddingGemma-2 (256d MRL) | `hybrid_rrf_rerank` | 66.67% | 0.5333 | 1130.5 | 3.02 |
