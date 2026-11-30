# Benchmark de Embeddings e Estratégias de Retrieval — PublicGov-RAG

| Embedding | Modo de Busca | Recall@4 | MRR@4 | Latência Média (ms) | Indexação (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MiniLM-L12-v2 (384d) | `vector_only` | 40.00% | 0.3222 | 35.5 | 8.01 |
| MiniLM-L12-v2 (384d) | `hybrid_rrf` | 86.67% | 0.6056 | 147.4 | 8.01 |
| MiniLM-L12-v2 (384d) | `hybrid_rrf_rerank` | 60.00% | 0.3944 | 915.0 | 8.01 |

## Modelos Pulados
- **EmbeddingGemma-2 (768d)**: `EmbeddingGemma2VideoProcessor requires the Torchvision library but it was not found in your environment. Check out the instructions on the
installation page: https://pytorch.org/get-started/locally/ and follow the ones that match your environment.
Please note that you may need to restart your runtime after installation.

To install the required dependencies, run:
pip install -U "sentence-transformers[image]"`
- **EmbeddingGemma-2 (256d MRL)**: `EmbeddingGemma2VideoProcessor requires the Torchvision library but it was not found in your environment. Check out the instructions on the
installation page: https://pytorch.org/get-started/locally/ and follow the ones that match your environment.
Please note that you may need to restart your runtime after installation.

To install the required dependencies, run:
pip install -U "sentence-transformers[image]"`
