# RAG Full Flow LangChain Client

这是和原 `rag全流程实现-客户端` 区分开的 LangChain 版 RAG 全流程 Web 项目。它用 LangChain/LCEL 编排文档解析、文本切块、向量化、Weaviate 入库、混合检索、rerank、多轮问答、引用来源和评测，不依赖 Jupyter。

## Features

- 支持上传 `.txt`、`.md`、`.pdf`、`.docx` 文档并自动解析。
- 使用 LangChain `Document` 和 `RecursiveCharacterTextSplitter` 切分 chunk，保留 `doc_id`、`source`、`page`、`section`、`chunk_id` 等 metadata。
- 使用实现了 LangChain `Embeddings` 接口的本地 Hugging Face 模型 `BAAI/bge-small-zh-v1.5` 生成 embedding。
- 使用 Weaviate 作为向量数据库，默认 collection 为 `RagFullFlowLangChainChunk`。
- 检索阶段使用向量召回 + BM25 关键词召回，并通过 RRF 合并候选。
- 使用本地 cross-encoder reranker `BAAI/bge-reranker-base` 做精排。
- 使用 MMR 进行上下文去重，避免相似 chunk 占满上下文。
- 使用 LangChain `ChatPromptTemplate` + LCEL chain 调用本地 `Qwen/Qwen2.5-0.5B-Instruct` 生成答案。
- 返回引用来源，模型忘记引用时会自动补充来源列表。
- 支持多轮对话、检索调试面板、JSONL 评测。

## Architecture

```text
Document upload
-> parse txt / md / pdf / docx
-> LangChain Document
-> RecursiveCharacterTextSplitter
-> LangChain Embeddings adapter for BGE
-> Weaviate
-> vector recall + BM25 recall
-> RRF merge
-> BGE reranker
-> MMR selection
-> LCEL prompt chain
-> Qwen answer generation
-> answer + citations + retrieval trace
```

## Project Structure

```text
app/
  api/          FastAPI HTTP API
  client/       Streamlit web client
  cli/          command line indexing and evaluation
  core/         settings and domain models
  services/     loaders, LangChain chunking/embedding/flow, vector store, retrieval, rerank, generation, eval
data/
  sample_docs/  sample knowledge base documents
  eval/         sample JSONL evaluation set
tests/          unit tests
```

## Requirements

- Python 3.9+
- Docker Desktop
- Internet access for first-time Hugging Face model downloads

The first indexing or chat request downloads and caches these models:

- `BAAI/bge-small-zh-v1.5`
- `BAAI/bge-reranker-base`
- `Qwen/Qwen2.5-0.5B-Instruct`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start Weaviate:

```bash
docker compose up -d
curl http://localhost:8080/v1/meta
```

Start the FastAPI backend:

```bash
python -m app.api.main
```

Start the Streamlit client in another terminal:

```bash
source .venv/bin/activate
streamlit run app/client/main.py
```

Open:

```text
http://localhost:8501
```

## Web Usage

The Streamlit UI has four tabs:

- 文档索引：upload and index documents.
- 多轮问答：ask questions against indexed documents.
- 检索调试：inspect coarse candidates, reranked candidates, selected context, and scores.
- 评测：run JSONL evaluation sets.

Recommended smoke-test questions:

```text
向量检索和 BM25 为什么要一起用？
```

```text
RAG 为什么需要 rerank？
```

```text
MMR 在进入大模型上下文前有什么作用？
```

## CLI Usage

Index the bundled sample documents:

```bash
python -m app.cli.index data/sample_docs
```

Run retrieval-only evaluation:

```bash
python -m app.cli.evaluate --file data/eval/sample_eval.jsonl
```

Run full evaluation with answer generation:

```bash
python -m app.cli.evaluate --file data/eval/sample_eval.jsonl --generate-answers
```

## API

Health:

```bash
curl http://127.0.0.1:8000/health
```

Retrieval debug:

```bash
curl -X POST http://127.0.0.1:8000/api/retrieval/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"向量检索和 BM25 为什么要一起用？","top_k":2,"candidate_k":5}'
```

Chat:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"RAG 为什么需要 rerank？","top_k":2,"candidate_k":5}'
```

Evaluation:

```bash
curl -X POST http://127.0.0.1:8000/api/evaluations/run \
  -H 'Content-Type: application/json' \
  -d '{"eval_file":"data/eval/sample_eval.jsonl","top_k":2,"generate_answers":false}'
```

## Evaluation Format

Each line is one JSON object:

```json
{ "query": "RAG 为什么需要 rerank？", "relevant_doc_ids": ["rag-retrieval"] }
```

Reported metrics include:

- `hit_rate`
- `pre_rerank_hit_rate`
- `precision_at_k`
- `recall_at_k`
- `mrr`
- `pre_rerank_mrr`
- `citation_coverage`
- `context_support`
- `hallucination_rate_estimate`
- `answer_quality`

## Testing

```bash
pytest
```

Expected result:

```text
12 passed
```

## Notes

- This project does not create or depend on `.ipynb` notebooks.
- `.env`, `.venv`, uploaded documents, pytest cache, and local model/data artifacts are ignored by git.
- The vector store includes a local cosine fallback for environments where Weaviate named-vector `near_vector` returns empty results despite stored vectors being present. The retrieval trace marks this with `vector_search_fallback`.
