---
doc_id: rag-retrieval
title: RAG 检索与 Rerank 方案
source: rag_retrieval.md
---

# RAG 检索与 Rerank 方案

生产 RAG 系统通常不只依赖一次向量检索。向量检索适合召回语义相关内容，BM25 关键词检索适合召回产品名、错误码、制度编号、函数名等精确词。

两路召回后，可以使用 Reciprocal Rank Fusion 合并候选，再使用 cross-encoder reranker 对问题和候选片段逐对打分。Rerank 的目标是把最能回答问题的片段排到上下文前面。

最后进入大模型上下文前，可以使用 MMR 去重，避免多个高度相似的片段占满上下文窗口。
