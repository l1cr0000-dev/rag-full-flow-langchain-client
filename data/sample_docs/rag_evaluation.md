---
doc_id: rag-evaluation
title: RAG 评测指标
source: rag_evaluation.md
---

# RAG 评测指标

RAG 评测可以拆成检索评测和回答评测。检索评测关注相关文档是否被召回，常用指标包括 hit rate、precision、recall 和 MRR。

回答评测关注答案是否忠于上下文、是否引用来源、是否在证据不足时拒答。幻觉率可以先用规则估算，例如检查回答中的关键结论是否被上下文支持，以及是否缺少引用。

Rerank 前后的 hit rate 和 MRR 对比可以帮助判断精排模型是否真的提升了检索质量。
