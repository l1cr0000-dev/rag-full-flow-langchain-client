from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings


settings = get_settings()
api_session = requests.Session()
api_session.trust_env = False


st.set_page_config(page_title="RAG 全流程实现 LangChain 客户端", layout="wide")
st.title("RAG 全流程实现 LangChain 客户端")
st.caption("文档解析 -> 切块 -> 向量入库 -> 混合召回 -> Rerank -> 多轮问答 -> 评测")

api_base_url = st.sidebar.text_input("API Base URL", settings.api_base_url)
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []


def post_json(path: str, payload: dict) -> dict:
    response = api_session.post(f"{api_base_url}{path}", json=payload, timeout=600)
    response.raise_for_status()
    return response.json()


tab_index, tab_chat, tab_search, tab_eval = st.tabs(["文档索引", "多轮问答", "检索调试", "评测"])

with tab_index:
    st.subheader("上传并索引文档")
    uploaded_files = st.file_uploader(
        "支持 .txt / .md / .pdf / .docx",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if st.button("开始索引", type="primary", disabled=not uploaded_files):
        files = [("files", (file.name, file.getvalue(), file.type or "application/octet-stream")) for file in uploaded_files]
        with st.spinner("正在解析、切块、向量化并写入 Weaviate..."):
            response = api_session.post(f"{api_base_url}/api/documents/index", files=files, timeout=1200)
        if response.ok:
            st.success("索引完成")
            st.json(response.json())
        else:
            st.error(response.text)

with tab_chat:
    st.subheader("多轮 RAG 问答")
    top_k = st.slider("最终上下文 top_k", 1, 10, settings.top_k)
    candidate_k = st.slider("召回候选 candidate_k", 5, 50, settings.candidate_k)
    question = st.chat_input("输入问题")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("citations"):
                st.caption("引用来源")
                st.json(message["citations"])
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("检索、rerank 并生成答案..."):
                try:
                    data = post_json(
                        "/api/chat",
                        {
                            "session_id": st.session_state.session_id,
                            "question": question,
                            "top_k": top_k,
                            "candidate_k": candidate_k,
                        },
                    )
                    st.write(data["answer"])
                    st.caption("引用来源")
                    st.json(data["citations"])
                    with st.expander("查看 rerank 后片段"):
                        st.json(data["retrieved_chunks"])
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": data["answer"],
                            "citations": data["citations"],
                        }
                    )
                except Exception as exc:
                    st.error(str(exc))

with tab_search:
    st.subheader("检索调试")
    query = st.text_input("检索问题", key="debug_query")
    debug_top_k = st.slider("debug top_k", 1, 10, settings.top_k)
    debug_candidate_k = st.slider("debug candidate_k", 5, 50, settings.candidate_k)
    if st.button("运行检索调试", disabled=not query):
        with st.spinner("正在召回并 rerank..."):
            try:
                data = post_json(
                    "/api/retrieval/search",
                    {"query": query, "top_k": debug_top_k, "candidate_k": debug_candidate_k},
                )
                left, right = st.columns(2)
                with left:
                    st.markdown("#### Coarse candidates")
                    st.json(data["coarse_candidates"])
                with right:
                    st.markdown("#### Reranked selected")
                    st.json(data["selected"])
                with st.expander("完整 rerank 排序"):
                    st.json(data["reranked_candidates"])
            except Exception as exc:
                st.error(str(exc))

with tab_eval:
    st.subheader("运行评测集")
    eval_upload = st.file_uploader("上传 JSONL 评测集", type=["jsonl"], key="eval_upload")
    generate_answers = st.checkbox("生成答案并估算幻觉/质量", value=True)
    if st.button("开始评测", disabled=not eval_upload):
        questions = [json.loads(line) for line in eval_upload.getvalue().decode("utf-8").splitlines() if line.strip()]
        with st.spinner("正在运行评测..."):
            try:
                report = post_json(
                    "/api/evaluations/run",
                    {
                        "questions": questions,
                        "top_k": settings.top_k,
                        "generate_answers": generate_answers,
                    },
                )
                metrics = {key: value for key, value in report.items() if key != "rows"}
                st.json(metrics)
                st.dataframe(report["rows"], use_container_width=True)
            except Exception as exc:
                st.error(str(exc))
