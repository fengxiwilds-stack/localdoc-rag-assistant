import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import (
    configure_llamaindex,
    DATA_RAW_DIR,
    STORAGE_DIR,
    DEEPSEEK_MODEL,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEFAULT_TOP_K,
)
from src.document_loader import list_raw_files
from src.index_manager import build_index, load_index, clear_index, index_exists
from src.query_engine import ask_question
from src.evaluator import run_evaluation


st.set_page_config(
    page_title="LocalDoc RAG Assistant",
    page_icon="📚",
    layout="wide",
)


def init_session_state():
    if "index" not in st.session_state:
        st.session_state.index = None


def sidebar_config():
    st.sidebar.header("参数配置")

    deepseek_model = st.sidebar.text_input(
        "DeepSeek 模型",
        value=DEEPSEEK_MODEL,
    )

    embed_model = st.sidebar.text_input(
        "Embedding 模型",
        value=EMBED_MODEL,
    )

    chunk_size = st.sidebar.number_input(
        "Chunk Size",
        min_value=128,
        max_value=2048,
        value=CHUNK_SIZE,
        step=64,
    )

    chunk_overlap = st.sidebar.number_input(
        "Chunk Overlap",
        min_value=0,
        max_value=512,
        value=CHUNK_OVERLAP,
        step=16,
    )

    top_k = st.sidebar.number_input(
        "Top K",
        min_value=1,
        max_value=10,
        value=DEFAULT_TOP_K,
        step=1,
    )

    return {
        "deepseek_model": deepseek_model,
        "embed_model": embed_model,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "top_k": int(top_k),
    }


def configure_from_ui(config):
    configure_llamaindex(
        deepseek_model=config["deepseek_model"],
        embed_model_name=config["embed_model"],
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
    )


def show_project_status(config):
    st.subheader("项目状态")

    files = list_raw_files()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("文档数量", len(files))
    col2.metric("索引状态", "已存在" if index_exists() else "不存在")
    col3.metric("Top K", config["top_k"])
    col4.metric("Chunk Size", config["chunk_size"])

    with st.expander("查看当前文档"):
        if files:
            for file in files:
                st.write(f"- {file.name}")
        else:
            st.warning("data/raw 目录下还没有 txt / md / pdf 文档。")

    with st.expander("当前路径"):
        st.write(f"文档目录：{DATA_RAW_DIR}")
        st.write(f"索引目录：{STORAGE_DIR}")


def show_index_manager(config):
    st.subheader("索引管理")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("构建 / 重建索引", use_container_width=True):
            try:
                configure_from_ui(config)
                with st.spinner("正在构建索引，请稍等..."):
                    st.session_state.index = build_index()
                st.success("索引构建完成。")
            except Exception as e:
                st.error(f"构建索引失败：{e}")

    with col2:
        if st.button("加载已有索引", use_container_width=True):
            try:
                configure_from_ui(config)
                st.session_state.index = load_index()
                st.success("索引加载完成。")
            except Exception as e:
                st.error(f"加载索引失败：{e}")

    with col3:
        if st.button("清空索引", use_container_width=True):
            try:
                clear_index()
                st.session_state.index = None
                st.success("索引已清空。")
            except Exception as e:
                st.error(f"清空索引失败：{e}")


def show_qa_area(config):
    st.subheader("RAG 问答")

    question = st.text_area(
        "请输入你的问题",
        placeholder="例如：RAG 包含哪些阶段？",
        height=100,
    )

    if st.button("提问", type="primary"):
        if not question.strip():
            st.warning("请先输入问题。")
            return

        try:
            configure_from_ui(config)

            if st.session_state.index is None:
                if index_exists():
                    st.session_state.index = load_index()
                else:
                    st.warning("还没有索引，请先构建索引。")
                    return

            with st.spinner("正在检索并生成回答..."):
                result = ask_question(
                    st.session_state.index,
                    question,
                    top_k=config["top_k"],
                )

            st.markdown("### 回答")
            st.write(result["answer"])

            st.markdown("### 来源引用")
            if result["sources"]:
                for source in result["sources"]:
                    with st.expander(
                        f"来源 {source['rank']} | {source['file_name']} | score={source['score']}"
                    ):
                        st.write(source["text"])
                        if source["file_path"]:
                            st.caption(source["file_path"])
            else:
                st.info("没有返回来源片段。")

        except Exception as e:
            st.error(f"问答失败：{e}")


def show_evaluation_area(config):
    st.subheader("评估测试")

    st.write(
        "评估会读取 eval/questions.json 中的问题，批量运行问答，并保存到 eval/eval_results.json。"
    )

    if st.button("运行评估问题集"):
        try:
            configure_from_ui(config)

            if st.session_state.index is None:
                if index_exists():
                    st.session_state.index = load_index()
                else:
                    st.warning("还没有索引，请先构建索引。")
                    return

            with st.spinner("正在运行评估..."):
                results = run_evaluation(
                    st.session_state.index,
                    top_k=config["top_k"],
                )

            st.success("评估完成。")

            rows = []
            for item in results:
                rows.append(
                    {
                        "question": item["question"],
                        "answer": item["answer"],
                        "source_count": len(item["sources"]),
                        "keyword_hit": item["keyword_hit"],
                    }
                )

            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)

            with st.expander("查看完整评估 JSON"):
                st.json(results)

        except Exception as e:
            st.error(f"评估失败：{e}")


def main():
    init_session_state()

    st.title("📚 LocalDoc RAG Assistant")
    st.caption("基于 DeepSeek + LlamaIndex + HuggingFace Embedding 的本地文档知识库问答系统")

    config = sidebar_config()

    show_project_status(config)

    st.divider()

    show_index_manager(config)

    st.divider()

    show_qa_area(config)

    st.divider()

    show_evaluation_area(config)


if __name__ == "__main__":
    main()