# LocalDoc RAG Assistant

基于 DeepSeek + LlamaIndex + HuggingFace Embedding 的本地文档知识库问答系统。

## 1. 项目简介

LocalDoc RAG Assistant 是一个面向本地文档的 RAG 知识库问答系统。系统支持读取 TXT、Markdown、PDF 文档，构建向量索引，并通过 DeepSeek 生成基于文档上下文的回答。

项目重点不是简单调用大模型，而是实现完整的 RAG Pipeline，包括文档读取、文本切分、向量索引、索引持久化、语义检索、来源引用和评估问题集。

## 2. 功能特性

- 本地文档读取：支持 txt / md / pdf
- 向量索引构建：基于 LlamaIndex VectorStoreIndex
- 本地索引持久化：避免每次重复 embedding
- DeepSeek 问答生成：基于检索上下文回答问题
- HuggingFace 本地 Embedding：使用 BGE 中文向量模型
- 来源引用展示：显示来源文件、相关片段和相似度分数
- Streamlit Web UI：提供可交互网页界面
- Evaluation：支持固定问题集批量测试

## 3. 技术栈

- Python
- LlamaIndex
- DeepSeek API
- HuggingFace Embedding
- Streamlit
- python-dotenv

## 4. 项目结构

```text
localdoc-rag-assistant/
├─ app.py
├─ config/
├─ src/
├─ data/raw/
├─ storage/vector_index/
├─ eval/
├─ docs/
└─ assets/