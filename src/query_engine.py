from typing import Any, Dict

from config.settings import DEFAULT_TOP_K
from src.source_formatter import format_source_nodes


def ask_question(
    index: Any,
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """
    对已有索引提问，并返回答案和来源。
    """
    question = question.strip()

    if not question:
        raise ValueError("问题不能为空。")

    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        response_mode="compact",
    )

    response = query_engine.query(question)

    answer = str(response)
    sources = format_source_nodes(response.source_nodes)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }