import json
from datetime import datetime
from typing import Any, Dict, List

from config.settings import EVAL_QUESTION_PATH, EVAL_RESULT_PATH
from src.query_engine import ask_question


def load_eval_questions() -> List[Dict[str, Any]]:
    """
    读取评估问题集。
    """
    if not EVAL_QUESTION_PATH.exists():
        raise FileNotFoundError(
            f"没有找到评估问题文件：{EVAL_QUESTION_PATH}"
        )

    with open(EVAL_QUESTION_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if not isinstance(questions, list):
        raise ValueError("questions.json 必须是一个列表。")

    return questions


def check_keyword_hit(answer: str, expected_keywords: List[str]) -> bool:
    """
    简单检查答案中是否包含预期关键词。
    这不是严格评分，只是辅助评估。
    """
    if not expected_keywords:
        return False

    return any(keyword in answer for keyword in expected_keywords)


def run_evaluation(index: Any, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    批量运行评估问题。
    """
    questions = load_eval_questions()

    results = []

    for item in questions:
        question = item.get("question", "").strip()
        expected_keywords = item.get("expected_keywords", [])

        if not question:
            continue

        result = ask_question(index, question, top_k=top_k)

        keyword_hit = check_keyword_hit(
            result["answer"],
            expected_keywords,
        )

        results.append(
            {
                "question": question,
                "expected_keywords": expected_keywords,
                "answer": result["answer"],
                "sources": result["sources"],
                "keyword_hit": keyword_hit,
            }
        )

    output = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "top_k": top_k,
        "results": results,
    }

    EVAL_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(EVAL_RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return results