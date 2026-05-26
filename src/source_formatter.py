from typing import Any, Dict, List


def shorten_text(text: str, max_length: int = 500) -> str:
    """
    截断过长的来源片段，避免 UI 太乱。
    """
    if not text:
        return ""

    text = text.replace("\n", " ").strip()

    if len(text) <= max_length:
        return text

    return text[:max_length] + "..."


def format_source_nodes(source_nodes: List[Any]) -> List[Dict[str, Any]]:
    """
    把 LlamaIndex 返回的 source_nodes 整理成适合 UI 展示的结构。
    """
    results = []

    for i, source_node in enumerate(source_nodes, start=1):
        node = source_node.node

        metadata = node.metadata or {}

        file_name = (
            metadata.get("file_name")
            or metadata.get("filename")
            or metadata.get("file_path")
            or "未知文件"
        )

        file_path = metadata.get("file_path", "")

        text = node.get_content(metadata_mode="none")

        score = source_node.score
        if score is None:
            score = 0.0

        results.append(
            {
                "rank": i,
                "file_name": str(file_name),
                "file_path": str(file_path),
                "score": round(float(score), 4),
                "text": shorten_text(text),
            }
        )

    return results