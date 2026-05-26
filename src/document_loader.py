from pathlib import Path
from typing import List

from llama_index.core import Document, SimpleDirectoryReader

from config.settings import DATA_RAW_DIR, SUPPORTED_EXTENSIONS


def list_raw_files() -> List[Path]:
    """
    列出 data/raw 目录下所有支持的文档。
    """
    if not DATA_RAW_DIR.exists():
        return []

    files = []
    for path in DATA_RAW_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)

    return files


def load_documents() -> List[Document]:
    """
    从 data/raw 读取本地文档。
    支持 txt / md / pdf。
    """
    files = list_raw_files()

    if not files:
        raise FileNotFoundError(
            f"没有在 {DATA_RAW_DIR} 找到可读取文档。"
            f"请放入 .txt / .md / .pdf 文件。"
        )

    reader = SimpleDirectoryReader(
        input_dir=str(DATA_RAW_DIR),
        recursive=True,
        required_exts=SUPPORTED_EXTENSIONS,
        filename_as_id=True,
    )

    documents = reader.load_data()

    if not documents:
        raise ValueError("文档读取失败：没有成功解析出任何内容。")

    return documents