import shutil
from pathlib import Path

from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage

from config.settings import STORAGE_DIR
from src.document_loader import load_documents


def index_exists() -> bool:
    """
    判断本地索引是否存在。
    """
    if not STORAGE_DIR.exists():
        return False

    return any(STORAGE_DIR.iterdir())


def build_index() -> VectorStoreIndex:
    """
    读取文档，构建 VectorStoreIndex，并持久化到本地。
    """
    documents = load_documents()

    index = VectorStoreIndex.from_documents(
        documents,
        show_progress=True,
    )

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))

    return index


def load_index() -> VectorStoreIndex:
    """
    从 storage/vector_index 加载已有索引。
    """
    if not index_exists():
        raise FileNotFoundError(
            "没有找到本地索引。请先构建索引。"
        )

    storage_context = StorageContext.from_defaults(
        persist_dir=str(STORAGE_DIR)
    )

    index = load_index_from_storage(storage_context)

    return index


def clear_index() -> None:
    """
    清空本地索引。
    """
    if STORAGE_DIR.exists():
        shutil.rmtree(STORAGE_DIR)

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)