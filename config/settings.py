from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
STORAGE_DIR = BASE_DIR / "storage" / "vector_index"
EVAL_QUESTION_PATH = BASE_DIR / "eval" / "questions.json"
EVAL_RESULT_PATH = BASE_DIR / "eval" / "eval_results.json"

load_dotenv(BASE_DIR / ".env")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "3"))

SUPPORTED_EXTENSIONS = [".txt", ".md", ".pdf"]


def configure_llamaindex(
    deepseek_model: str = DEEPSEEK_MODEL,
    embed_model_name: str = EMBED_MODEL,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
):
    """
    统一配置 LlamaIndex 的 LLM、Embedding 和文本切分器。
    这个函数必须在构建索引、加载索引、查询之前调用。
    """

    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "没有找到 DEEPSEEK_API_KEY。请检查项目根目录下的 .env 文件。"
        )

    from llama_index.core import Settings
    from llama_index.llms.deepseek import DeepSeek
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.core.node_parser import SentenceSplitter

    Settings.llm = DeepSeek(
        model=deepseek_model,
        api_key=DEEPSEEK_API_KEY,
    )

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=embed_model_name,
    )

    Settings.node_parser = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )