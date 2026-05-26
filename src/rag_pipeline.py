from config.settings import configure_llamaindex
from src.index_manager import build_index, load_index, index_exists
from src.query_engine import ask_question


def main():
    """
    命令行版本，用来先验证核心 RAG 是否跑通。
    """
    print("正在配置 LlamaIndex...")
    configure_llamaindex()

    if index_exists():
        print("检测到已有索引，正在加载...")
        index = load_index()
    else:
        print("没有检测到索引，开始构建新索引...")
        index = build_index()
        print("索引构建完成。")

    print("\nLocalDoc RAG Assistant 已启动。")
    print("输入问题后回车。输入 exit 退出。\n")

    while True:
        question = input("请输入问题：").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("已退出。")
            break

        if not question:
            continue

        result = ask_question(index, question)

        print("\n回答：")
        print(result["answer"])

        print("\n来源：")
        for source in result["sources"]:
            print("-" * 60)
            print(f"Rank: {source['rank']}")
            print(f"File: {source['file_name']}")
            print(f"Score: {source['score']}")
            print(f"Text: {source['text']}")

        print("\n")


if __name__ == "__main__":
    main()