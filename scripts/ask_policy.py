"""从终端运行完整政策问答，不保存API Key。"""

import argparse
import getpass
import json
import os
from pathlib import Path

from scope_rag.generation.client import GlmClient
from scope_rag.pipelines.qa import answer_question
from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.search import VectorSearch


# 功能：读取问题和明确范围，在本机取得密钥并执行完整问答。
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--seller-type", choices=["self_operated", "third_party"])
    parser.add_argument("--category")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx"),
    )
    args = parser.parse_args()
    try:
        key = os.getenv("ZHIPU_API_KEY", "").strip()
        if not key:
            key = getpass.getpass("请输入智谱API Key（输入不显示）：")
        filters = {"platform": "jd"}
        if args.seller_type:
            filters["seller_type"] = args.seller_type
        if args.category:
            filters["product_category"] = args.category
        searcher = VectorSearch(root / "data/indexes/automotive_v1", BgeEncoder(args.model_dir))
        result = answer_question(args.question, filters, searcher, GlmClient(key), root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, EOFError, KeyboardInterrupt) as exc:
        parser.exit(1, f"问答未完成：{exc}\n")


if __name__ == "__main__":
    main()
