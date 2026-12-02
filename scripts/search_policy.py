"""通过命令行查询本地政策向量，展示候选片段和来源。"""

import argparse
import json
from pathlib import Path

from scope_rag.generation.evidence import assemble_evidence
from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.search import VectorSearch


# 功能：读取问题和明确的范围条件，调用本地检索器并输出候选证据。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seller-type", choices=["self_operated", "third_party"])
    parser.add_argument("--category")
    parser.add_argument("--evidence", action="store_true", help="展开并核对证据，展示引用编号")
    args = parser.parse_args()
    filters = {}
    if args.seller_type:
        filters["seller_type"] = args.seller_type
    if args.category:
        filters["product_category"] = args.category
    try:
        search = VectorSearch(args.index_dir, BgeEncoder(args.model_dir))
        result = search.search(args.question, top_k=args.top_k, filters=filters)
        if args.evidence:
            result = assemble_evidence(result, search.chunks, Path(__file__).resolve().parents[1])
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        # 命令行只显示关键内容，完整元数据仍由检索模块返回。
        result["hits"] = [
            {
                key: hit[key]
                for key in ("row", "score", "chunk_id", "section", "text", "scope", "source_url")
            }
            for hit in result["hits"]
        ]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"检索失败：{exc}\n")


if __name__ == "__main__":
    main()
