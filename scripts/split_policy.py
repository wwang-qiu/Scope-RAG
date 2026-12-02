"""对已核对的汽车政策正文切分，使用真实BGE tokenizer计数。"""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from scope_rag.ingestion.chunking import build_chunks


# 功能：校验输入文件与核对记录，使用本地tokenizer构建片段并保存隔离结果。
def split(parse_path: Path, tokenizer_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads(parse_path.read_text(encoding="utf-8"))
    review = json.loads((parse_path.parent / "review.json").read_text(encoding="utf-8"))
    raw = (root / metadata["body_path"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != metadata["body_sha256"] or digest != review["body_sha256"]:
        raise ValueError("正文与解析或核对记录的哈希不一致")
    if not review["result"].startswith("text_consistency_passed"):
        raise ValueError("正文一致性检查未通过")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    result = build_chunks(
        raw.decode("utf-8"),
        metadata,
        lambda text: len(tokenizer.encode(text, add_special_tokens=True).ids),
    )
    result["tokenizer_sha256"] = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    destination = parse_path.parent / "chunks_v1"
    destination.mkdir(exist_ok=False)
    (destination / "chunks.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                "chunks": len(result["chunks"]),
                "max_tokens": max(c["token_count"] for c in result["chunks"]),
                "excluded": len(result["excluded"]),
            },
            ensure_ascii=False,
        )
    )
    return destination


# 功能：读取正文解析记录和本地分词器路径，运行切分并报告失败原因。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parse", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(split(args.parse.resolve(), args.tokenizer.resolve()))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.exit(1, f"切分失败：{exc}\n")


if __name__ == "__main__":
    main()
