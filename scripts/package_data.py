"""打包当前项目最小数据依赖，不含模型权重、环境文件、密钥或数据库卷。"""

import hashlib
import json
import zipfile
from collections import deque
from pathlib import Path

from scope_rag.retrieval.milvus_store import PolicyBundle


# 功能：收集JSON中明确引用的项目内资料文件，不抓取远程URL或外部模型目录。
def data_references(value):
    if isinstance(value, str):
        candidate = value.replace("\\", "/")
        if candidate.startswith("data/"):
            yield candidate
    elif isinstance(value, dict):
        for child in value.values():
            yield from data_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from data_references(child)


# 功能：校验当前快照并打包最小依赖，内部清单记录每个文件哈希，可在解压后复核。
def main():
    root = Path(__file__).resolve().parents[1]
    bundle = PolicyBundle(root, root / "data/vectors/policies")
    seeds = [
        "data/sources/sources.json",
        "data/processed/materials-manifest.json",
        "data/processed/chunks/manifest.json",
        "data/processed/chunks/chunks.json",
        "data/processed/chunks/parents.json",
        "data/processed/chunks/preview.md",
        "data/vectors/policies/manifest.json",
        "data/vectors/policies/embeddings.npy",
        "data/vectors/policies/chunks.json",
        "data/vectors/policies/parents.json",
        "evaluation/reports/manual-review-confirmation.json",
        "evaluation/reports/policy-scope-and-conflicts.json",
        "evaluation/reports/manual-review-admission.json",
        "evaluation/reports/scope-audit.json",
        "evaluation/reports/repository-unification.json",
        "evaluation/reports/v1-acceptance-first-run.json",
        "evaluation/reports/v1-faithfulness-development-run.json",
    ]
    queue = deque(seeds)
    files = {}
    excluded_references = []
    while queue:
        relative = queue.popleft()
        if relative in files:
            continue
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("数据路径越界")
        removed = "data/processed/jd_computer_self/20261120T122509044579Z/parsed/images/image_01/"
        if relative.startswith(removed):
            excluded_references.append(relative)
            continue
        if not path.is_file():
            raise ValueError("引用的数据文件不存在：" + relative)
        raw = path.read_bytes()
        files[relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        if path.suffix == ".json" and relative.startswith("data/"):
            queue.extend(data_references(json.loads(raw)))
    output = root / "dist/scope-rag-data.zip"
    output.parent.mkdir(exist_ok=True)
    manifest = {
        "schema_version": 1,
        "snapshot_sha256": bundle.digest,
        "collection": bundle.collection,
        "files": files,
        "intentionally_removed_references": sorted(set(excluded_references)),
        "excluded": [
            "model weights",
            "API keys",
            ".env",
            ".venv",
            "node_modules",
            "database volumes",
        ],
        "note": ("本地资料交付包；191个可用块与213个隔离块均保留原准入标记，不代表政策实时有效。"),
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(files):
            info = zipfile.ZipInfo(relative, date_time=(2026, 12, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (root / relative).read_bytes())
        info = zipfile.ZipInfo("data-manifest.json", date_time=(2026, 12, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, json.dumps(manifest, ensure_ascii=False, indent=2).encode())
    with zipfile.ZipFile(output) as archive:
        for name, expected in files.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected["sha256"]:
                raise ValueError("交付包校验失败：" + name)
    print(
        json.dumps(
            {
                "output": str(output),
                "files": len(files),
                "bytes": output.stat().st_size,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
