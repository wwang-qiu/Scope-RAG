"""下载固定版本官方BGE重排ONNX文件到项目外，核对大小及官方LFS哈希。"""

import argparse
import hashlib
import json
from pathlib import Path

import httpx

REPO = "BAAI/bge-reranker-base"
REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "onnx/model.onnx",
]


# 功能：以固定内存计算文件SHA256，不将整个模型读入内存。
def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


# 功能：从官方固定修订下载所需文件，支持断点续传并保存可核对的本地清单。
def download(destination):
    if destination.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("模型必须存放在项目外")
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        response = client.get(
            f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}",
            params={"blobs": "true"},
        )
        response.raise_for_status()
        info = response.json()
        if info["sha"] != REVISION:
            raise ValueError("官方模型修订不匹配")
        inventory = {item["rfilename"]: item for item in info["siblings"]}
        for name in FILES:
            item = inventory[name]
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            expected = item.get("lfs", {}).get("sha256")
            size = item["size"]
            complete = path.exists() and path.stat().st_size == size
            if complete and expected:
                complete = digest(path) == expected
            if not complete:
                partial = path.with_suffix(path.suffix + ".part")
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > size:
                    raise ValueError("临时下载文件超出官方大小，请检查：" + str(partial))
                url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with client.stream("GET", url, headers=headers) as stream:
                    stream.raise_for_status()
                    if stream.status_code == 206:
                        if not stream.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise ValueError("续传范围不匹配")
                        mode = "ab"
                    else:
                        offset, mode = 0, "wb"
                    print(f"downloading {name}: {offset}/{size}", flush=True)
                    last = offset
                    with partial.open(mode) as handle:
                        for block in stream.iter_bytes(1024 * 1024):
                            handle.write(block)
                            offset += len(block)
                            if offset - last >= 64 * 1024 * 1024:
                                print(f"{name}: {offset}/{size}", flush=True)
                                last = offset
                if partial.stat().st_size != size or (expected and digest(partial) != expected):
                    raise ValueError("下载大小或官方LFS哈希不匹配：" + name)
                partial.replace(path)
            records.append(
                {
                    "path": name,
                    "size": size,
                    "sha256": digest(path),
                    "official_lfs_sha256": expected,
                }
            )
            print("verified " + name, flush=True)
    manifest = {
        "model_id": REPO,
        "revision": REVISION,
        "license": "MIT",
        "source": f"https://huggingface.co/{REPO}/tree/{REVISION}",
        "runtime": "onnxruntime_cpu",
        "max_pair_tokens": 512,
        "score_type": "raw_logit",
        "files": records,
    }
    (destination / "model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("model ready: " + str(destination), flush=True)


# 功能：提供默认项目外模型路径，不自动执行远程模型代码。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx"),
    )
    args = parser.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
