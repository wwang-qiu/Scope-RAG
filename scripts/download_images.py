"""下载政策图片；批量模式核验PNG/JPEG，保存原图与来源，不执行OCR。"""

import argparse
import hashlib
import json
import struct
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image


# 功能：核验图片可解码、格式和尺寸，支持PNG与JPEG。
def inspect_image(data: bytes) -> dict:
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            image.load()
            if image.format not in {"PNG", "JPEG"}:
                raise ValueError("不支持的图片格式")
            return {"format": image.format, "width": image.width, "height": image.height}
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏或尺寸异常") from exc


# 功能：从已核对材料清单下载全部图片，复用可信原图，逐张记录状态和哈希。
def download_inventory(inventory_path: Path, output: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    if output.exists():
        raise ValueError("图片盘点报告已存在，请使用新的输出文件")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    results = []
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for source in inventory["sources"]:
            if source["technical_status"] != "passed" or not source["images"]:
                continue
            raw_path = (root / source["raw_path"]).resolve()
            if (
                not raw_path.is_relative_to(root)
                or hashlib.sha256(raw_path.read_bytes()).hexdigest() != source["raw_sha256"]
            ):
                raise ValueError("HTML已变化或路径越界，先重新检查材料")
            folder = raw_path.parent / "assets"
            manifest_path = folder / "images.json"
            manifest = (
                json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists()
                else {"schema_version": 1, "images": []}
            )
            for image in source["images"]:
                item = {
                    "source_id": source["source_id"],
                    "image_number": image["image_number"],
                    "source_page_url": source["url"],
                    "image_url": image["url"],
                    "nearby_text": image["nearby_text"],
                    "classification": "pending_visual_check",
                }
                try:
                    old = next(
                        (
                            entry
                            for entry in manifest["images"]
                            if entry["requested_url"] == image["url"]
                        ),
                        None,
                    )
                    if old:
                        local = (root / old["local_path"]).resolve()
                        if not local.is_relative_to(root):
                            raise ValueError("已有图片路径越界")
                        data = local.read_bytes()
                        if hashlib.sha256(data).hexdigest() != old["sha256"]:
                            raise ValueError("已有图片哈希不符，保留原件并报告失败")
                        info = inspect_image(data)
                        item.update(
                            {
                                **info,
                                "local_path": old["local_path"],
                                "sha256": old["sha256"],
                                "status": "reused",
                            }
                        )
                    else:
                        response = client.get(image["url"])
                        response.raise_for_status()
                        data = response.content
                        info = inspect_image(data)
                        suffix = ".png" if info["format"] == "PNG" else ".jpg"
                        local = folder / f"image_{image['image_number']:02d}{suffix}"
                        folder.mkdir(exist_ok=True)
                        with local.open("xb") as handle:
                            handle.write(data)
                        digest = hashlib.sha256(data).hexdigest()
                        if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
                            raise ValueError("图片保存后哈希不符")
                        entry = {
                            "image_id": image["image_number"],
                            "source_id": source["source_id"],
                            "source_page_url": source["url"],
                            "requested_url": image["url"],
                            "final_url": str(response.url),
                            "fetched_at": datetime.now(UTC).isoformat(),
                            "http_status": response.status_code,
                            "content_type": response.headers.get("content-type"),
                            "local_path": local.relative_to(root).as_posix(),
                            "sha256": digest,
                            "byte_count": len(data),
                            **info,
                            "recognition_status": "not_recognized",
                        }
                        manifest["images"].append(entry)
                        manifest_path.write_text(
                            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        item.update(
                            {
                                **info,
                                "local_path": entry["local_path"],
                                "sha256": digest,
                                "status": "downloaded",
                            }
                        )
                    print(
                        f"{item['status']}：{source['source_id']} 图片{image['image_number']}",
                        flush=True,
                    )
                except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
                    item.update({"status": "failed", "error": str(exc)})
                    print(
                        f"失败：{source['source_id']} 图片{image['image_number']}：{exc}",
                        flush=True,
                    )
                results.append(item)
    valid = [item for item in results if item["status"] != "failed"]
    report = {
        "schema_version": 1,
        "checked_at": datetime.now(UTC).isoformat(),
        "summary": {
            "image_occurrences": len(results),
            "downloaded": sum(item["status"] == "downloaded" for item in results),
            "reused": sum(item["status"] == "reused" for item in results),
            "failed": len(results) - len(valid),
            "unique_file_hashes": len({item["sha256"] for item in valid}),
        },
        "images": results,
        "note": "本轮只下载、核验和盘点，未执行OCR或调用视觉API；已有汽车图转录仍单独保留",
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


# 功能：读取解析记录，下载已登记的PNG图片并记录来源、哈希和尺寸。
def download(parse_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    parsed = json.loads(parse_path.read_text(encoding="utf-8"))
    destination = root / Path(parsed["source_record"]).parent / "assets"
    if destination.exists():
        raise ValueError("assets目录已存在，不覆盖已有原图")
    downloads = []
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for image in parsed["images"]:
            response = client.get(image["url"])
            response.raise_for_status()
            data = response.content
            if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
                raise ValueError("返回内容不是预期的PNG图片，停止保存")
            width, height = struct.unpack(">II", data[16:24])
            if width <= 0 or height <= 0:
                raise ValueError("图片尺寸不合法")
            filename = f"image_{int(image['id']):02d}.png"
            downloads.append(
                (
                    filename,
                    data,
                    {
                        "image_id": image["id"],
                        "source_id": parsed["source_id"],
                        "source_page_url": parsed["url"],
                        "requested_url": image["url"],
                        "final_url": str(response.url),
                        "fetched_at": datetime.now(UTC).isoformat(),
                        "http_status": response.status_code,
                        "content_type": response.headers.get("content-type"),
                        "local_path": (destination / filename).relative_to(root).as_posix(),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "byte_count": len(data),
                        "width": width,
                        "height": height,
                        "recognition_status": "not_recognized",
                    },
                )
            )
    if not downloads:
        raise ValueError("解析记录中没有图片")
    destination.mkdir(parents=True, exist_ok=False)
    for filename, data, record in downloads:
        path = destination / filename
        path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("图片落盘哈希不一致")
    manifest = {
        "schema_version": 1,
        "parse_record": parse_path.relative_to(root).as_posix(),
        "images": [record for _, _, record in downloads],
    }
    (destination / "images.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


# 功能：读取指定解析记录，执行图片下载并报告失败原因。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--parse", type=Path)
    group.add_argument("--inventory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.inventory:
            if args.output is None:
                parser.error("--inventory必须提供--output")
            report = download_inventory(args.inventory.resolve(), args.output.resolve())
            print(json.dumps(report["summary"], ensure_ascii=False))
            if report["summary"]["failed"]:
                parser.exit(1)
        else:
            print(download(args.parse.resolve()))
    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"下载失败：{exc}\n")


if __name__ == "__main__":
    main()
