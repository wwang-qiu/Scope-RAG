"""识别第一张第三方七天规则表格；上传已登记原图，不保存密钥。"""

import getpass
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from scope_rag.ingestion.vision_table import recognize_table


# 功能：核对样本原图哈希，隐藏读取密钥，运行识别并保存待核候选。
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    try:
        inventory = json.loads(
            (root / "evaluation/reports/image-inventory-v1.json").read_text(encoding="utf-8")
        )
        image = next(
            item
            for item in inventory["images"]
            if item["source_id"] == "jd_third_party_seven_days" and item["image_number"] == 1
        )
        path = (root / image["local_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("图片路径越界")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != image["sha256"]:
            raise ValueError("原图已变化，停止识别")
        key = os.getenv("ZHIPU_API_KEY", "").strip()
        if not key:
            key = getpass.getpass("请输入智谱API Key（输入不显示）：")
        result = recognize_table(data, key)
        now = datetime.now(UTC)
        output = (
            root
            / "data/processed"
            / image["source_id"]
            / path.parent.parent.name
            / ("image_sample_" + now.strftime("%Y%m%dT%H%M%S%fZ"))
        )
        output.mkdir(parents=True, exist_ok=False)
        result.update(
            {
                "image_path": image["local_path"],
                "image_sha256": image["sha256"],
                "source_url": image["source_page_url"],
                "recognized_at": now.isoformat(),
                "used_for_retrieval": False,
            }
        )
        (output / "recognition.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (output / "preview.md").write_text(
            result["table"]["markdown"] + "\n\n待对照原图核对；未入库。\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {
                    "output": str(output),
                    "model": result["model"],
                    "rows_including_header": result["table"]["row_count"],
                    "columns": result["table"]["column_count"],
                    "uncertainties": result["model_output"]["uncertainties"],
                    "review_status": result["review_status"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    except (OSError, ValueError, KeyError, StopIteration, EOFError, KeyboardInterrupt) as exc:
        raise SystemExit(f"图片识别未完成：{exc}") from None


if __name__ == "__main__":
    main()
