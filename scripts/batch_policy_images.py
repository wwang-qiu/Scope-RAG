"""批量识别政策图片，保留待审核状态，不更新知识块或索引。"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault(
    "PADDLE_PDX_CACHE_HOME", r"C:\Users\Public\ScopeRAGModels\PP-StructureV3-runtime-cache"
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(r"C:\Users\Public\ScopeRAGModels\PP-StructureV3")
SOURCES = {
    "jd_third_party_seven_days",
    "jd_mobile_digital_self",
    "jd_computer_self",
    "jd_home_self",
    "jd_third_party_process",
    "jd_aftersale_application",
    "jd_third_party_30day_warranty",
    "jd_refund_after_cancel_return",
    "jd_refund_timing",
}


# 功能：保存当前批次进展，单张失败不阻断其余资料。
def save_report(rows):
    report = {
        "stage": "machine_image_candidates",
        "used_for_retrieval": False,
        "summary": {
            state: sum(r["status"] == state for r in rows) for state in {r["status"] for r in rows}
        },
        "images": rows,
        "note": "表格合并关系、流程箭头、截图示例和政策范围仍需审核；未整合正文或入库。",
    }
    (ROOT / "evaluation/reports/remaining-images-recognition.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# 功能：加载一次本地模型，去重识别图片，按来源保存候选结果并保护已校订内容。
def main():
    from paddleocr import PPStructureV3

    inventory = json.loads(
        (ROOT / "evaluation/reports/image-inventory-v1.json").read_text(encoding="utf-8")
    )
    entries = [i for i in inventory["images"] if i["source_id"] in SOURCES]
    if len(sys.argv) > 1:
        entries = [i for i in entries if i["sha256"] == sys.argv[1]][:1]
    models = {
        "layout_detection": "PP-DocLayout_plus-L",
        "region_detection": "PP-DocBlockLayout",
        "doc_orientation_classify": "PP-LCNet_x1_0_doc_ori",
        "doc_unwarping": "UVDoc",
        "text_detection": "PP-OCRv5_server_det",
        "textline_orientation": "PP-LCNet_x1_0_textline_ori",
        "text_recognition": "PP-OCRv5_server_rec",
        "table_classification": "PP-LCNet_x1_0_table_cls",
        "wired_table_structure_recognition": "SLANeXt_wired",
        "wireless_table_structure_recognition": "SLANet_plus",
        "wired_table_cells_detection": "RT-DETR-L_wired_table_cell_det",
        "wireless_table_cells_detection": "RT-DETR-L_wireless_table_cell_det",
        "table_orientation_classify": "PP-LCNet_x1_0_doc_ori",
    }
    pipeline = PPStructureV3(
        **{key + "_model_dir": str(MODELS / name) for key, name in models.items()},
        device="cpu",
        cpu_threads=1 if os.environ.get("SCOPE_IMAGE_RETRY") else 4,
        text_recognition_batch_size=1,
        textline_orientation_batch_size=1,
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_formula_recognition=False,
        use_chart_recognition=False,
        use_seal_recognition=False,
    )
    rows, cache = [], {}
    for entry in entries:
        source = ROOT / entry["local_path"]
        base = ROOT / "data/processed" / entry["source_id"] / source.parents[1].name
        output = base / "parse_v2/images" / f"image_{entry['image_number']:02d}"
        row = {
            "source_id": entry["source_id"],
            "image_number": entry["image_number"],
            "classification": entry["classification"],
            "source": entry["local_path"],
            "sha256": entry["sha256"],
            "output_directory": output.relative_to(ROOT).as_posix(),
        }
        print("START " + entry["source_id"] + " " + str(entry["image_number"]), flush=True)
        if os.environ.get("SCOPE_IMAGE_RETRY") and output.is_dir():
            status_file = output / "recognition.json"
            if status_file.exists():
                previous = json.loads(status_file.read_text(encoding="utf-8"))
                if previous.get("status") == "failed" and list(output.iterdir()) == [status_file]:
                    if not output.resolve().is_relative_to((ROOT / "data/processed").resolve()):
                        raise ValueError("重试目录超出处理结果范围")
                    status_file.unlink()
                    output.rmdir()
        started = time.monotonic()
        try:
            if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError("原图哈希不符")
            if entry["source_id"] == "jd_third_party_seven_days" and entry["image_number"] == 1:
                reviewed = base / "slanext_wired_20261122T064625Z"
                run = json.loads((reviewed / "run.json").read_text(encoding="utf-8"))
                if run["review_status"] != "human_corrected_assistant_checked":
                    raise ValueError("已有校订结果状态不符")
                row["status"] = "reviewed_result_preserved"
                row["output_directory"] = reviewed.relative_to(ROOT).as_posix()
            elif (output / "recognition.json").exists():
                prior = json.loads((output / "recognition.json").read_text(encoding="utf-8"))
                if (
                    prior["sha256"] != entry["sha256"]
                    or prior["status"] != "machine_candidate_pending_review"
                ):
                    raise ValueError("已有结果不匹配，拒绝覆盖")
                row["status"] = "existing_candidate_preserved"
                cache[entry["sha256"]] = output
            else:
                if output.exists():
                    raise ValueError("存在未完成输出，需检查后再重试")
                if entry["sha256"] in cache:
                    shutil.copytree(cache[entry["sha256"]], output)
                    row["reused_from"] = cache[entry["sha256"]].relative_to(ROOT).as_posix()
                else:
                    output.mkdir(parents=True)
                    for result in pipeline.predict(
                        str(source),
                        use_e2e_wired_table_rec_model=not bool(os.environ.get("SCOPE_IMAGE_RETRY")),
                    ):
                        result.save_to_json(str(output))
                        result.save_to_markdown(str(output))
                    if not list(output.glob("*_res.json")):
                        raise ValueError("模型未返回结果")
                    cache[entry["sha256"]] = output
                row["status"] = "machine_candidate_pending_review"
                row["used_for_retrieval"] = False
                row["model"] = "PP-StructureV3 local CPU"
                row["flow_edges_verified"] = False
                (output / "recognition.json").write_text(
                    json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
        except Exception as error:
            row["status"] = "failed"
            row["error"] = str(error)
        row["elapsed_seconds"] = round(time.monotonic() - started, 2)
        rows.append(row)
        save_report(rows)
        print("DONE " + json.dumps(row, ensure_ascii=False), flush=True)


# 功能：每张图片在独立进程运行，捕获底层崩溃并按哈希复用成功结果。
def supervise():
    inventory = json.loads(
        (ROOT / "evaluation/reports/image-inventory-v1.json").read_text(encoding="utf-8")
    )
    entries = [i for i in inventory["images"] if i["source_id"] in SOURCES]
    rows, cache = [], {}
    for entry in entries:
        source = ROOT / entry["local_path"]
        base = ROOT / "data/processed" / entry["source_id"] / source.parents[1].name
        output = base / "parse_v2/images" / f"image_{entry['image_number']:02d}"
        row = {
            "source_id": entry["source_id"],
            "image_number": entry["image_number"],
            "sha256": entry["sha256"],
            "source": entry["local_path"],
            "classification": entry["classification"],
            "used_for_retrieval": False,
            "output_directory": output.relative_to(ROOT).as_posix(),
        }
        if entry["sha256"] in cache:
            if not output.exists():
                shutil.copytree(cache[entry["sha256"]], output)
            row["status"] = "machine_candidate_pending_review"
            row["reused_from"] = cache[entry["sha256"]].relative_to(ROOT).as_posix()
            (output / "recognition.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            # 上轮底层退出只留下空目录时，允许直接重试；绝不覆盖已有文件。
            if output.is_dir() and not any(output.iterdir()):
                output.rmdir()
            print("WORKER " + entry["source_id"] + " " + str(entry["image_number"]), flush=True)
            try:
                process = subprocess.run(
                    [sys.executable, "-B", __file__, entry["sha256"]],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=600,
                )
                if process.returncode != 0:
                    raise RuntimeError(
                        "worker_exit=" + str(process.returncode) + " " + process.stderr[-1500:]
                    )
                report = json.loads(
                    (ROOT / "evaluation/reports/remaining-images-recognition.json").read_text(
                        encoding="utf-8"
                    )
                )
                row.update(report["images"][0])
                if row["status"] == "machine_candidate_pending_review":
                    cache[entry["sha256"]] = output
            except Exception as error:
                row["status"] = "failed"
                row["error"] = str(error)
        rows.append(row)
        save_report(rows)
        print("RESULT " + json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        supervise()
