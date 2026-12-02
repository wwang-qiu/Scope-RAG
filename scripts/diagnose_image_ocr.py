"""单独运行两张失败图的文字检测与识别，不执行表格结构识别。"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(r"C:\Users\Public\ScopeRAGModels\PP-StructureV3")
TARGETS = [("jd_third_party_seven_days", 2), ("jd_refund_timing", 1)]
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(MODELS.parent / "PP-StructureV3-runtime-cache"))


# 功能：只检测文字框，用阶段日志区分模型加载失败与推理失败。
def detect(source, output):
    from paddleocr import TextDetection

    print("BEFORE_DETECTION_MODEL_LOAD", flush=True)
    model = TextDetection(
        model_name="PP-OCRv5_server_det",
        model_dir=str(MODELS / "PP-OCRv5_server_det"),
        device="cpu",
        cpu_threads=1,
        enable_mkldnn=False,
    )
    print("DETECTION_MODEL_LOADED", flush=True)
    for result in model.predict(source):
        result.save_to_json(output)
    print("DETECTION_COMPLETED", flush=True)


# 功能：按已保存的文字框逐个裁剪识别，保留坐标和分数，不推断表格关系。
def recognize_boxes(source, output):
    import cv2
    import numpy as np
    from paddleocr import TextRecognition

    detection_dir = Path(output).parent / "text_detection"
    detection = json.loads(next(detection_dir.glob("*_res.json")).read_text(encoding="utf-8"))
    boxes = detection["dt_polys"]
    image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("原图无法读取")
    height, width = image.shape[:2]
    print("BEFORE_RECOGNITION_MODEL_LOAD", flush=True)
    model = TextRecognition(
        model_name="PP-OCRv5_server_rec",
        model_dir=str(MODELS / "PP-OCRv5_server_rec"),
        device="cpu",
        cpu_threads=1,
        enable_mkldnn=False,
    )
    print("RECOGNITION_MODEL_LOADED", flush=True)
    texts, scores = [], []
    for index, points in enumerate(boxes):
        polygon = np.asarray(points)
        x1, y1 = np.floor(polygon.min(axis=0)).astype(int)
        x2, y2 = np.ceil(polygon.max(axis=0)).astype(int)
        crop = image[max(0, y1) : min(height, y2 + 1), max(0, x1) : min(width, x2 + 1)]
        if not crop.size:
            raise ValueError("无效文字框: " + str(index))
        result = next(iter(model.predict(crop)))
        texts.append(str(result["rec_text"]))
        scores.append(float(result["rec_score"]))
        print("RECOGNIZED_BOX " + str(index + 1) + "/" + str(len(boxes)), flush=True)
    data = {
        "input_path": source,
        "dt_polys": boxes,
        "rec_texts": texts,
        "rec_scores": scores,
        "crop_method": "axis_aligned_box_clipped_to_image",
        "note": "保持检测框顺序；未还原表格阅读顺序或合并关系。",
    }
    (Path(output) / (Path(source).stem + "_res.json")).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (Path(output) / "ocr.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    print("RECOGNITION_COMPLETED", flush=True)


# 功能：单独预测有线表格的结构标记和单元格坐标，不关联OCR文字。
def recognize_structure(source, output):
    from paddleocr import TableStructureRecognition

    print("BEFORE_STRUCTURE_MODEL_LOAD", flush=True)
    model = TableStructureRecognition(
        model_name="SLANeXt_wired",
        model_dir=str(MODELS / "SLANeXt_wired"),
        device="cpu",
        cpu_threads=1,
        enable_mkldnn=False,
    )
    print("STRUCTURE_MODEL_LOADED", flush=True)
    for result in model.predict(source):
        result.save_to_json(output)
    print("STRUCTURE_COMPLETED", flush=True)


# 功能：仅加载文字检测和识别模型，保存文字、坐标和识别分数。
def recognize(source, output):
    from paddleocr import PaddleOCR

    pipeline = PaddleOCR(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="PP-OCRv5_server_rec",
        text_detection_model_dir=str(MODELS / "PP-OCRv5_server_det"),
        text_recognition_model_dir=str(MODELS / "PP-OCRv5_server_rec"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        cpu_threads=1,
        enable_mkldnn=False,
        text_recognition_batch_size=1,
    )
    print("OCR_MODELS_LOADED", flush=True)
    for result in pipeline.predict(source):
        result.save_to_json(output)
    files = list(Path(output).glob("*_res.json"))
    if len(files) != 1:
        raise ValueError("文字识别结果缺失或数量不符")
    data = json.loads(files[0].read_text(encoding="utf-8"))
    texts = data["rec_texts"]
    (Path(output) / "ocr.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    print("TEXT_LINES " + str(len(texts)), flush=True)


# 功能：隔离两张图片的运行，记录文字识别是否成功而非表格是否正确。
def main():
    inventory = json.loads(
        (ROOT / "evaluation/reports/image-inventory-v1.json").read_text(encoding="utf-8")
    )
    detection_only = os.environ.get("SCOPE_OCR_STAGE") == "detection"
    recognition_only = os.environ.get("SCOPE_OCR_STAGE") == "recognition"
    structure_only = os.environ.get("SCOPE_OCR_STAGE") == "structure"
    rows = []
    for sid, number in TARGETS:
        entry = next(
            i for i in inventory["images"] if i["source_id"] == sid and i["image_number"] == number
        )
        source = ROOT / entry["local_path"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == entry["sha256"]
        output = (
            ROOT
            / "data/processed"
            / sid
            / source.parents[1].name
            / "parse_v2/images"
            / f"image_{number:02d}"
            / (
                "table_structure"
                if structure_only
                else "text_detection"
                if detection_only
                else "text_recognition"
                if recognition_only
                else "text_ocr"
            )
        )
        output.mkdir(parents=True, exist_ok=True)
        print("START_TEXT_OCR " + sid, flush=True)
        row = {
            "source_id": sid,
            "image_number": number,
            "sha256": entry["sha256"],
            "output_directory": output.relative_to(ROOT).as_posix(),
            "used_for_retrieval": False,
            "table_structure_verified": False,
        }
        try:
            process = subprocess.run(
                [sys.executable, "-B", __file__, str(source), str(output)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=600,
            )
            if process.returncode:
                raise RuntimeError(
                    "exit="
                    + str(process.returncode)
                    + " stdout="
                    + process.stdout[-700:]
                    + " stderr="
                    + process.stderr[-1200:]
                )
            data = json.loads(next(output.glob("*_res.json")).read_text(encoding="utf-8"))
            if structure_only:
                row.update(
                    status="structure_predicted_pending_review",
                    cell_box_count=len(data.get("bbox", [])),
                    structure_token_count=len(data.get("structure", [])),
                )
            elif detection_only:
                row.update(
                    status="text_boxes_detected_pending_review", box_count=len(data["dt_polys"])
                )
            else:
                row.update(
                    status="text_recognized_pending_review", text_count=len(data["rec_texts"])
                )
        except Exception as error:
            row.update(status="failed", error=str(error))
        (output / "recognition.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        rows.append(row)
        report_name = (
            "failed-images-table-structure-check.json"
            if structure_only
            else "failed-images-text-detection-check.json"
            if detection_only
            else "failed-images-text-recognition-check.json"
            if recognition_only
            else "failed-images-text-ocr-check.json"
        )
        (ROOT / "evaluation/reports" / report_name).write_text(
            json.dumps(
                {
                    "stage": "table_structure_only"
                    if structure_only
                    else "text_detection_only"
                    if detection_only
                    else "text_recognition_only"
                    if recognition_only
                    else "text_ocr_only",
                    "images": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("RESULT " + json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        if os.environ.get("SCOPE_OCR_STAGE") == "structure":
            recognize_structure(sys.argv[1], sys.argv[2])
        elif os.environ.get("SCOPE_OCR_STAGE") == "detection":
            detect(sys.argv[1], sys.argv[2])
        elif os.environ.get("SCOPE_OCR_STAGE") == "recognition":
            recognize_boxes(sys.argv[1], sys.argv[2])
        else:
            recognize(sys.argv[1], sys.argv[2])
    else:
        main()
