"""本地BGE编码：CLS池化、L2归一化，查询与文档分别处理。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class BgeEncoder:
    # 功能：核对模型文件，加载本地分词器和CPU推理会话。
    def __init__(self, model_dir: Path):
        self.manifest = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
        for item in self.manifest["files"]:
            path = model_dir / item["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"模型文件哈希不匹配：{path.name}")
        if self.manifest["pooling"] != "cls" or self.manifest["normalization"] != "l2":
            raise ValueError("当前编码器只支持CLS池化与L2归一化")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.session = ort.InferenceSession(
            str(model_dir / "model_quantized.onnx"), providers=["CPUExecutionProvider"]
        )

    # 功能：对文档或查询编码，拒绝空文本和超长输入，不静默截断。
    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("编码文本不能为空")
        prefix = self.manifest["query_instruction"] if is_query else ""
        encoded = [self.tokenizer.encode(prefix + text, add_special_tokens=True) for text in texts]
        if any(len(item.ids) > 512 for item in encoded):
            raise ValueError("输入超过512 token，需先调整文本，不能直接截断")
        vectors = []
        for item in encoded:
            inputs = {
                "input_ids": np.array([item.ids], dtype=np.int64),
                "attention_mask": np.array([item.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([item.type_ids], dtype=np.int64),
            }
            hidden = self.session.run(["last_hidden_state"], inputs)[0]
            vector = hidden[0, 0, :].astype(np.float32)
            norm = np.linalg.norm(vector)
            if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
                raise ValueError("模型返回非法向量")
            vectors.append(vector / norm)
        result = np.stack(vectors)
        if result.shape[1] != self.manifest["embedding_dimension"]:
            raise ValueError("模型输出维度与配置不符")
        return result
