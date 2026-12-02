"""验证V2向量包的关键拒绝条件，不依赖模型下载。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "build_material_vectors",
    Path(__file__).resolve().parents[1] / "scripts/build_material_vectors.py",
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class MaterialVectorTests(unittest.TestCase):
    # 功能：拒绝错误维度、零向量、NaN以及非float32，接受正确归一化结果。
    def test_vector_contract(self):
        builder.validate_vectors(np.array([[1, 0]], dtype=np.float32), 1, 2)
        for vectors in [
            np.zeros((1, 2), dtype=np.float32),
            np.array([[np.nan, 0]], dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
            np.array([[1, 0]], dtype=np.float64),
        ]:
            with self.assertRaises(ValueError):
                builder.validate_vectors(vectors, 1, 2)

    # 功能：拒绝文件变化和路径越界，防止编码过期或错误的切分输入。
    def test_checked_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "input.json").write_text("{}", encoding="utf-8")
            self.assertEqual(builder.checked(root, "input.json"), b"{}")
            with self.assertRaises(ValueError):
                builder.checked(root, "input.json", "invalid")
            with self.assertRaises(ValueError):
                builder.checked(root, "../outside.json")
