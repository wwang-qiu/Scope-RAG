"""验证图片核验支持PNG/JPEG，并拒绝错误响应和损坏数据。"""

import sys
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_images import inspect_image  # noqa: E402


class ImageInspectionTests(unittest.TestCase):
    # 功能：验证两种实际编码格式都能完整解码并得到尺寸。
    def test_png_and_jpeg(self):
        for format_name in ("PNG", "JPEG"):
            buffer = BytesIO()
            Image.new("RGB", (8, 6)).save(buffer, format=format_name)
            info = inspect_image(buffer.getvalue())
            self.assertEqual(info, {"format": format_name, "width": 8, "height": 6})

    # 功能：验证HTML错误页和被截断的图片不能误报为下载成功。
    def test_invalid_data(self):
        for data in (b"<html>Access denied</html>", b"\x89PNG\r\n\x1a\n", b""):
            with self.assertRaises(ValueError):
                inspect_image(data)


if __name__ == "__main__":
    unittest.main()
