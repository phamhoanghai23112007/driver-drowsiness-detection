"""
drowsiness_model.py
-------------------
Nạp và chạy model trạng thái buồn ngủ (ONNX) cho inference.

ONNX thay vì joblib: joblib chỉ mở được bằng đúng phiên bản scikit-learn đã lưu và
có thể chạy mã tùy ý khi nạp. File ONNX chạy được trên Mac, Raspberry Pi, điện thoại.
"""

import json
from pathlib import Path

import numpy as np

from src.feature_extraction.window_features import FEATURE_NAMES

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "models"


class DrowsinessModel:
    def __init__(self, model_dir=DEFAULT_DIR):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "drowsiness_model.json").read_text())
        if self.meta["features"] != FEATURE_NAMES:
            raise ValueError("Model được train với bộ feature khác với code hiện tại; "
                             "hãy train lại: python -m src.training.train")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_dir / "drowsiness_model.onnx"), opts,
                                          providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self.threshold = float(self.meta["threshold"])

    def predict(self, feats: np.ndarray) -> float:
        """Xác suất buồn ngủ của một cửa sổ 60 giây."""
        x = np.asarray(feats, dtype=np.float32).reshape(1, -1)
        return float(self._sess.run(None, {self._input: x})[1][0, 1])


def load_model(model_dir=DEFAULT_DIR):
    """None nếu chưa có model nào qua cổng kiểm định (xem train.py): hệ thống chạy bằng luật."""
    if not (Path(model_dir) / "drowsiness_model.onnx").exists():
        return None
    return DrowsinessModel(model_dir)
