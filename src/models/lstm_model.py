"""
lstm_model.py
-------------
LSTM cho chuỗi 60 giây tín hiệu 5 Hz (300 bước x 5 tín hiệu).

Khác bản cũ:
  - Đầu vào 60 giây thay vì 1 giây (xem lý do trong window_features.py).
  - Nhỏ hơn nhiều (~20K tham số thay vì 211K): chỉ có 48 người trong tập train nên
    mạng lớn học thuộc khuôn mặt thay vì học dấu hiệu buồn ngủ.
  - predict_proba tự chuyển sang eval mode. Bản cũ quên bước này: nếu gọi ngay sau
    khi train thì Dropout và BatchNorm vẫn hoạt động, kết quả ngẫu nhiên mỗi lần gọi.
"""

import torch
import torch.nn as nn


class DrowsinessLSTM(nn.Module):
    """LSTM + attention pooling, đầu ra 1 logit (xác suất buồn ngủ)."""

    def __init__(self, n_features: int = 5, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.attention = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)                              # (batch, time, hidden)
        w = torch.softmax(self.attention(h), dim=1)      # trọng số từng thời điểm
        return self.head((h * w).sum(dim=1)).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        p = torch.sigmoid(self.forward(x))
        self.train(was_training)
        return p
