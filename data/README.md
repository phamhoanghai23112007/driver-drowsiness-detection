# Data

Thư mục này không được đưa lên git (xem `.gitignore`).

| Thư mục | Nội dung | Nguồn |
|---|---|---|
| `raw/` | Video tự quay, một người, dùng để demo. Các trạng thái là diễn, không phải buồn ngủ thật | Tự quay |
| `features/` | Feature của bản cũ, giữ lại để tham khảo | Code cũ |
| `external/rldd_frames/` | Tín hiệu 5 Hz trích bằng `scripts/extract_rldd.py`. Hiện có 23 người, 45 video; chạy lại script để lấy tiếp. Chỉ có số, không có ảnh | [UTA-RLDD](https://sites.google.com/view/utarldd/home) |
| `external/rldd_public_frames/` | Feature của đủ 60 người do người khác trích, dùng để nghiên cứu, không dùng cho sản phẩm. Tải bằng `scripts/download_data.py` | [Karash](https://github.com/abdullahkarash/fl-drowsiness-rldd), không ghi license |
| `external/eyeblink8_signals/`, `external/own_signals/` | Tín hiệu đã trích sẵn từ Eyeblink8 và video của bạn, để chấm lại nhanh | Trích bằng code này |
| `external/eyeblink8/` | 8 video có nhãn chớp mắt từng frame. Tải bằng `scripts/download_data.py` | [Eyeblink8](https://www.blinkingmatters.com/research), GPL-3.0 |

Trang của UTA-RLDD yêu cầu trích dẫn paper và không được để lộ danh tính người tham gia. Trang không ghi license, nên đừng phát lại data này trước khi hỏi tác giả.
