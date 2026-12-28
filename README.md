# Sinh Thơ Thất Ngôn Bát Cú Đường Luật (Mask-Filling & Prefix-Trie Constrained Decoding)

Hệ thống trích xuất đặc trưng ngôn ngữ tiếng Việt, xác định luật thơ, tạo khung mặt nạ sẵn (**Pre-Masking**), điền khuyết sửa lỗi (**Mask-Filling**) và giải mã có ràng buộc (**Prefix-Trie Constrained Decoding**) kết hợp với các mô hình **GPT** để sinh thơ **Thất ngôn bát cú Đường luật**.

## Cấu trúc thư mục

```text
Project/
├── src/
│   ├── duong_luat_features_and_rules.py   # Phân tích Vần, Bằng/Trắc, POS, Từ láy, BIO & Luật Đường luật + Pre-Mask
│   ├── duong_luat_mask_and_decode.py      # Mask-Filling (PhoBERT/BERT MLM) & Prefix-Trie Constrained Decoding cho GPT
│   ├── VNCOREALLUSER.py                   # Tự động cài đặt môi trường Java & chạy VnCoreNLP đa nền tảng
│   └── VNCORE.py                          # Script kiểm thử VnCoreNLP cục bộ
├── notebooks/
│   ├── Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb   # Notebook tự chứa (self-contained) chạy trực tiếp trên Google Colab
│   ├── NLP_That_Ngon_Bat_Cu_Full_Pipeline.ipynb    # Bản sao đầy đủ của pipeline Notebook
│   └── NLP_vần_BT.ipynb                            # Notebook gốc phân tích vần & luật Bằng/Trắc
├── docs/
│   └── Proposed Methods in VnCoreNLP.docx # Tài liệu thuyết minh các phương pháp trong VnCoreNLP
├── Research/                              # Các bài báo khoa học tham khảo (CharPoet, PoeTone, Couplet Generation...)
├── requirements.txt                       # Danh sách thư viện Python
└── .gitignore                             # Cấu hình bỏ qua file rác / model nặng khi đẩy lên GitHub
```

## Hướng dẫn chạy nhanh

### Cách 1: Chạy trực tiếp trên Google Colab (Khuyên dùng)
1. Tải file `notebooks/Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb` lên [Google Colab](https://colab.research.google.com/).
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chọn **Runtime → Run all**.

### Cách 2: Chạy trên máy cục bộ (Local)
```bash
pip install -r requirements.txt
```
Thêm đường dẫn `src` khi import trong Python:
```python
import sys
sys.path.append("src")

from duong_luat_features_and_rules import PoetryFeatureExtractor, DuongLuatRuleEngine
from duong_luat_mask_and_decode import SyllableTrieBank, DuongLuatGPTGenerator
```
