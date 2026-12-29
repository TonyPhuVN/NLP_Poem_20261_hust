# Hệ Thống Sinh Thơ Thất Ngôn Bát Cú Đường Luật
**PhoBERT BIO Lexical Extraction + Pre-Masking + QLoRA Fine-Tuned `PhoGPT-4B-Chat` + Prefix-Trie Constrained Decoding**

Dự án xây dựng pipeline khép kín sinh thơ **Thất ngôn bát cú Đường luật** tiếng Việt (8 câu × 7 chữ), kết hợp mô hình phân loại token **PhoBERT** đã fine-tune trên 79.439 bài thơ cổ điển, phân tích từ loại **VnCoreNLP**, bộ suy diễn niêm luật & tạo khung mặt nạ sẵn (**Typed Pre-Masking**), huấn luyện tinh chỉnh **QLoRA 4-bit trên `vinai/PhoGPT-4B-Chat`**, giải mã có ràng buộc bằng **Prefix-Trie (DFSA) Constrained Decoding** và hậu kiểm sửa lỗi cục bộ bằng **PhoBERT Masked LM**.

---

## 1. Kiến trúc & Quy trình Tổng thể

```mermaid
flowchart TD
    A["Tập dữ liệu 79.439 bài thơ<br/>(poems_40pct_word_bio_labeled.jsonl)"] --> B["Fine-tune vinai/phobert-base<br/>(RobertaForTokenClassification - 12 nhãn BIO)"]
    B --> C["Trọng số phobert-final<br/>(Test F1 = 99.97%, Acc = 99.98%)"]

    A --> D["Trích lọc thơ Thất ngôn bát cú (8x7)<br/>+ Sinh cặp dữ liệu SFT có gắn Pre-Mask"]
    D --> E["Fine-tune QLoRA 4-bit (NF4)<br/>vinai/PhoGPT-4B-Chat (MPT: Wqkv, out_proj, up/down_proj)"]

    U["Chủ đề / Câu thơ đầu"] --> F["DuongLuatRuleEngine<br/>Xác định Luật B/T, Vần & Sinh Pre-Mask"]
    C --> G["PoetryFeatureExtractor<br/>(Âm vị Vần/BT + VnCoreNLP POS + 12 nhãn PhoBERT BIO)"]
    G --> F

    F -->|"Prompt: ### Câu hỏi ... ### Trả lời"| H["Fine-tuned PhoGPT-4B-Chat"]
    E --> H
    I["SyllableTrieBank & Prefix-Trie DFSA<br/>(LogitsProcessor ép 7 chữ, B/T, Vần, Cấm trùng vần)"] --> H

    H -->|"Beam Search: B câu ứng viên đúng luật cứng 100%"| J["Beam Reranking với PoetryFeatureExtractor<br/>(Ưu tiên Đối POS + Đơn/Ghép/Láy + Hán-Việt/Thuần Việt ở Câu 4, 6)"]
    J -->|"Cập nhật Câu k vào Rule Engine"| F
    J -->|"Nếu chạy chế độ không ràng buộc còn lỗi"| K["PhoBERT Masked LM + Constraint Filter<br/>(Chỉ gắn &lt;mask&gt; vị trí sai để sửa cục bộ)"]
    J --> L["Bài thơ Thất ngôn bát cú hoàn chỉnh (8 câu x 7 chữ)"]
    K --> L
```

---

## 2. Chi tiết từng Giai đoạn trong Quy trình

### Giai đoạn 1: Trích xuất Đặc trưng Đa tầng (`PoetryFeatureExtractor`)
Mỗi câu thơ 7 chữ được ánh xạ về đúng trục **7 âm tiết** (`s_1 ... s_7`) với 4 nhóm đặc trưng:
1. **Âm vị, Thanh điệu & Vần (`NLP_vần_BT.ipynb` nâng cấp):**
   * Chuẩn hóa Unicode `NFC`/`NFD` tách dấu thanh để phân loại **Bằng (`B`: ngang, huyền)** và **Trắc (`T`: sắc, hỏi, ngã, nặng)**.
   * Tách phụ âm đầu và chuẩn hóa phần vần hiệp thơ (xử lý ngoại lệ `gi-`, `qu-`, lược âm đệm `o/u` trong `hoa -> a`, `xuân -> ân`, `thuyền -> iên` và bảo toàn vần mở `uy`).
2. **Phân tích Từ loại & Ranh giới từ (`VnCoreNLP`):**
   * Sử dụng `wseg` (RDRsegmenter) và `pos` (MarMoT CRF trên chuẩn VLSP 2013), ánh xạ các từ đa âm tiết về nhãn biên từ `B`/`I` và gom nhóm POS thô (`N`, `V`, `A`, `E`, `NUM`, `P`, `R`, `C`) phục vụ kiểm tra phép Đối.
3. **Phân loại Cấu tạo từ & Nguồn gốc từ bằng Trọng số `phobert-final` (`vinai/phobert-base`):**
   * Mô hình `RobertaForTokenClassification` với `PhobertTokenizer (use_fast=False)` dự đoán **12 nhãn BIO** trực tiếp trên từng tiếng:

| Nhóm cấu tạo từ | Hán-Việt (`HV`) | Thuần Việt (`TV`) | Khác / Ngoài |
| :--- | :--- | :--- | :--- |
| **Từ đơn (1 tiếng)** | `B-DON_HV` | `B-DON_TV` | `B-KHAC`, `O` |
| **Từ ghép (≥ 2 tiếng)** | `B-GHEP_HV`, `I-GHEP_HV` | `B-GHEP_TV`, `I-GHEP_TV` | — |
| **Từ láy (≥ 2 tiếng)** | `B-LAY_HV`, `I-LAY_HV` | `B-LAY_TV`, `I-LAY_TV` | — |

#### Kết quả Huấn luyện Thực nghiệm của `phobert-final`
* **Tập dữ liệu:** `79.439` bài thơ (`poems_40pct_word_bio_labeled.jsonl`), chia bằng `GroupShuffleSplit` theo tiêu đề bài thơ (`title`) để loại bỏ hoàn toàn hiện tượng rò rỉ dữ liệu (**Train:** `62.130` mẫu | **Validation:** `6.477` mẫu | **Test:** `10.832` mẫu).
* **Cấu hình:** `vinai/phobert-base`, `lr = 2e-5`, `batch_size = 8`, `epochs = 8`, `weight_decay = 0.01`, `warmup_ratio = 0.1`, `fp16 = True`, chọn checkpoint tốt nhất theo `F1` (`checkpoint-62136`).

| Tập đánh giá | Loss | Precision | Recall | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Validation (`6.477` mẫu, Epoch 8)** | `0.000564` | `99.9865%` | `99.9368%` | **`99.9616%`** | `99.9818%` |
| **Final Test (`10.832` mẫu độc lập)** | `0.000718` | `99.9892%` | `99.9421%` | **`99.9656%`** | `99.9830%` |

*(Toàn bộ lịch sử huấn luyện chi tiết qua 8 epoch được lưu tại `results/phobert_bio_training_results.json` và `notebooks/PhoBERT_BIO_FineTuning_Results.ipynb`).*

---

### Giai đoạn 2: Suy diễn Luật Thất Ngôn Bát Cú & Tạo Khung Mặt Nạ Sẵn (`DuongLuatRuleEngine`)
* **Luật Bằng – Trắc & Niêm:** Chữ thứ 2 của Câu 1 quyết định toàn bài theo **Luật Bằng** hay **Luật Trắc**. Áp dụng *"Nhất tam ngũ bất luận, nhị tứ lục phân minh"*, kết hợp quy tắc Niêm (`1–8`, `2–3`, `4–5`, `6–7`) và **khóa chữ thứ 5 là `T` khi chữ 6–7 là `B–B`** để triệt tiêu lỗi đại kỵ *Hạ tam bình*.
* **Luật Vần:** Hỗ trợ cả *Thủ cú nhập vận* (5 vần Bằng ở cuối câu `1, 2, 4, 6, 8`) và *Thủ cú bất nhập vận* (4 vần Bằng ở cuối câu `2, 4, 6, 8`); tự động ghi nhớ các tiếng vần đã gieo để **cấm trùng chữ vần** và **cấm lạc vận** ở câu lẻ (`3, 5, 7`).
* **Luật Đối (Liên Thực 3–4 & Liên Luận 5–6):** Sau khi phân tích Câu 3 (hoặc Câu 5), hệ thống tự động sinh **Khung Mặt Nạ Có Thuộc Tính (Typed Pre-Mask)** cho Câu 4 (hoặc Câu 6), mã hóa đồng thời Thanh điệu, POS, Biên từ (`_`), Cấu tạo từ (`DON`/`GHEP`/`LAY`) và Nguồn gốc từ (`HV`/`TV`) vào đúng khuôn lệnh của `PhoGPT-4B-Chat`:

```text
### Câu hỏi:
Sáng tác thơ Thất ngôn bát cú Đường luật (8 câu, mỗi câu đúng 7 chữ) giàu hình ảnh, đúng niêm luật.
Chủ đề: Đêm khuya nhớ người
Quy chuẩn: Luật Bằng, gieo vần 'an'. ...
Các câu thơ trước đã hoàn thành:
Câu 1: Hợi sang xanh biếc ngọn đèn tàn
Câu 2: Gượng đốt lò vàng ngại với than
Câu 3: Làn khói chập chờn vương nỗi nhớ
Khung mặt nạ bắt buộc cho Câu 4: [M:V] [B:N:DON_TV] [M:V:LAY_TV]_[T:V:LAY_TV] [T:V] [B:N:GHEP_HV]_[B:V:GHEP_HV:vần=an]
...

### Trả lời:
```

---

### Giai đoạn 3: Fine-Tuning `vinai/PhoGPT-4B-Chat` bằng QLoRA (4-bit PEFT)
* Trích lọc trực tiếp các bài thơ **Thất ngôn bát cú (8 câu × 7 chữ)** từ `poems_40pct_word_bio_labeled.jsonl`, dựng tập dữ liệu huấn luyện có giám sát theo từng dòng có gắn Pre-Mask khớp 1–1 với lúc suy luận.
* Lượng tử hóa **4-bit NF4 (`bitsandbytes`)** giúp `vinai/PhoGPT-4B-Chat` chạy mượt ngay trên GPU T4 15GB của Google Colab.
* Gắn **LoRA Adapter** lên đúng các lớp chiếu của kiến trúc **MPT (`MPTForCausalLM`)**: `Wqkv`, `out_proj`, `up_proj`, `down_proj`, kèm cơ chế **Response-Only Loss Masking** (gán nhãn `-100` cho toàn bộ token thuộc phần `### Câu hỏi: ... ### Trả lời:\n` để mô hình chỉ tối ưu hóa hàm mất mát trên đúng 7 chữ thơ đầu ra).

---

### Giai đoạn 4: Giải mã Ràng buộc `Prefix-Trie (DFSA)` + `Beam Reranking` & `PhoBERT MLM`
1. **Prefix-Trie Constrained Decoding (`SyllableTrieBank` & `DuongLuatTrieLogitsProcessor`):**
   * Vì BPE của LLM tách một âm tiết tiếng Việt thành nhiều subword token, hệ thống tiền xử lý kho ~6.500+ âm tiết tiếng Việt chuẩn (gộp cùng vốn từ thơ cổ trong JSONL) thành các cây tiền tố (**DFSA**) theo từng nhóm ràng buộc (`ANY`, `B`, `T`, `RIME:<vần>`).
   * Tại mỗi bước sinh token của `PhoGPT-4B-Chat`, mọi nhánh token dẫn tới âm tiết sai thanh, lệch vần, trùng chữ vần hoặc sai số chữ đều bị gán `logit = -inf`, và khóa kết thúc dòng `\n` ngay sau âm tiết thứ 7.
2. **Line-Level Beam Reranking:**
   * Sinh $B$ câu ứng viên hợp lệ 100% về luật cứng bằng Constrained Beam Search, sau đó chạy `PoetryFeatureExtractor` (`phobert-final` + `VnCoreNLP`) để chấm điểm xếp hạng lại theo độ khớp **Đối POS + Đối Cấu tạo từ (`DON`/`GHEP`/`LAY`) + Đối Nguồn gốc (`HV`/`TV`)** ở Câu 4 và Câu 6.
3. **Violation-Driven Mask-Filling (`MaskedLMConstraintFiller`):**
   * Trong chế độ sinh nháp không ràng buộc (hoặc hậu kiểm câu thơ ngoài), hệ thống tự động phát hiện các vị trí vi phạm luật, thay riêng các tiếng sai bằng `<mask>` và dùng ngữ cảnh 2 chiều của `vinai/phobert-base` kết hợp bộ lọc luật Đường luật để điền lại từ đúng luật có xác suất cao nhất.

---

## 3. Cấu trúc Thư mục Dự án

```text
Project/
├── src/
│   ├── duong_luat_features_and_rules.py   # Phân tích Vần/BT, VnCoreNLP POS, 12 nhãn PhoBERT BIO & Luật + Pre-Mask
│   ├── duong_luat_mask_and_decode.py      # PhoBERT MLM Mask-Filling, QLoRA PhoGPT-4B-Chat & Prefix-Trie Decoding
│   ├── VNCOREALLUSER.py                   # Tự động cấu hình Java & khởi tạo VnCoreNLP đa nền tảng
│   └── VNCORE.py                          # Script kiểm thử nhanh VnCoreNLP
├── notebooks/
│   ├── Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb   # Notebook Google Colab tự chứa (PhoBERT weights + QLoRA PhoGPT-Chat)
│   ├── PhoBERT_BIO_FineTuning_Results.ipynb        # Notebook gốc huấn luyện & kết quả kiểm thử phobert-final (F1=99.97%)
│   ├── NLP_That_Ngon_Bat_Cu_Full_Pipeline.ipynb    # Bản đồng bộ đầy đủ của Colab Pipeline
│   └── NLP_vần_BT.ipynb                            # Notebook gốc phân tích âm vị Vần & Bằng/Trắc
├── results/
│   └── phobert_bio_training_results.json  # Số liệu thực nghiệm 8 epoch & Test metrics của phobert-final
├── docs/
│   └── Proposed Methods in VnCoreNLP.docx # Tài liệu thuyết minh phương pháp tách từ & gán nhãn từ loại
├── Research/                              # Các bài báo khoa học tham khảo (CharPoet, PoeTone, Couplet Generation...)
├── requirements.txt                       # Danh sách thư viện chuẩn
└── .gitignore                             # Quy tắc bỏ qua cache & file trọng số lớn khi đẩy lên GitHub
```

---

## 4. Hướng dẫn Chạy Hệ thống

### Cách 1: Chạy trực tiếp trên Google Colab (Khuyên dùng)
1. Tải file `notebooks/Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb` lên [Google Colab](https://colab.research.google.com/).
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chọn **Runtime → Run all**:
   * Notebook tự động kết nối `/content/drive/MyDrive/phobert_tho/phobert-final` (hoặc tự tải bộ trọng số `phobert-final` qua `gdown` nếu tài khoản chưa gắn shortcut).
   * Tự động fine-tune QLoRA `vinai/PhoGPT-4B-Chat` (hoặc nạp ngay LoRA adapter từ `/content/drive/MyDrive/phobert_tho/phogpt-4b-chat-lora-tho` nếu đã train trước đó) và sinh trọn vẹn bài thơ Thất ngôn bát cú Đường luật.

### Cách 2: Chạy trên Máy cục bộ (Local)
```bash
pip install -r requirements.txt
```
Sử dụng trực tiếp trong Python:
```python
import sys
sys.path.append("src")

from duong_luat_features_and_rules import PoetryFeatureExtractor, ensure_phobert_bio_checkpoint
from duong_luat_mask_and_decode import load_phogpt_chat_model, SyllableTrieBank, DuongLuatGPTGenerator

bio_dir = ensure_phobert_bio_checkpoint(download_dir="./phobert-final")
extractor = PoetryFeatureExtractor(bio_model_dir=bio_dir, use_vncorenlp=True)

model, tokenizer = load_phogpt_chat_model("vinai/PhoGPT-4B-Chat", lora_adapter_dir="./phogpt-4b-chat-lora-tho")
trie_bank = SyllableTrieBank(tokenizer)

generator = DuongLuatGPTGenerator(model, tokenizer, extractor=extractor, trie_bank=trie_bank, chat_format="phogpt")
poem = generator.generate_poem(topic="Đêm thu nhớ quê", luat_ban_dau="B", van_ban_dau="ang")
print(poem["poem_text"])
```
