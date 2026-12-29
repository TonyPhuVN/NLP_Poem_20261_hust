# Hệ Thống Sinh Thơ Thất Ngôn Bát Cú Đường Luật
**Tích Hợp 3 Khối: `PhoGPT-Poetry (M1_qlora)` + `PhoBERT BIO (phobert-final) & VnCoreNLP` + `Prefix-Trie Constrained Decoding & Mask-Filling`**

Dự án xây dựng hệ thống hoàn chỉnh sinh thơ **Thất ngôn bát cú Đường luật** tiếng Việt (8 câu × 7 chữ), tách biệt mạch lạc nhiệm vụ **sáng tạo ngữ nghĩa giàu chất thơ** và nhiệm vụ **kiểm soát niêm luật chặt chẽ** thông qua 3 khối phối hợp song song.

---

## 1. Kiến trúc 3 Khối & Quy trình Tổng thể

```mermaid
flowchart TD
    subgraph K1["Khối 1: Mô hình Ngôn ngữ Thơ (PhoGPT-Poetry)"]
        D1["Libosa2707/vietnamese-poem<br/>01: Chuẩn hóa NFC + MinHash LSH Dedup + Lọc thủ công"] --> D2["02: Reverse Instruction Generation (Qwen2.5-7B)<br/>30% Dạng A | 40% Dạng B | 30% Dạng C (0% từ khóa luật)"]
        D2 --> D3["03: SFT + QLoRA 4-bit trên vinai/PhoGPT-4B-Chat<br/>(Completion-only Loss -> M1_qlora/final_adapter)<br/>Perplexity: 34.82 -> 25.21 | Distinct-1: 0.328 -> 0.489"]
    end

    subgraph K2["Khối 2: Phân tích Đặc trưng & Từ vựng Thơ (phobert_tho + VnCoreNLP)"]
        P1["79.439 bài thơ gán nhãn BIO<br/>(poems_40pct_word_bio_labeled.jsonl)"] --> P2["Fine-tune vinai/phobert-base (12 nhãn BIO)<br/>Trọng số phobert-final (Test F1 = 99.97%, Acc = 99.98%)"]
        P2 --> P3["PoetryFeatureExtractor<br/>(12 nhãn Đơn/Ghép/Láy x HV/TV + VnCoreNLP POS + Âm vị Vần/BT)"]
    end

    subgraph K0["Khối 0: Quản lý Luật Đường Luật, Constrained Decoding & Mask-Filling"]
        U["Chủ đề / Câu thơ đầu"] --> R1["DuongLuatRuleEngine<br/>1. Xuất Prompt ngữ nghĩa sạch Dạng B/C cho Khối 1<br/>2. Xuất Khung Pre-Mask 7 vị trí cho Khối 0 & Khối 2"]
        D3 --> G1["Semantic Logits từ PhoGPT-4B-Chat + M1_qlora<br/>(sau '### Trả lời:' + dấu cách đầu dòng)"]
        R1 --> G1
        R1 --> T1["DuongLuatTrieLogitsProcessor (Prefix-Trie DFSA)<br/>Ép cứng 7 chữ, Bằng/Trắc, chống Hạ tam bình, Vần & Cấm trùng vần"]
        G1 --> T1
        T1 -->|"Constrained Beam Search (B ứng viên hợp lệ 100%)"| RK["Beam Reranking qua Khối 2<br/>(Ưu tiên Đối POS + Đơn/Ghép/Láy + HV/TV ở Câu 4 & Câu 6)"]
        P3 --> RK
        RK -->|"Cập nhật Câu k chữ thường vào Ngữ cảnh"| R1
        RK -->|"Tùy chọn hậu kiểm câu nháp ngoài"| MLM["PhoBERT Masked LM + Constraint Filter<br/>(Chỉ gắn &lt;mask&gt; vị trí sai để điền khuyết)"]
        RK --> OUT["Bài thơ Thất ngôn bát cú hoàn chỉnh (8 câu x 7 chữ)"]
        MLM --> OUT
    end
```

---

## 2. Chi tiết từng Khối & Kết quả Thực nghiệm Đã Huấn luyện

### 2.1. Khối 1 — Fine-Tuning `vinai/PhoGPT-4B-Chat` bằng QLoRA (`PhoGPT-Poetry`)
Khối 1 tập trung 100% vào **ngữ nghĩa, chủ đề, hình ảnh thơ và sự mạch lạc liên câu**, tuyệt đối không nhồi các nhãn luật thơ vào text prompt để bảo toàn độ tự nhiên của ngôn ngữ thơ:
1. **Tiền xử lý & Lọc thủ công (`01_preprocess_poetry.ipynb`):** Chuẩn hóa Unicode `NFC`, làm sạch nhiễu HTML/metadata từ `Libosa2707/vietnamese-poem`, khử trùng lặp 2 tầng (**Exact SHA-256** → **Near-Dedup MinHash LSH** ngưỡng `0.85`), duyệt lọc chất lượng thủ công trên Google Sheets (`curated_poems.parquet`) và chia `90% / 5% / 5%` theo `poem_id` (**0% Data Leakage**).
2. **Sinh ngược chỉ dẫn — Reverse Instruction Generation (`02_build_instructions.ipynb`):** Sử dụng Teacher LLM `Qwen/Qwen2.5-7B-Instruct` chấm `quality_score (1–5)`, lọc bài đạt `>= 3`, loại bỏ hoàn toàn từ khóa luật thơ (`FORBIDDEN_RULE_PATTERNS`) và tạo dữ liệu hội thoại theo tỷ lệ:
   * **30% Dạng A (`Chủ đề → Thơ`):** `### Câu hỏi: {Chủ đề}\n\n### Trả lời: {thơ chữ thường}`
   * **40% Dạng B (`Chỉ dẫn → Thơ`):** Dùng để khởi phát **Câu 1**.
   * **30% Dạng C (`Chủ đề + Ngữ cảnh → Sinh tiếp thơ`):** Dùng để sinh tuần tự **Câu 2..8** dựa trên các câu thơ trước trong mục `Ngữ cảnh:`.
3. **Huấn luyện SFT + QLoRA 4-bit (`03_train_and_eval_phogpt.ipynb`):**
   * Cấu hình: `vinai/PhoGPT-4B-Chat` (`MPTForCausalLM`, bản vá tương thích `transformers==4.48.3` trên Python 3.12/3.13), 4-bit NF4, `target_modules = ["Wqkv", "out_proj", "up_proj", "down_proj"]`, `r = 16`, `lora_alpha = 32`, `lr = 1e-4` (cosine), `3 epochs` trên `3.049` mẫu train / `168` mẫu val với **Completion-only Causal LM Loss** (`labels = -100` trên toàn bộ prompt).

#### Bảng so sánh Đánh giá `M0_baseline` vs. `M1_qlora` (trên tập Test độc lập)

| Phiên bản | Test Loss ↓ | Perplexity ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Lặp 3-gram ↓ | Lặp dòng ↓ | Trùng dòng Train ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_baseline` (PhoGPT-4B-Chat gốc)** | `3.5501` | `34.82` | `0.3278` | `0.8639` | `0.0029` | `0.0000` | `0.0000` |
| **`M1_qlora` (Sau Fine-tune QLoRA)** | **`3.2272`** | **`25.21`** | **`0.4886`** | **`0.9219`** | **`0.0000`** | **`0.0000`** | **`0.0000`** |

*(Báo cáo đối chiếu chi tiết 12 mẫu sinh thực tế được lưu tại `results/comparison_M0_vs_M1_qlora.md` và `results/phogpt_m1_qlora_training_results.json`).*

---

### 2.2. Khối 2 — Phân tích Đặc trưng Đa tầng (`phobert_tho/phobert-final` + `VnCoreNLP`)
Mỗi câu thơ 7 chữ được phân tích trên trục 7 âm tiết (`s_1 ... s_7`) gồm:
1. **Âm vị, Vần & Bằng/Trắc (`NLP_vần_BT.ipynb` nâng cấp):** Tách dấu thanh `NFD`, tách âm đầu, xử lý ngoại lệ `gi-`, `qu-`, lược âm đệm `o/u` khi so vần thơ và bảo toàn vần mở `uy`.
2. **Từ loại & Ranh giới từ (`VnCoreNLP`):** Tách từ `wseg` (RDRsegmenter) và gán nhãn `pos` (MarMoT CRF chuẩn VLSP 2013), gom nhóm từ loại thô (`N, V, A, E, NUM, P, R, C`) và nhãn biên từ `B/I`.
3. **Phân loại Cấu tạo từ & Nguồn gốc từ bằng Trọng số `phobert-final` (`vinai/phobert-base`):**
   * Huấn luyện trên **79.439 bài thơ** (`poems_40pct_word_bio_labeled.jsonl`), chia `GroupShuffleSplit` theo `title` (`Train: 62.130` | `Val: 6.477` | `Test: 10.832`), dự đoán **12 nhãn BIO**: `B-DON_HV`, `B-DON_TV`, `B-GHEP_HV`, `I-GHEP_HV`, `B-GHEP_TV`, `I-GHEP_TV`, `B-LAY_HV`, `I-LAY_HV`, `B-LAY_TV`, `I-LAY_TV`, `B-KHAC`, `O`.

| Tập đánh giá (`phobert-final`) | Loss | Precision | Recall | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Validation (`6.477` mẫu, Epoch 8)** | `0.000564` | `99.9865%` | `99.9368%` | **`99.9616%`** | `99.9818%` |
| **Final Test (`10.832` mẫu độc lập)** | `0.000718` | `99.9892%` | `99.9421%` | **`99.9656%`** | `99.9830%` |

---

### 2.3. Khối 0 — Quản lý Luật Đường Luật, `Prefix-Trie Constrained Decoding` & `Mask-Filling`
Vì Khối 1 (`M1_qlora`) chỉ đảm nhận chất thơ mà không tự khóa số chữ hay bằng trắc, Khối 0 và Khối 2 thực thi kiểm soát hình thức song song:
1. **Bộ quản lý trạng thái luật (`DuongLuatRuleEngine`):**
   * Tự động xuất **Prompt ngữ nghĩa sạch** (Dạng B cho Câu 1, Dạng C `Ngữ cảnh:` chữ thường cho Câu 2–8, kết thúc tại `"### Trả lời:"`) đúng chuẩn phân phối huấn luyện của `M1_qlora`.
   * Song song đó, sinh **Khung Pre-Mask 7 vị trí** quy định Thanh Bằng/Trắc (chữ 2, 4, 6, 7), khóa chữ thứ 5 là `T` khi chữ 6–7 là `B–B` (chống *Hạ tam bình*), quy tắc Niêm (`1–8, 2–3, 4–5, 6–7`), hiệp vần Bằng ở `1, 2, 4, 6, 8` (hoặc `2, 4, 6, 8` nếu bất nhập vận), cấm trùng chữ vần, cấm lạc vận, và trích khuôn **Đối POS + Cấu tạo/Nguồn gốc từ (`LAY_TV`, `GHEP_HV`, `DON_HV`...)** từ Câu 3 sang Câu 4 (liên Thực) và từ Câu 5 sang Câu 6 (liên Luận).
2. **Prefix-Trie DFSA Constrained Decoding (`SyllableTrieBank` & `DuongLuatTrieLogitsProcessor`):**
   * Dựng cây tiền tố (**DFSA**) trên không gian subword `token_id` của `PhoGPT-4B-Chat` từ kho ~6.500+ âm tiết tiếng Việt chuẩn, đồng bộ chính xác dấu cách mở đầu (`" " + âm_tiết_chữ_thường`) ngay sau `"### Trả lời:"`.
   * Gán `logit = -inf` cho mọi nhánh subword vi phạm số chữ, sai Bằng/Trắc, sai Vần hoặc lặp chữ vần đã dùng; mở khóa `\n` ngay khi kết thúc âm tiết thứ 7.
3. **Beam Reranking & PhoBERT MLM Mask-Filling:**
   * Chấm điểm lại $B$ câu ứng viên từ Constrained Beam Search bằng `phobert-final` + `VnCoreNLP` để chọn câu đối xứng tốt nhất về từ loại, từ láy và từ Hán-Việt/Thuần Việt ở Câu 4 & Câu 6.
   * Cung cấp thêm `MaskedLMConstraintFiller` (`vinai/phobert-base`) để phát hiện tiếng sai trong câu thơ nháp bất kỳ, gắn `<mask>` cục bộ và điền lại từ đúng luật.

---

## 3. Cấu trúc Thư mục Dự án

```text
Project/
├── src/
│   ├── duong_luat_features_and_rules.py   # Khối 2 & Luật: Vần/BT, VnCoreNLP POS, 12 nhãn phobert-final & Pre-Mask
│   ├── duong_luat_mask_and_decode.py      # Khối 1 & Khối 0: Nạp PhoGPT M1_qlora, Prefix-Trie Decoding & MLM Repair
│   ├── VNCOREALLUSER.py                   # Tự động cài đặt Java & khởi tạo VnCoreNLP đa nền tảng
│   └── VNCORE.py                          # Script kiểm thử nhanh VnCoreNLP
├── notebooks/
│   ├── Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb   # Notebook Google Colab tích hợp trọn vẹn cả 3 Khối (chạy ngay)
│   ├── NLP_That_Ngon_Bat_Cu_Full_Pipeline.ipynb    # Bản đồng bộ đầy đủ của Colab Pipeline
│   ├── PhoBERT_BIO_FineTuning_Results.ipynb        # Notebook huấn luyện & kiểm thử trọng số phobert-final (Khối 2)
│   ├── NLP_vần_BT.ipynb                            # Notebook gốc phân tích âm vị Vần & Bằng/Trắc
│   └── phogpt_finetuning/                          # Bộ 3 Notebook huấn luyện Khối 1 (PhoGPT-Poetry)
│       ├── 01_preprocess_poetry.ipynb              # Lọc nhiễu, MinHash LSH Dedup & lọc thủ công Google Sheets
│       ├── 02_build_instructions.ipynb             # Sinh ngược chỉ dẫn Dạng A/B/C bằng Qwen2.5-7B-Instruct
│       └── 03_train_and_eval_phogpt.ipynb          # Fine-tune QLoRA 4-bit PhoGPT-4B-Chat & đánh giá M0 vs M1
├── results/
│   ├── phobert_bio_training_results.json           # Số liệu 8 epoch & Test metrics (F1=99.97%) của phobert-final
│   ├── phogpt_m1_qlora_training_results.json       # Cấu hình & chỉ số đánh giá M0 vs M1_qlora của PhoGPT-4B-Chat
│   └── comparison_M0_vs_M1_qlora.md                # Báo cáo so sánh định lượng & 12 mẫu sinh thực tế M0 vs M1
├── docs/
│   └── Proposed Methods in VnCoreNLP.docx          # Tài liệu thuyết minh phương pháp VnCoreNLP
├── Research/                                       # Các bài báo khoa học tham khảo
├── requirements.txt                                # Danh sách thư viện chuẩn (transformers==4.48.3, peft, bitsandbytes...)
└── .gitignore                                      # Chặn file cache & model nặng khi đẩy lên GitHub
```

---

## 4. Hướng dẫn Chạy trên Google Colab

1. Tải file `notebooks/Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb` lên [Google Colab](https://colab.research.google.com/).
2. Chọn **Runtime → Change runtime type → T4 GPU** (hoặc L4 / A100).
3. Chạy **Cell 1** để cài `transformers==4.48.3` và các thư viện → bấm **Runtime → Restart session** → chạy tiếp từ **Cell 2 đến Cell 8**:
   * Notebook tự động nạp trọng số **`phobert-final`** từ `/content/drive/MyDrive/phobert_tho/phobert-final` và trọng số QLoRA **`M1_qlora/final_adapter`** từ `/content/drive/MyDrive/PhoGPT-Poetry/checkpoints/M1_qlora/final_adapter` (nếu mở trên tài khoản Colab khác chưa gắn shortcut, hệ thống tự tải cả 2 bộ trọng số qua `gdown`).
   * Sinh bài thơ **Thất ngôn bát cú Đường luật** hoàn chỉnh 8 câu × 7 chữ và xuất bảng đối chiếu niêm luật + 12 nhãn BIO từng câu.
