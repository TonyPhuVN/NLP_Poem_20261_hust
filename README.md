# Hệ Thống Sinh Thơ Thất Ngôn Bát Cú Đường Luật
**Tích Hợp 3 Khối: `PhoGPT-Poetry (M1_qlora)` + `Multi-Task PhoBERT BIO & POS (phobert-multitask-final)` + `Prefix-Trie Constrained Decoding & Phép Đối 3 Chiều`**

Dự án xây dựng hệ thống hoàn chỉnh sinh thơ **Thất ngôn bát cú Đường luật** tiếng Việt (8 câu × 7 chữ), tách biệt mạch lạc nhiệm vụ **sáng tạo ngữ nghĩa giàu chất thơ** và nhiệm vụ **kiểm soát niêm luật + phép đối chặt chẽ** thông qua 3 khối phối hợp song song.

---

## 1. Kiến trúc 3 Khối & Quy trình Tổng thể

```mermaid
flowchart TD
    subgraph K1["Khối 1: Mô hình Ngôn ngữ Thơ (PhoGPT-Poetry)"]
        D1["Libosa2707/vietnamese-poem<br/>01: Chuẩn hóa NFC + MinHash LSH Dedup + Lọc thủ công"] --> D2["02: Reverse Instruction Generation (Qwen2.5-7B)<br/>30% Dạng A | 40% Dạng B | 30% Dạng C (0% từ khóa luật)"]
        D2 --> D3["03: SFT + QLoRA 4-bit trên vinai/PhoGPT-4B-Chat<br/>(Completion-only Loss -> M1_qlora/final_adapter)<br/>Perplexity: 34.82 -> 25.21 | Distinct-1: 0.328 -> 0.489"]
    end

    subgraph K2["Khối 2: Phân tích Đa nhiệm Từ loại & Cấu tạo từ (phobert_tho)"]
        P1["79.407 bài thơ gán nhãn BIO + POS VnCoreNLP<br/>(poems_clean_bio_pos_vncorenlp.jsonl)"] --> P2["MultiTaskPhoBERTForTokenClassification<br/>Trọng số phobert-multitask-final<br/>(BIO F1 = 99.96% | POS N/V/A/O Macro-F1 = 95.24%)"]
        P1 --> L1["SyllablePOSLexicon<br/>(Phân phối xác suất & bitmask N / V / A / O cho từng âm tiết)"]
        P2 --> P3["PoetryFeatureExtractor<br/>(POS Danh/Động/Tính/Khác + 9 nhãn BIO + Vector ngữ nghĩa 768d)"]
    end

    subgraph K0["Khối 0: Luật Đường Luật, Prefix-Trie Logit Fusion & Phép Đối 3 Chiều"]
        U["Chủ đề / Câu thơ đầu"] --> R1["DuongLuatRuleEngine<br/>1. Prompt ngữ nghĩa Đề-Thực-Luận-Kết sạch cho Khối 1<br/>2. Khung Pre-Mask 7 vị trí (B/T, Niêm, Vần, Đối 3-4 & 5-6)"]
        D3 --> G1["Semantic Logits từ PhoGPT-4B-Chat + M1_qlora<br/>(sau '### Trả lời:' + dấu cách đầu dòng)"]
        R1 --> G1
        R1 --> T1["DuongLuatTrieLogitsProcessor (Prefix-Trie DFSA)<br/>- Hard (-inf): 7 chữ, B/T, Hạ tam bình/trắc, Độc vận, Cấm Đồng tự đối<br/>- Soft O(1): Thưởng khớp POS N/V/A/O, Đối thanh 1&3, Cứu Cô bình, Chống lặp"]
        L1 --> T1
        G1 --> T1
        T1 -->|"Tập ứng viên hợp lệ 100% luật cứng"| RK["Multi-Task PhoBERT 3D Reranking (Câu 4 & Câu 6)<br/>1. Đối Thanh (B <-> T)<br/>2. Đối Từ loại (N/V/A/O + Đơn/Ghép/Láy x HV/TV)<br/>3. Đối Ý nghĩa (768d Contextual Cosine)"]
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
Khối 1 tập trung 100% vào **ngữ nghĩa, chủ đề, hình ảnh thơ và sự mạch lạc liên câu**, không nhồi các nhãn kỹ thuật luật thơ vào text prompt để bảo toàn độ tự nhiên của ngôn ngữ thơ:
1. **Tiền xử lý & Lọc thủ công (`01_preprocess_poetry.ipynb`):** Chuẩn hóa Unicode `NFC`, làm sạch nhiễu HTML/metadata từ `Libosa2707/vietnamese-poem`, khử trùng lặp 2 tầng (**Exact SHA-256** → **Near-Dedup MinHash LSH** ngưỡng `0.85`), duyệt lọc chất lượng thủ công (`curated_poems.parquet`) và chia `90% / 5% / 5%` theo `poem_id` (**0% Data Leakage**).
2. **Sinh ngược chỉ dẫn — Reverse Instruction Generation (`02_build_instructions.ipynb`):** Sử dụng Teacher LLM `Qwen/Qwen2.5-7B-Instruct` chấm `quality_score (1–5)`, lọc bài đạt `>= 3`, loại bỏ hoàn toàn từ khóa luật thơ (`FORBIDDEN_RULE_PATTERNS`) và tạo dữ liệu hội thoại theo tỷ lệ `30% Dạng A / 40% Dạng B / 30% Dạng C`. Khi suy luận sinh 8 câu, hệ thống điều hướng chỉ dẫn theo bố cục **Đề (1–2) – Thực (3–4: cảnh vật sóng đôi) – Luận (5–6: tâm trạng sóng đôi) – Kết (7–8)**.
3. **Huấn luyện SFT + QLoRA 4-bit (`03_train_and_eval_phogpt.ipynb`):**
   * Cấu hình: `vinai/PhoGPT-4B-Chat` (`MPTForCausalLM`, bản vá tương thích `transformers==4.48.3` trên Python 3.12/3.13), 4-bit NF4, `target_modules = ["Wqkv", "out_proj", "up_proj", "down_proj"]`, `r = 16`, `lora_alpha = 32`, `lr = 1e-4` (cosine), `3 epochs` trên `3.049` mẫu train / `168` mẫu val với **Completion-only Causal LM Loss**.

| Phiên bản | Test Loss ↓ | Perplexity ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Lặp 3-gram ↓ | Lặp dòng ↓ | Trùng dòng Train ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_baseline` (PhoGPT-4B-Chat gốc)** | `3.5501` | `34.82` | `0.3278` | `0.8639` | `0.0029` | `0.0000` | `0.0000` |
| **`M1_qlora` (Sau Fine-tune QLoRA)** | **`3.2272`** | **`25.21`** | **`0.4886`** | **`0.9219`** | **`0.0000`** | **`0.0000`** | **`0.0000`** |

---

### 2.2. Khối 2 — Mô hình Đa nhiệm `MultiTaskPhoBERTForTokenClassification` (`phobert-multitask-final`)
Để khắc phục hạn chế thiếu nhãn từ loại Danh từ / Động từ / Tính từ khi đối thơ, Khối 2 sử dụng kiến trúc **Multi-Task PhoBERT** (`vinai/phobert-base` với 2 đầu phân loại song song `bio_classifier` và `pos_classifier`) huấn luyện trên **79.407 bài thơ** (`poems_clean_bio_pos_vncorenlp.jsonl`, chia theo nhóm tiêu đề `Train: 53.971 | Val: 9.520 | Test: 15.916`):
1. **Đầu dự đoán Từ loại (`pos_classifier` — 4 nhãn cốt lõi cho Phép Đối):**
   * `N`: **Danh từ** (`N, Nc, Np, Nu, Ny, Nb`)
   * `V`: **Động từ** (`V, Vb, Vy`)
   * `A`: **Tính từ** (`A, Ab`)
   * `O`: **Từ loại khác / Hư từ** (Số từ, Đại từ, Phụ từ, Giới từ, Liên từ...)
2. **Đầu dự đoán Cấu tạo & Nguồn gốc từ (`bio_classifier` — 9 nhãn BIO):**
   * `B-DON_HV`, `B-DON_TV`, `B-GHEP_HV`, `I-GHEP_HV`, `B-GHEP_TV`, `I-GHEP_TV`, `B-LAY_TV`, `I-LAY_TV`, `O`.
3. **Trích xuất Vector ngữ nghĩa 768 chiều & Từ điển `SyllablePOSLexicon`:**
   * Trong cùng 1 lượt suy luận, `BIOTokenClassifier.predict_rich()` trích xuất luôn vector ngữ cảnh chuẩn hóa L2 kích thước `768` của từng âm tiết (`syllable_embeddings`) và toàn câu (`line_embedding`).
   * `SyllablePOSLexicon` thống kê phân phối xác suất `N / V / A / O` cho từng âm tiết từ `79.407` bài thơ và mã hóa thành bitmask gắn trực tiếp lên từng nút của cây `Prefix-Trie`.

| Tập đánh giá (`phobert-multitask-final`) | Loss | Combined F1 | BIO F1 | BIO Accuracy | POS Macro-F1 | POS Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (`9.520` bài thơ)** | `0.126847` | **`97.5789%`** | `99.9571%` | `99.9632%` | **`95.2007%`** | `95.4712%` |
| **Final Test (`15.916` bài thơ độc lập)** | `0.126554` | **`97.5989%`** | `99.9561%` | `99.9620%` | **`95.2417%`** | `95.5044%` |

---

### 2.3. Khối 0 — Luật Thất Ngôn Bát Cú Đường Luật & Phép Đối 3 Chiều (Câu 3–4, Câu 5–6)
Hệ thống thực thi đầy đủ niêm luật Thất ngôn bát cú Đường luật kết hợp **Constrained Decoding** và **3D Couplet Reranking**:

1. **Hệ thống Luật cứng & Từ vựng Thực tế toàn bài (`100%` tuân thủ qua Prefix-Trie `-inf` Masking):**
   * **Kho âm tiết tiếng Việt có nghĩa (`6.612` âm tiết thực tế):** Đối chiếu trực tiếp từ 34.203 mục từ điển chuẩn `VnCoreNLP vi-vocab` và từ vựng nguyên từ `PhoBERT` (kèm lọc ngưỡng tần suất `min_jsonl_freq >= 5` trên kho thơ), loại bỏ hoàn toàn cách sinh tích Đề-các gây ra từ giả/vô nghĩa (`ngoà`, `ròa`, `thoàn`, `nhoan`...), đồng thời chặn bẫy nhánh tiền tố đa token (`multi-token prefix trap`) và chấm điểm ứng viên bằng **Unmasked PhoGPT Log-Prob chuẩn hóa theo 7 âm tiết**.
   * **Số chữ & Khổ thơ:** Đúng `8` câu × `7` âm tiết tiếng Việt có nghĩa, tự động mở khóa `\n` ngay sau chữ thứ 7.
   * **Luật Bằng/Trắc & Niêm:** Nhất tam ngũ bất luận, nhị tứ lục phân minh; đảm bảo chuẩn 4 cặp **Niêm** (`1–8`, `2–3`, `4–5`, `6–7` cùng thanh ở chữ 2, 4, 6).
   * **Tránh các bệnh thanh điệu Đường luật:**
     * Chống **Hạ tam bình (`B–B–B`)**: Khóa cứng chữ thứ 5 là `T` ở mọi câu có chữ 6–7 là `B–B`.
     * Chống **Hạ tam trắc (`T–T–T`)**: Khóa cứng chữ thứ 5 là `B` ở mọi câu không vần có chữ 6–7 là `T–T`.
     * Cứu **Cô bình**: Tự động thưởng logit thanh `B` ở chữ thứ 5 khi câu mẫu `(2=T, 4=B, 6=T, 7=B)` xuất hiện chữ thứ 3 mang thanh `T` (tránh chữ 4 thành thanh Bằng cô độc giữa hai thanh Trắc).
   * **Độc vận Bằng:** Hiệp một vần Bằng xuyên suốt ở cuối câu `1, 2, 4, 6, 8` (hoặc `2, 4, 6, 8` nếu câu đầu bất nhập vận), cấm tuyệt đối trùng chữ vần đã gieo và cấm lạc vận ở các câu `3, 5, 7`.
2. **Phép Đối 3 Chiều ở Liên Thực (Câu 3 ↔ Câu 4) và Liên Luận (Câu 5 ↔ Câu 6):**
   * **Chiều 1 — Đối Thanh (`B ↔ T` tương ứng):** Khóa cứng đảo thanh `B ↔ T` ở các vị trí trụ cột `2, 4, 5, 6, 7`, đồng thời thưởng logit thời gian thực (`+1.6`) cho thanh đối lập ở vị trí `1, 3` (hỗ trợ tùy chọn `strict_couplet_tone_7slots=True` để khóa cứng đối thanh cả `7/7` chữ).
   * **Chiều 2 — Đối Từ loại (`N ↔ N`, `V ↔ V`, `A ↔ A`, `O ↔ O` & Cấu tạo từ):**
     * *Trong lúc sinh từng subword trên Prefix-Trie:* Kiểm tra bitmask `subtree_pos_bits` trong $O(1)$ để cộng thưởng logit (`+2.0`) cho nhánh dẫn tới âm tiết cùng nhóm Danh/Động/Tính từ với chữ tương ứng ở Câu 3 (hoặc Câu 5), phạt nhánh lệch thực từ (`-1.4`) và thưởng ghép cặp **Từ láy** đối xứng (`+2.6`).
     * *Sau khi sinh tập ứng viên (`couplet_num_candidates = 12`):* Chạy `phobert-multitask-final` dự đoán nhãn `POS (N/V/A/O)` và `BIO (Đơn/Ghép/Láy × HV/TV)` theo ngữ cảnh toàn câu để chấm điểm đối xứng từ loại chính xác.
   * **Chiều 3 — Đối Ý nghĩa (Semantic Parallelism & Chống Đồng tự đối):**
     * Khóa cứng cấm **Đồng tự đối** (loại bỏ chữ ở vị trí $i$ của Câu 3/5 khỏi cây Trie vị trí $i$ của Câu 4/6 để hai vế đối không bao giờ lặp nguyên chữ tại cùng cột).
     * Định hướng ngữ nghĩa sóng đôi từ Prompt của Khối 1 kết hợp chấm độ tương đồng Cosine trên cặp vector ngữ cảnh `768` chiều của `MultiTaskPhoBERT` tại từng cặp vị trí $i = 1..7$ (`slot_cosine`) và toàn câu (`line_cosine`).

---

## 3. Cấu trúc Thư mục Dự án

```text
Project/
├── src/
│   ├── duong_luat_features_and_rules.py   # Khối 2 & Luật: Multi-Task PhoBERT (BIO + POS N/V/A/O), Lexicon, Luật & Chấm Đối 3 chiều
│   ├── duong_luat_mask_and_decode.py      # Khối 1 & Khối 0: PhoGPT M1_qlora, Prefix-Trie POS/Tone Logit Fusion, 3D Reranking & MLM
│   ├── VNCOREALLUSER.py                   # Tự động cài đặt Java & khởi tạo VnCoreNLP đa nền tảng
│   └── VNCORE.py                          # Script kiểm thử nhanh VnCoreNLP
├── notebooks/
│   ├── Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb   # Notebook Google Colab tích hợp trọn vẹn cả 3 Khối & Đối 3 chiều (chạy ngay)
│   ├── NLP_That_Ngon_Bat_Cu_Full_Pipeline.ipynb    # Bản đồng bộ đầy đủ của Colab Pipeline
│   ├── PhoBERT_MultiTask_BIO_POS_Training.ipynb    # Notebook huấn luyện Multi-Task PhoBERT (9 nhãn BIO + 4 nhãn POS N/V/A/O)
│   ├── PhoBERT_BIO_FineTuning_Results.ipynb        # Notebook huấn luyện bản đơn nhiệm phobert-final ban đầu
│   ├── NLP_vần_BT.ipynb                            # Notebook gốc phân tích âm vị Vần & Bằng/Trắc
│   └── phogpt_finetuning/                          # Bộ 3 Notebook huấn luyện Khối 1 (PhoGPT-Poetry)
│       ├── 01_preprocess_poetry.ipynb              # Lọc nhiễu, MinHash LSH Dedup & lọc thủ công Google Sheets
│       ├── 02_build_instructions.ipynb             # Sinh ngược chỉ dẫn Dạng A/B/C bằng Qwen2.5-7B-Instruct
│       └── 03_train_and_eval_phogpt.ipynb          # Fine-tune QLoRA 4-bit PhoGPT-4B-Chat & đánh giá M0 vs M1
├── results/
│   ├── phobert_multitask_bio_pos_results.json      # Số liệu huấn luyện & Test metrics của phobert-multitask-final (BIO + POS)
│   ├── phobert_bio_training_results.json           # Số liệu huấn luyện bản đơn nhiệm phobert-final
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

1. Mở trực tiếp `notebooks/Colab_Sinh_Tho_That_Ngon_Bat_Cu_GPT.ipynb` trên [Google Colab](https://colab.research.google.com/) từ GitHub repo của nhóm.
2. Chọn **Runtime → Change runtime type → T4 GPU** (hoặc L4 / A100).
3. Chạy **Cell 1** để cài `transformers==4.48.3` và các thư viện → bấm **Runtime → Restart session** → chạy tiếp từ **Cell 2 đến Cell 8**:
   * Notebook tự động nạp trọng số đa nhiệm **`phobert-multitask-final`** (`BIO + POS N/V/A/O`) cùng dữ liệu `poems_clean_bio_pos_vncorenlp.jsonl` từ `/content/drive/MyDrive/phobert_tho`, và trọng số QLoRA **`M1_qlora/final_adapter`** từ `/content/drive/MyDrive/PhoGPT-Poetry/checkpoints/M1_qlora/final_adapter` (tự tải qua `gdown` nếu chạy trên tài khoản chưa gắn shortcut).
   * Sinh bài thơ **Thất ngôn bát cú Đường luật** hoàn chỉnh 8 câu × 7 chữ và xuất báo cáo kiểm định Niêm luật + Từ loại `N/V/A/O` + **Phép Đối 3 chiều (Đối Thanh, Đối Từ loại, Đối Ý nghĩa)** cho Câu 3–4 và Câu 5–6.
