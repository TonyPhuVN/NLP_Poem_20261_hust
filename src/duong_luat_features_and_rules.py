# -*- coding: utf-8 -*-
"""
Module 1 & 2: Trích xuất đặc trưng (Âm vị, Vần, Bằng/Trắc, POS Tagging, Từ láy, BIO Hán-Việt/Từ ghép)
và Xác định Luật + Khung Mặt Nạ Sẵn (Pre-Masking) cho thơ Thất Ngôn Bát Cú Đường Luật.

Kết hợp trực tiếp:
1. Code phân tích vần & bằng/trắc từ `NLP_vần_BT.ipynb` (đã sửa lỗi thanh chữ thứ 7 khi thủ cú
   bất nhập vận, bổ sung luật chống Hạ tam bình ở chữ thứ 5, chống trùng chữ vần, và chuẩn hóa vần `uy/quy`).
2. Code Fine-tuning & Inference mô hình Token Classification BIO (`bert-base-multilingual-cased` / `phobert-final`)
   trên tập dữ liệu `poems_40pct_word_bio_labeled.jsonl`.
3. VnCoreNLP POS Tagging & Word Segmentation (`VNCOREALLUSER.py`) kèm bộ nhận diện Từ láy tiếng Việt
   và cơ chế fallback thuần Python khi chạy trên môi trường không cài Java.
"""

from __future__ import annotations

import glob
import inspect
import json
import os
import platform
import re
import shutil
import unicodedata as ud
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


# ==============================================================================
# PHẦN 1A: PHÂN TÍCH ÂM VỊ, VẦN, THANH ĐIỆU & KHO ÂM TIẾT TIẾNG VIỆT
# (Kế thừa và nâng cấp trực tiếp từ `NLP_vần_BT.ipynb`)
# ==============================================================================

TONES: dict[str, str] = {
    "\u0300": "huyền",
    "\u0301": "sắc",
    "\u0309": "hỏi",
    "\u0303": "ngã",
    "\u0323": "nặng",
}
NAME_TO_TONE_MARK: dict[str, str] = {v: k for k, v in TONES.items()}
NAME_TO_TONE_MARK["ngang"] = ""

TONE_RE = re.compile("[" + "".join(TONES) + "]")
ONSET_RE = re.compile(
    r"^(ngh|ng|nh|ch|gh|gi|kh|ph|th|tr|qu|[bcdđghklmnpqrstvx])?(.*)$"
)

# Bảng gom nhóm nhãn POS VLSP2013 (VnCoreNLP) về nhóm thô phục vụ Luật Đối (Câu 3-4, 5-6)
COARSE_POS_MAP: dict[str, str] = {
    # Danh từ
    "N": "N",
    "Np": "N",
    "Nc": "N",
    "Nu": "N",
    "Ny": "N",
    "Nb": "N",
    # Động từ
    "V": "V",
    "Vb": "V",
    "Vy": "V",
    # Tính từ
    "A": "A",
    # Số từ & Định từ / Lượng từ
    "M": "NUM",
    "L": "NUM",
    # Giới từ
    "E": "E",
    # Đại từ
    "P": "P",
    # Phụ từ / Phó từ
    "R": "R",
    # Liên từ
    "C": "C",
    "Cc": "C",
}


def tach_tieng(cau: str) -> list[str]:
    """Tách câu thơ thành danh sách các tiếng (chữ cái tiếng Việt chuẩn NFC, viết thường)."""
    return re.findall(r"[^\W\d_]+", ud.normalize("NFC", cau).lower())


def tach_tieng_giu_hoa(cau: str) -> list[str]:
    """Tách câu thành các tiếng nhưng giữ nguyên chữ hoa/thường gốc."""
    return re.findall(r"[^\W\d_]+", ud.normalize("NFC", cau))


def phan_tich_tieng(tieng: str) -> dict[str, str]:
    """
    Nhận 1 tiếng tiếng Việt, trả về:
    - tieng: tiếng gốc (viết thường, NFC)
    - am_dau: phụ âm đầu
    - van_goc: phần vần đầy đủ sau khi tách âm đầu & dấu thanh (giữ âm đệm để kiểm tra láy)
    - van: vần hiệp thơ (đã lược âm đệm o/u và quy chuẩn i/y để so vần chính xác)
    - thanh: ngang | huyền | sắc | hỏi | ngã | nặng
    - bang_trac: 'B' (Bằng: ngang, huyền) | 'T' (Trắc: sắc, hỏi, ngã, nặng)
    """
    tieng_norm = ud.normalize("NFC", tieng.strip().lower())
    d = ud.normalize("NFD", tieng_norm)

    m = TONE_RE.search(d)
    thanh = TONES[m.group()] if m else "ngang"

    khong_dau = ud.normalize("NFC", TONE_RE.sub("", d))
    match = ONSET_RE.match(khong_dau)
    am_dau, van = match.groups() if match else ("", khong_dau)
    am_dau = am_dau or ""

    # Xử lý ngoại lệ phụ âm 'gi-' và 'qu-'
    if am_dau == "gi" and (
        van == "" or van[0] not in "aăâeoôơuưy" or van.startswith("ê")
    ):
        van = "i" + van  # gì -> i, gìn -> in, giếng -> iêng, giễu -> iêu
    if am_dau == "qu":
        if van.startswith("ô"):  # quốc -> uốc
            van = "u" + van
        elif van == "y":  # quy, quỳ, quý -> vần uy (hiệp với tùy, suy, thùy)
            van = "uy"

    van_goc = van

    # Bỏ âm đệm o/u khi so vần thơ (vd: hoa -> a hiệp với tà/nhà; xuân -> ân; thuyền -> yên -> iên)
    # Lưu ý: giữ nguyên vần mở 'uy' (tuy, suy, quy) để không lẫn với vần 'i' (đi, chi)
    if re.match(r"^(o[aăe]|u[âêơ]|uy(?=.))", van):
        van = van[1:]
    if van.startswith("y"):  # yên -> iên, quỳnh -> ynh -> inh, kỳ -> y -> i
        van = "i" + van[1:]

    return {
        "tieng": tieng_norm,
        "am_dau": am_dau,
        "van_goc": van_goc,
        "van": van,
        "thanh": thanh,
        "bang_trac": "B" if thanh in ("ngang", "huyền") else "T",
    }


def phan_tich_cau(cau: str) -> dict[str, Any]:
    """Phân tích 1 câu thơ 7 chữ (tương thích ngược 100% với `NLP_vần_BT.ipynb`)."""
    ts = [phan_tich_tieng(t) for t in tach_tieng(cau)]
    if len(ts) != 7:
        raise ValueError(f"Câu có {len(ts)} chữ, cần đúng 7: {cau!r}")
    return {
        "cac_tieng": ts,
        "mau_bt": "".join(t["bang_trac"] for t in ts),
        "van": ts[-1]["van"],
    }


# --- Danh sách vần chuẩn tiếng Việt để kiểm tra âm tiết hợp lệ & tạo kho âm tiết cho Prefix-Trie ---
STANDARD_VIETNAMESE_RIMES: tuple[str, ...] = (
    # Nguyên âm đơn & mở
    "a", "ai", "ao", "au", "ay", "ac", "ach", "am", "an", "ang", "anh", "ap", "at",
    "ăc", "ăm", "ăn", "ăng", "ăp", "ăt",
    "âc", "âm", "ân", "âng", "âp", "ât", "âu", "ây",
    "e", "eo", "ec", "em", "en", "eng", "ep", "et",
    "ê", "êch", "êm", "ên", "ênh", "êp", "êt", "êu",
    "i", "ia", "ich", "im", "in", "inh", "ip", "it", "iu",
    "iêc", "iêm", "iên", "iêng", "iêp", "iêt", "iêu",
    "o", "oi", "oc", "om", "on", "ong", "op", "ot",
    "oa", "oai", "oan", "oang", "oanh", "oao", "oay", "oac", "oat", "oăc", "oăm", "oăn", "oăng", "oăt",
    "oe", "oem", "oen", "oet", "oeo",
    "ô", "ôi", "ôc", "ôm", "ôn", "ông", "ôp", "ôt",
    "ơ", "ơi", "ơm", "ơn", "ơp", "ơt",
    "u", "ua", "ui", "uc", "um", "un", "ung", "up", "ut",
    "uân", "uâng", "uât", "uây", "uê", "uênh", "uêt",
    "uôc", "uôi", "uôm", "uôn", "uông", "uôt",
    "uy", "uya", "uyên", "uyêt", "uych", "uynh", "uyp", "uyt", "uyu",
    "ư", "ưa", "ưi", "ưc", "ưm", "ưn", "ưng", "ưt", "ưu",
    "ươc", "ươi", "ươm", "ươn", "ương", "ươp", "ươt", "ươu",
    "y", "yêm", "yên", "yêng", "yêt", "yêu",
)
VALID_RIME_SET: frozenset[str] = frozenset(STANDARD_VIETNAMESE_RIMES)
CHECKED_ENDINGS: tuple[str, ...] = ("ch", "c", "p", "t")
VALID_ONSETS: tuple[str, ...] = (
    "", "b", "c", "ch", "d", "đ", "g", "gh", "gi", "h", "k", "kh",
    "l", "m", "n", "ng", "ngh", "nh", "p", "ph", "qu", "r", "s", "t", "th", "tr", "v", "x",
)


def _dat_dau_thanh(rime: str, tone_name: str, modern_style: bool = False) -> str:
    """Đặt dấu thanh đúng vị trí nguyên âm chuẩn chính tả tiếng Việt."""
    mark = NAME_TO_TONE_MARK[tone_name]
    if not mark:
        return rime

    # 1. Nếu có 'ươ' -> luôn đặt dấu vào 'ơ' (vd: nước, người, sương)
    if "ươ" in rime:
        idx = rime.index("ơ")
        return ud.normalize("NFC", rime[: idx + 1] + mark + rime[idx + 1 :])

    # 2. Nếu có nguyên âm mang dấu phụ (ă, â, ê, ô, ơ, ư) -> đặt dấu vào nguyên âm đó
    for ch in ("ă", "â", "ê", "ô", "ơ", "ư"):
        if ch in rime:
            idx = rime.index(ch)
            return ud.normalize("NFC", rime[: idx + 1] + mark + rime[idx + 1 :])

    # 3. Chỉ gồm các nguyên âm thường (a, e, i, o, u, y)
    vowel_indices = [i for i, ch in enumerate(rime) if ch in "aeiouy"]
    if not vowel_indices:
        return rime
    if len(vowel_indices) == 1:
        idx = vowel_indices[0]
    elif len(vowel_indices) == 2:
        has_coda = vowel_indices[-1] < len(rime) - 1
        if has_coda:
            # Có phụ âm cuối (vd: toán, thoáng, quỳnh) -> đặt vào nguyên âm thứ 2
            idx = vowel_indices[1]
        elif rime in ("oa", "oe", "uy") and modern_style:
            idx = vowel_indices[1]  # kiểu mới: hoà, khoẻ, thuỷ
        else:
            idx = vowel_indices[0]  # kiểu truyền thống: hòa, khỏe, thủy, mãi, béo, núi
    else:
        # 3 nguyên âm (oai, oay, uya, uyu) -> đặt ở nguyên âm giữa
        idx = vowel_indices[1]

    return ud.normalize("NFC", rime[: idx + 1] + mark + rime[idx + 1 :])


def _ket_hop_hop_le(onset: str, rime: str) -> bool:
    """Kiểm tra luật kết hợp chính tả Âm đầu + Vần trong tiếng Việt."""
    first = rime[0]
    if onset in ("k", "gh", "ngh"):
        if onset == "k":
            return first in ("i", "e", "ê", "y") and not rime.startswith("yê")
        return first in ("i", "e", "ê")
    if onset in ("c", "g", "ng"):
        return first not in ("i", "e", "ê", "y")
    if onset == "p":
        # Tiếng Việt thuần hiếm âm đầu 'p' đơn trừ từ mượn (pin)
        return rime in ("in",)
    if onset == "qu":
        # 'qu' bản thân đã chứa âm đệm 'u' -> không ghép thêm vần bắt đầu bằng o, ô, ơ, u, ư (trừ quốc, quốt)
        if rime in ("ôc", "ôt"):
            return True
        if first in ("o", "ô", "ơ", "u", "ư"):
            return False
        if rime.startswith("iê"):
            return False  # viết là quyên, quyết thay vì quiên
        return True
    if onset == "gi":
        if first in ("i", "y"):
            return False
        return True
    if onset != "" and rime.startswith("y") and onset not in ("h", "k", "l", "m", "qu", "s", "t", "th", "v"):
        return False
    if onset not in ("", "qu", "h", "k", "l", "m", "s", "t", "th", "v") and rime == "y":
        return False
    if onset != "" and rime.startswith("yê") and onset != "qu":
        return False  # sau phụ âm (trừ qu) viết là iê (tiên, kiên), đứng một mình viết là yên, yêu
    if onset == "" and rime.startswith("iê"):
        return False  # đầu âm tiết không phụ âm viết là yê- (yên, yêu)
    return True


def is_valid_vietnamese_syllable(word: str) -> bool:
    """FSA kiểm tra một chuỗi có phải là 1 âm tiết tiếng Việt chuẩn hay không."""
    if not word or not re.fullmatch(r"[a-zA-ZÀ-ỹ]+", word):
        return False
    info = phan_tich_tieng(word)
    am_dau = info["am_dau"]
    van_goc = info["van_goc"]
    thanh = info["thanh"]

    if am_dau not in VALID_ONSETS:
        return False
    if van_goc not in VALID_RIME_SET:
        return False
    if van_goc.endswith(CHECKED_ENDINGS) and thanh not in ("sắc", "nặng"):
        return False
    return True


def build_standard_vietnamese_syllables(
    extra_texts: Optional[list[str]] = None,
    jsonl_path: Optional[str] = None,
) -> list[str]:
    """
    Xây dựng kho ~6.500+ âm tiết tiếng Việt hợp lệ phục vụ Constrained Decoding (Prefix-Trie)
    và Mask-Filling. Tự động bổ sung các âm tiết từ tập dữ liệu thơ (nếu có).
    """
    syllables: set[str] = set()

    # 1. Sinh tổ hợp Âm đầu + Vần + Thanh theo đúng luật âm vị học tiếng Việt
    for onset in VALID_ONSETS:
        for rime in STANDARD_VIETNAMESE_RIMES:
            if not _ket_hop_hop_le(onset, rime):
                continue
            is_checked = rime.endswith(CHECKED_ENDINGS)
            valid_tones = ("sắc", "nặng") if is_checked else ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")
            for t_name in valid_tones:
                syl = onset + _dat_dau_thanh(rime, t_name, modern_style=False)
                syllables.add(syl)
                if rime in ("oa", "oe", "uy"):
                    syllables.add(onset + _dat_dau_thanh(rime, t_name, modern_style=True))

    # Đặc biệt: âm tiết 'gì', 'gìn', 'giếng', 'giết', 'giễu'...
    for gi_base, allowed_tones in (
        ("gi", ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")),
        ("gin", ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")),
        ("giêng", ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")),
        ("giêu", ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")),
        ("giêt", ("sắc", "nặng")),
        ("giêc", ("sắc", "nặng")),
    ):
        for t_name in allowed_tones:
            if gi_base == "gi":
                syllables.add("g" + _dat_dau_thanh("i", t_name))
            elif gi_base == "gin":
                syllables.add("g" + _dat_dau_thanh("in", t_name))
            else:
                syllables.add("gi" + _dat_dau_thanh(gi_base[2:], t_name))

    # 2. Bổ sung âm tiết thực tế từ file JSONL của nhóm (nếu tồn tại)
    if jsonl_path and os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for w in row.get("words", []):
                    for s in tach_tieng(w):
                        if is_valid_vietnamese_syllable(s):
                            syllables.add(s)

    # 3. Bổ sung từ danh sách câu thơ mẫu truyền thêm
    if extra_texts:
        for txt in extra_texts:
            for s in tach_tieng(txt):
                if is_valid_vietnamese_syllable(s):
                    syllables.add(s)

    return sorted(syllables)


# ==============================================================================
# PHẦN 1B: KẾT HỢP CODE 2 (TOKEN CLASSIFICATION BIO: TỪ LÁY / HÁN VIỆT / POS)
#          VÀ VNCORENLP POS TAGGING + BỘ NHẬN DIỆN TỪ LÁY ÂM VỊ HỌC
# ==============================================================================

def train_bio_token_classifier(
    project_dir: str = "/content/drive/MyDrive/phobert_tho",
    data_path: Optional[str] = None,
    base_model_name: str = "bert-base-multilingual-cased",
    num_train_epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
) -> str:
    """
    Hàm huấn luyện mô hình gán nhãn chuỗi BIO (tích hợp từ Code 2 của bạn,
    đã bổ sung đầy đủ `numpy`, `evaluate` và tương thích mọi phiên bản `transformers`).
    Trả về đường dẫn thư mục `FINAL_DIR` chứa checkpoint tốt nhất và `label_list.json`.
    """
    import evaluate
    import numpy as np
    import torch
    from datasets import Dataset
    from sklearn.model_selection import GroupShuffleSplit
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    data_path = data_path or f"{project_dir}/poems_40pct_word_bio_labeled.jsonl"
    if os.path.exists(data_path):
        with open(data_path, encoding="utf-8") as f:
            examples = [json.loads(line) for line in f if line.strip()]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(
            splitter.split(examples, groups=[x["title"] for x in examples])
        )
        train_rows = [examples[i] for i in train_idx]
        test_rows = [examples[i] for i in test_idx]
    else:
        train_rows = [
            {"title": "sample_1", "words": ["trăng", "vàng"], "bio_labels": ["O", "O"]},
            {"title": "sample_3", "words": ["lom", "khom", "dưới", "núi"], "bio_labels": ["B-TL", "I-TL", "O", "O"]},
        ]
        test_rows = [
            {"title": "sample_2", "words": ["bóng", "sơn", "hà"], "bio_labels": ["O", "B-HV", "I-HV"]},
        ]

    unique_labels: set[str] = set()
    for row in train_rows + test_rows:
        unique_labels.update(row["bio_labels"])
    label_list = sorted(unique_labels)
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for label, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)

    def make_dataset(rows: list[dict[str, Any]]) -> Dataset:
        return Dataset.from_list(
            [
                {
                    "words": row["words"],
                    "ner_tags": [label2id[tag] for tag in row["bio_labels"]],
                }
                for row in rows
            ]
        )

    def tokenize_and_align(example: dict[str, Any]) -> dict[str, Any]:
        encoded = tokenizer(
            example["words"],
            is_split_into_words=True,
            truncation=True,
            max_length=256,
        )
        word_ids = encoded.word_ids()
        aligned = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                aligned.append(-100)
            elif wid != prev_wid:
                aligned.append(example["ner_tags"][wid])
            else:
                aligned.append(-100)
            prev_wid = wid
        encoded["labels"] = aligned
        return encoded

    train_ds = make_dataset(train_rows).map(tokenize_and_align)
    test_ds = make_dataset(test_rows).map(tokenize_and_align)

    model = AutoModelForTokenClassification.from_pretrained(
        base_model_name,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
    )

    seqeval = evaluate.load("seqeval")
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        pred_tags, true_tags = [], []
        for pred_row, label_row in zip(predictions, labels):
            pred_tags.append([label_list[p] for p, y in zip(pred_row, label_row) if y != -100])
            true_tags.append([label_list[y] for y in label_row if y != -100])
        result = seqeval.compute(predictions=pred_tags, references=true_tags)
        return {
            "precision": float(result["overall_precision"]),
            "recall": float(result["overall_recall"]),
            "f1": float(result["overall_f1"]),
            "accuracy": float(result["overall_accuracy"]),
        }

    # Hỗ trợ cả transformers cũ (evaluation_strategy, tokenizer) và mới (eval_strategy, processing_class)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_kw = {"eval_strategy": "epoch"} if "eval_strategy" in ta_params else {"evaluation_strategy": "epoch"}

    args = TrainingArguments(
        output_dir=f"{project_dir}/checkpoints",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=20,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        fp16=torch.cuda.is_available(),
        **eval_kw,
    )

    tr_params = inspect.signature(Trainer.__init__).parameters
    tok_kw = {"processing_class": tokenizer} if "processing_class" in tr_params else {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        **tok_kw,
    )

    trainer.train()
    trainer.evaluate()

    final_dir = f"{project_dir}/phobert-final"
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(f"{final_dir}/label_list.json", "w", encoding="utf-8") as f:
        json.dump(label_list, f, ensure_ascii=False, indent=2)

    return final_dir


class BIOTokenClassifier:
    """
    Wrapper suy luận (Inference) cho mô hình Token Classification BIO đã fine-tune ở Code 2
    (`phobert-final` + `label_list.json`). Ánh xạ chính xác nhãn dự đoán về từng tiếng trong câu 7 chữ.
    """

    def __init__(self, model_dir: str, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

        label_json = os.path.join(model_dir, "label_list.json")
        if os.path.exists(label_json):
            with open(label_json, encoding="utf-8") as f:
                self.label_list: list[str] = json.load(f)
        else:
            id2label = self.model.config.id2label
            self.label_list = [id2label[i] for i in range(len(id2label))]

    def predict_syllable_tags(self, syllables: list[str]) -> list[str]:
        """Dự đoán đúng `len(syllables)` nhãn BIO cho danh sách các tiếng đầu vào."""
        import torch

        if not syllables:
            return []
        encoded = self.tokenizer(
            syllables,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        word_ids = encoded.word_ids(batch_index=0)
        inputs = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits[0]  # [seq_len, num_labels]
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()

        tags = ["O"] * len(syllables)
        seen_wids: set[int] = set()
        for tok_idx, wid in enumerate(word_ids):
            if wid is not None and wid not in seen_wids and wid < len(syllables):
                tags[wid] = self.label_list[pred_ids[tok_idx]]
                seen_wids.add(wid)
        return tags


class VnCoreNLPWrapper:
    """
    Tích hợp VnCoreNLP (`wseg`, `pos`) từ `VNCOREALLUSER.py` để tách từ ghép/từ láy và gán nhãn POS.
    Tự động tìm JAVA_HOME & thư mục `vncorenlp_model` không chứa dấu cách.
    """

    def __init__(self, save_dir: Optional[str] = None, auto_download: bool = False):
        self._setup_java()
        import py_vncorenlp

        self.save_dir = save_dir or self._find_safe_model_dir()
        jar_file = os.path.join(self.save_dir, "VnCoreNLP-1.2.jar")
        if not os.path.exists(jar_file):
            if auto_download:
                os.makedirs(self.save_dir, exist_ok=True)
                py_vncorenlp.download_model(save_dir=self.save_dir)
            else:
                raise FileNotFoundError(
                    f"Không tìm thấy VnCoreNLP tại '{self.save_dir}'. Truyền auto_download=True để tự tải."
                )

        cwd = os.getcwd()
        try:
            self.model = py_vncorenlp.VnCoreNLP(
                annotators=["wseg", "pos"], save_dir=self.save_dir
            )
        finally:
            os.chdir(cwd)

    @staticmethod
    def _setup_java() -> None:
        java_home = os.environ.get("JAVA_HOME")
        if not (java_home and os.path.exists(java_home)):
            java_exec = shutil.which("java")
            if java_exec:
                cand = str(Path(os.path.realpath(java_exec)).resolve().parent.parent)
                if os.path.exists(os.path.join(cand, "bin")):
                    java_home = cand
            if not java_home:
                patterns = [
                    r"C:\Program Files\Eclipse Adoptium\jdk-*",
                    r"C:\Program Files\Java\jdk*",
                    r"C:\Program Files\Microsoft\jdk-*",
                    "/usr/lib/jvm/java-*",
                    "/Library/Java/JavaVirtualMachines/*.jdk/Contents/Home",
                    str(Path.home() / ".jdk" / "jdk-*"),
                ]
                for pat in patterns:
                    matches = sorted(glob.glob(pat), reverse=True)
                    if matches:
                        java_home = matches[0]
                        break
        if java_home and os.path.exists(java_home):
            java_home = java_home.rstrip("\\/")
            os.environ["JAVA_HOME"] = java_home
            os.environ["PATH"] = (
                os.path.join(java_home, "bin")
                + os.pathsep
                + os.path.join(java_home, "bin", "server")
                + os.pathsep
                + os.environ.get("PATH", "")
            )

    @staticmethod
    def _find_safe_model_dir() -> str:
        candidates = []
        if platform.system() == "Windows":
            drive = os.path.splitdrive(os.getcwd())[0] or "D:"
            candidates.extend([os.path.join(drive + os.sep, "vncorenlp_model"), r"D:\vncorenlp_model", r"C:\vncorenlp_model"])
        else:
            candidates.extend(["/content/vncorenlp_model", "/tmp/vncorenlp_model"])
        home_cand = str(Path.home() / "vncorenlp_model")
        if " " not in home_cand:
            candidates.append(home_cand)

        for p in candidates:
            if os.path.exists(os.path.join(p, "VnCoreNLP-1.2.jar")):
                return p
        return candidates[0]

    def annotate_7_syllables(self, clean_line: str) -> list[tuple[str, str, str]]:
        """
        Trả về danh sách `[(syllable_lower, raw_pos, word_bio)]` cho từng tiếng trong câu.
        `word_bio` là 'B' (bắt đầu từ) hoặc 'I' (tiếng tiếp theo trong từ ghép/từ láy).
        """
        output = self.model.annotate_text(clean_line)
        aligned: list[tuple[str, str, str]] = []
        for sent in output.values():
            for tok in sent:
                if tok["posTag"] == "CH":
                    continue
                parts = [s for s in tach_tieng(tok["wordForm"]) if s]
                for idx, syl in enumerate(parts):
                    aligned.append((syl, tok["posTag"], "B" if idx == 0 else "I"))
        return aligned


# --- Bộ nhận diện Từ láy âm vị học & Từ điển POS cơ bản (dùng kết hợp hoặc fallback) ---

# Một số cặp ghép đẳng lập dễ trùng âm đầu nhưng KHÔNG phải từ láy (để tránh bắt nhầm khi không có model BIO)
NON_REDUP_COMPOUNDS: frozenset[str] = frozenset(
    {
        "cỏ_cây", "núi_non", "non_nước", "sông_suối", "trăng_trời", "mây_mưa",
        "hoa_hồng", "đất_đai", "nhà_nước", "con_cái", "cha_chú", "anh_em",
        "đi_đứng", "ăn_ở", "buôn_bán", "học_hành", "tình_tứ", "mặt_mũi",
    }
)

# Từ điển POS cơ bản cho thơ Đường luật khi chạy môi trường không có VnCoreNLP
FALLBACK_LEXICON_POS: dict[str, str] = {
    # Giới từ / Phương vị từ (E)
    "dưới": "E", "trên": "E", "bên": "E", "trong": "E", "ngoài": "E", "giữa": "E",
    "trước": "E", "sau": "E", "tới": "E", "đến": "E", "về": "E", "qua": "E",
    "theo": "E", "với": "E", "ở": "E", "tại": "E", "từ": "E",
    # Số từ & Lượng từ (NUM)
    "một": "NUM", "hai": "NUM", "ba": "NUM", "bốn": "NUM", "năm": "NUM",
    "sáu": "NUM", "bảy": "NUM", "tám": "NUM", "chín": "NUM", "mười": "NUM",
    "trăm": "NUM", "nghìn": "NUM", "ngàn": "NUM", "vạn": "NUM",
    "vài": "NUM", "mấy": "NUM", "mỗi": "NUM", "mọi": "NUM", "những": "NUM", "các": "NUM",
    # Đại từ (P)
    "ta": "P", "tôi": "P", "mình": "P", "ai": "P", "đâu": "P", "nào": "P", "ấy": "P",
    # Phó từ (R)
    "đã": "R", "đang": "R", "sẽ": "R", "vẫn": "R", "còn": "R", "cũng": "R",
    "chẳng": "R", "không": "R", "chưa": "R", "hơi": "R", "rất": "R", "lắm": "R",
    # Động từ phổ biến trong thơ (V)
    "bước": "V", "chen": "V", "nhớ": "V", "thương": "V", "đau": "V", "mỏi": "V",
    "dừng": "V", "đứng": "V", "nhìn": "V", "ngắm": "V", "trông": "V", "nghe": "V",
    "bay": "V", "rơi": "V", "chảy": "V", "trôi": "V", "buôn": "V", "bán": "V",
    "nuôi": "V", "ăn": "V", "gợn": "V", "tựa": "V", "buông": "V", "reo": "V",
    # Tính từ phổ biến trong thơ (A)
    "lạnh": "A", "lẽo": "A", "xanh": "A", "biếc": "A", "vàng": "A", "đỏ": "A",
    "trắng": "A", "đen": "A", "bé": "A", "nhỏ": "A", "to": "A", "lớn": "A",
    "cao": "A", "sâu": "A", "xa": "A", "gần": "A", "vắng": "A", "đông": "A",
    "buồn": "A", "vui": "A", "riêng": "A", "chung": "A", "xế": "A", "tà": "A",
    # Danh từ phổ biến trong thơ (N)
    "ao": "N", "thu": "N", "nước": "N", "chiếc": "N", "thuyền": "N", "câu": "N",
    "sóng": "N", "làn": "N", "lá": "N", "gió": "N", "tầng": "N", "mây": "N",
    "trời": "N", "ngõ": "N", "trúc": "N", "khách": "N", "gối": "N", "cần": "N",
    "cá": "N", "bèo": "N", "đèo": "N", "ngang": "N", "bóng": "N", "cỏ": "N",
    "cây": "N", "đá": "N", "hoa": "N", "núi": "N", "tiều": "N", "chú": "N",
    "sông": "N", "chợ": "N", "nhà": "N", "lòng": "N", "con": "N", "quốc": "N",
    "miệng": "N", "cái": "N", "gia": "N", "chân": "N", "non": "N", "mảnh": "N",
    "tình": "N", "trăng": "N", "sơn": "N", "hà": "N", "đêm": "N", "chiều": "N",
}


def detect_tu_lay_pair(tieng_1: str, tieng_2: str, is_segmented_word: bool = True) -> Optional[str]:
    """
    Kiểm tra 2 tiếng liên tiếp có tạo thành Từ láy tiếng Việt hay không:
    - 'lay_toan_bo': giống cả âm đầu và vần gốc (vd: xanh xanh, quốc quốc, gia gia, thăm thẳm, đo đỏ)
    - 'lay_van': khác âm đầu nhưng trùng vần (vd: lom khom, lác đác, tẻo teo, eo sèo, bâng khuâng, lôi thôi)
    - 'lay_am': trùng âm đầu (khác rỗng), khác vần (vd: lạnh lẽo, lặn lội, mênh mông, hờ hững)
      * Lưu ý: láy âm đầu chỉ kích hoạt khi 2 tiếng đã được tách là 1 từ đôi (`is_segmented_word=True`)
        và không nằm trong tập từ ghép đẳng lập (`NON_REDUP_COMPOUNDS`).
    """
    p1, p2 = phan_tich_tieng(tieng_1), phan_tich_tieng(tieng_2)
    pair_key = f"{p1['tieng']}_{p2['tieng']}"
    if pair_key in NON_REDUP_COMPOUNDS:
        return None

    # 1. Láy toàn bộ (kể cả biến thanh hoặc biến âm cuối m/p, n/t, ng/c như đèm đẹp, tôn tốt)
    if p1["am_dau"] == p2["am_dau"] and p1["van_goc"] == p2["van_goc"]:
        return "lay_toan_bo"

    # 2. Láy vần (rất đặc trưng trong thơ Đường luật: lom khom, lác đác, tẻo teo, eo sèo, lững thững)
    if p1["am_dau"] != p2["am_dau"] and p1["van"] == p2["van"] and len(p1["van"]) >= 2:
        # Nếu chưa có word segmenter thì ưu tiên cặp có ít nhất 1 tiếng từ láy hoặc cùng nhóm thanh điệu
        if is_segmented_word or (p1["bang_trac"] == p2["bang_trac"]):
            return "lay_van"

    # 3. Láy âm đầu (cần xác nhận là 1 từ 2 âm tiết từ VnCoreNLP hoặc model BIO)
    if is_segmented_word and p1["am_dau"] != "" and p1["am_dau"] == p2["am_dau"] and p1["van_goc"] != p2["van_goc"]:
        return "lay_am"

    return None


# ==============================================================================
# PHẦN 1C: MODULE HỢP NHẤT `PoetryFeatureExtractor` (7 TIẾNG / CÂU)
# ==============================================================================

@dataclass
class SyllableFeature:
    index: int              # Vị trí tiếng trong câu: 1..7
    tieng: str              # Âm tiết chữ thường (vd: 'lom')
    am_dau: str             # Phụ âm đầu (vd: 'l')
    van: str                # Vần thơ đã chuẩn hóa (vd: 'om')
    thanh: str              # Tên thanh: ngang, huyền, sắc, hỏi, ngã, nặng
    bang_trac: str          # 'B' hoặc 'T'
    pos: str = "ANY"        # Nhãn POS nhóm thô: N, V, A, E, NUM, P, R, C, ANY
    pos_raw: str = "ANY"    # Nhãn POS chi tiết gốc từ VnCoreNLP
    word_bio: str = "B"     # Biên từ: 'B' (đầu từ) | 'I' (tiếng trong từ ghép/từ láy)
    special_bio: str = "O"  # Nhãn từ model BIO Code 2 (vd: B-TL, I-TL, B-HV, I-HV, O)
    is_tu_lay: bool = False # Có thuộc từ láy hay không
    tu_lay_type: Optional[str] = None  # lay_toan_bo | lay_van | lay_am


@dataclass
class LineAnalysis:
    raw_text: str
    syllables: list[SyllableFeature]
    mau_bt: str
    van_cuoi: str

    def format_table(self) -> str:
        """In bảng đặc trưng 7 chữ khớp với sơ đồ `Từ | Vần | Loại từ | BIO/Từ láy | B/T`."""
        header = (
            f"{'VT':<4} | {'Tiếng':<10} | {'Vần':<7} | {'POS':<6} | "
            f"{'Biên':<5} | {'Nhãn BIO':<9} | {'Từ láy':<12} | {'B/T':<3}"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for s in self.syllables:
            tl = s.tu_lay_type or ("có" if s.is_tu_lay else "-")
            rows.append(
                f"{s.index:<4} | {s.tieng:<10} | {s.van:<7} | {s.pos:<6} | "
                f"{s.word_bio:<5} | {s.special_bio:<9} | {tl:<12} | {s.bang_trac:<3}"
            )
        return "\n".join(rows)


class PoetryFeatureExtractor:
    """
    Bộ trích xuất đặc trưng hợp nhất cho câu thơ 7 chữ:
    - Luôn chạy phân tích Vần & Bằng/Trắc (Code 1).
    - Nếu có `bio_model_dir` (Code 2: `phobert-final`), chạy mô hình TokenClassification để lấy nhãn BIO.
    - Nếu có `VnCoreNLP`, chạy tách từ (`wseg`) + gán nhãn từ loại (`pos`).
    - Kết hợp phân tích âm vị học để xác định Từ láy (`is_tu_lay`, `B-TL`/`I-TL`).
    """

    REDUP_LABEL_KEYS = ("TL", "LAY", "REDUP", "TULAY")

    def __init__(
        self,
        bio_model_dir: Optional[str] = None,
        use_vncorenlp: bool = True,
        vncorenlp_dir: Optional[str] = None,
        auto_download_vncorenlp: bool = False,
        device: Optional[str] = None,
    ):
        self.bio_classifier: Optional[BIOTokenClassifier] = None
        if bio_model_dir and os.path.exists(bio_model_dir):
            self.bio_classifier = BIOTokenClassifier(bio_model_dir, device=device)

        self.vncorenlp: Optional[VnCoreNLPWrapper] = None
        if use_vncorenlp:
            try:
                self.vncorenlp = VnCoreNLPWrapper(
                    save_dir=vncorenlp_dir,
                    auto_download=auto_download_vncorenlp,
                )
            except Exception as exc:
                print(f"[Lưu ý] Chưa nạp VnCoreNLP ({exc}); chuyển sang chế độ POS từ điển & âm vị học.")

    def extract(self, cau: str, require_7_syllables: bool = True) -> LineAnalysis:
        tieng_list = tach_tieng(cau)
        if require_7_syllables and len(tieng_list) != 7:
            raise ValueError(f"Câu thơ cần đúng 7 chữ, hiện có {len(tieng_list)} chữ: {cau!r}")

        phon_list = [phan_tich_tieng(t) for t in tieng_list]
        n = len(phon_list)

        # 1. POS & Word boundary từ VnCoreNLP (nếu có)
        raw_pos_list = ["ANY"] * n
        coarse_pos_list = ["ANY"] * n
        word_bio_list = ["B"] * n

        if self.vncorenlp is not None and n > 0:
            clean_text = " ".join(tach_tieng_giu_hoa(cau))
            annotated = self.vncorenlp.annotate_7_syllables(clean_text)
            if len(annotated) == n:
                for i, (_, r_pos, w_bio) in enumerate(annotated):
                    raw_pos_list[i] = r_pos
                    coarse_pos_list[i] = COARSE_POS_MAP.get(r_pos, "ANY")
                    word_bio_list[i] = w_bio

        # Fallback từ điển POS nếu chưa có VnCoreNLP
        if all(p == "ANY" for p in coarse_pos_list):
            for i, p in enumerate(phon_list):
                coarse_pos_list[i] = FALLBACK_LEXICON_POS.get(p["tieng"], "ANY")
                raw_pos_list[i] = coarse_pos_list[i]

        # 2. Nhãn BIO đặc biệt từ mô hình Fine-tuned ở Code 2 (nếu đã nạp checkpoint)
        special_bio_list = ["O"] * n
        if self.bio_classifier is not None and n > 0:
            special_bio_list = self.bio_classifier.predict_syllable_tags(tieng_list)
            for i, tag in enumerate(special_bio_list):
                if tag.startswith("I-"):
                    word_bio_list[i] = "I"
                elif tag.startswith("B-"):
                    # Nếu model BIO huấn luyện trực tiếp nhãn POS (vd B-N, B-V, B-A)
                    suffix = tag[2:]
                    if coarse_pos_list[i] == "ANY" and suffix in COARSE_POS_MAP:
                        coarse_pos_list[i] = COARSE_POS_MAP[suffix]

        # 3. Xác định Từ láy (kết hợp cả nhãn model BIO lẫn phân tích âm vị học 2 tiếng liền kề)
        is_tu_lay_list = [False] * n
        tu_lay_type_list: list[Optional[str]] = [None] * n

        # 3a. Kiểm tra từ nhãn model BIO trước
        for i, tag in enumerate(special_bio_list):
            upper_tag = tag.upper()
            if any(k in upper_tag for k in self.REDUP_LABEL_KEYS):
                is_tu_lay_list[i] = True
                tu_lay_type_list[i] = "model_bio"

        # 3b. Phân tích âm vị học các cặp từ ghép 2 tiếng (hoặc cặp láy vần/láy toàn bộ rõ ràng)
        i = 0
        while i < n - 1:
            is_seg_pair = (word_bio_list[i] == "B" and word_bio_list[i + 1] == "I")
            has_vncore = self.vncorenlp is not None
            # Nếu không có VnCoreNLP, cho phép bắt cặp láy toàn bộ hoặc láy vần tự động
            tl_type = detect_tu_lay_pair(
                tieng_list[i],
                tieng_list[i + 1],
                is_segmented_word=(is_seg_pair if has_vncore else False),
            )
            if tl_type is not None:
                is_tu_lay_list[i] = True
                is_tu_lay_list[i + 1] = True
                tu_lay_type_list[i] = tu_lay_type_list[i] or tl_type
                tu_lay_type_list[i + 1] = tu_lay_type_list[i + 1] or tl_type
                if not has_vncore:
                    word_bio_list[i] = "B"
                    word_bio_list[i + 1] = "I"
                if special_bio_list[i] == "O" and special_bio_list[i + 1] == "O":
                    special_bio_list[i] = "B-TL"
                    special_bio_list[i + 1] = "I-TL"
                # Từ láy tiếng Việt đa số đóng vai trò Tính từ / Vị từ miêu tả nếu POS còn trống
                if coarse_pos_list[i] == "ANY" and coarse_pos_list[i + 1] == "ANY":
                    coarse_pos_list[i] = "A"
                    coarse_pos_list[i + 1] = "A"
                i += 2
                continue
            i += 1

        syllables = [
            SyllableFeature(
                index=idx + 1,
                tieng=phon_list[idx]["tieng"],
                am_dau=phon_list[idx]["am_dau"],
                van=phon_list[idx]["van"],
                thanh=phon_list[idx]["thanh"],
                bang_trac=phon_list[idx]["bang_trac"],
                pos=coarse_pos_list[idx],
                pos_raw=raw_pos_list[idx],
                word_bio=word_bio_list[idx],
                special_bio=special_bio_list[idx],
                is_tu_lay=is_tu_lay_list[idx],
                tu_lay_type=tu_lay_type_list[idx],
            )
            for idx in range(n)
        ]

        return LineAnalysis(
            raw_text=cau.strip(),
            syllables=syllables,
            mau_bt="".join(s.bang_trac for s in syllables),
            van_cuoi=syllables[-1].van if syllables else "",
        )


# ==============================================================================
# PHẦN 2: LUẬT THẤT NGÔN BÁT CÚ ĐƯỜNG LUẬT & BỘ TẠO MASK SẴN (PRE-MASKING)
# ==============================================================================

# Quy tắc Niêm - Đối chuẩn của 8 câu Thất ngôn bát cú Đường luật:
# Câu 1, 4, 5, 8 cùng nhóm thanh (True); Câu 2, 3, 6, 7 đối nhóm thanh với Câu 1 (False)
GIONG_CAU_1: tuple[bool, ...] = (True, False, False, True, True, False, False, True)


def dao_thanh(bt: str) -> str:
    return "T" if bt == "B" else "B"


@dataclass
class SlotConstraint:
    """Ràng buộc cho 1 vị trí tiếng (1..7) trong câu thơ Thất ngôn bát cú."""
    index: int                           # 1..7
    bang_trac: str = "ANY"               # 'B', 'T', hoặc 'ANY'
    van: Optional[str] = None            # Bắt buộc hiệp vần này (ở vị trí 7 câu gieo vần)
    forbid_van: Optional[str] = None     # Cấm lạc vận ở vị trí 7 các câu không gieo vần (3, 5, 7)
    forbidden_words: set[str] = field(default_factory=set)  # Cấm trùng chữ vần đã gieo ở câu trước
    pos: str = "ANY"                     # Ràng buộc Đối từ loại (bật ở Câu 4 và Câu 6)
    word_bio: str = "ANY"                # Ràng buộc Đối biên từ 'B'/'I' (Câu 4 và Câu 6)
    special_bio: str = "ANY"             # Ràng buộc Đối từ láy / Hán Việt (vd: B-TL, I-TL, B-HV, I-HV)
    require_tu_lay: bool = False         # True nếu vị trí này thuộc cặp từ láy cần đối ở Câu 4 / 6

    def check_syllable(self, syl: str) -> list[str]:
        """Kiểm tra 1 âm tiết đơn lẻ đối với các ràng buộc cứng cấp âm tiết (B/T, Vần, Cấm trùng)."""
        errs: list[str] = []
        p = phan_tich_tieng(syl)
        if self.bang_trac in ("B", "T") and p["bang_trac"] != self.bang_trac:
            errs.append(f"sai B/T (cần {self.bang_trac}, hiện là {p['bang_trac']})")
        if self.van and p["van"] != self.van:
            errs.append(f"lệch vần (cần '{self.van}', hiện là '{p['van']}')")
        if self.forbid_van and p["van"] == self.forbid_van:
            errs.append(f"lạc vận (vị trí không gieo vần nhưng trùng vần '{self.forbid_van}')")
        if p["tieng"] in self.forbidden_words:
            errs.append(f"trùng chữ vần đã dùng ('{p['tieng']}')")
        return errs


def luat_cau(cau_1: str, i: int, tranh_tam_binh: bool = True) -> dict[str, Any]:
    """
    Hàm tương thích ngược với `NLP_vần_BT.ipynb` (đã sửa lỗi `t7` khi Câu 1 không nhập vận
    và bổ sung khóa chữ thứ 5 tránh lỗi Hạ tam bình B-B-B).
    """
    if not (1 <= i <= 8):
        raise ValueError(f"Số thứ tự câu i phải từ 1..8, nhận được: {i}")
    c1 = phan_tich_cau(cau_1)
    a = c1["mau_bt"][1]                  # Thanh chữ thứ 2 của câu 1 quyết định Luật Bằng / Trắc
    t7_c1 = c1["mau_bt"][6]              # Thanh chữ thứ 7 của câu 1 quyết định Thủ cú nhập vận hay không
    nhap_van = (t7_c1 == "B")

    x = a if GIONG_CAU_1[i - 1] else dao_thanh(a)
    co_van = (i in (1, 2, 4, 6, 8)) if nhap_van else (i in (2, 4, 6, 8))
    t7 = "B" if co_van else "T"

    bt_rule: dict[int, str] = {2: x, 4: dao_thanh(x), 6: x, 7: t7}
    # Luật cấm Hạ tam bình: nếu chữ 6 = B và chữ 7 = B -> chữ 5 bắt buộc phải là T
    if tranh_tam_binh and bt_rule[6] == "B" and bt_rule[7] == "B":
        bt_rule[5] = "T"

    return {
        "bang_trac": bt_rule,
        "van": (c1["van"] if nhap_van else None) if co_van else None,
        "nhap_van_cau_1": nhap_van,
    }


def kiem_tra(cau_1: str, cau: str, i: int, tranh_tam_binh: bool = True) -> list[str]:
    """Kiểm tra câu thứ `i` so với luật suy từ `cau_1` (danh sách rỗng = hợp lệ 100%)."""
    p = phan_tich_cau(cau)
    l = luat_cau(cau_1, i, tranh_tam_binh=tranh_tam_binh)
    loi = [
        f"chữ {k} phải {v} (hiện là {p['mau_bt'][k - 1]})"
        for k, v in sorted(l["bang_trac"].items())
        if p["mau_bt"][k - 1] != v
    ]
    if l["van"] and p["van"] != l["van"]:
        loi.append(f"lệch vần: '{p['van']}' != '{l['van']}'")
    if i > 1 and l["van"] and p["cac_tieng"][-1]["tieng"] == phan_tich_cau(cau_1)["cac_tieng"][-1]["tieng"]:
        loi.append(f"trùng chữ vần với câu 1: '{p['cac_tieng'][-1]['tieng']}'")
    return loi


class DuongLuatRuleEngine:
    """
    Bộ quản lý trạng thái Luật & Sinh Khung Mặt Nạ (Pre-Masking) cho cả bài Thất Ngôn Bát Cú Đường Luật.
    Hỗ trợ:
    1. Khởi tạo sẵn khung Luật/Mask ngay từ đầu (`luat_ban_dau='B'|'T'`, `van_ban_dau=...`) để nạp vào GPT.
    2. Cập nhật động sau từng câu (`register_line`) qua `PoetryFeatureExtractor`:
       - Sau Câu 1: tự động chốt Luật Bằng/Trắc + Vần (nếu Câu 1 nhập vận).
       - Sau Câu 2: chốt Vần (nếu Câu 1 bất nhập vận) & cập nhật danh sách chữ vần đã dùng.
       - Sau Câu 3: trích xuất cấu trúc POS + Biên từ + Từ láy/Hán Việt để làm khuôn Đối cho Câu 4.
       - Sau Câu 5: trích xuất cấu trúc POS + Biên từ + Từ láy/Hán Việt để làm khuôn Đối cho Câu 6.
    """

    def __init__(
        self,
        extractor: Optional[PoetryFeatureExtractor] = None,
        luat_ban_dau: str = "B",             # 'B' (Luật Bằng - chữ 2 câu 1 là B) hoặc 'T' (Luật Trắc)
        van_ban_dau: Optional[str] = None,   # Vần Bằng mong muốn (vd: 'eo', 'a', 'ông'...), None = để GPT tự chọn ở câu 1
        nhap_van_cau_1: bool = True,         # Câu 1 gieo vần Bằng luôn (5 vần: 1, 2, 4, 6, 8) - chuẩn phổ biến nhất
        tranh_tam_binh: bool = True,         # Chống lỗi B-B-B ở vị trí 5-6-7
        tranh_lac_van: bool = True,          # Chống câu 3, 5, 7 vô tình trùng vần chính
    ):
        if luat_ban_dau not in ("B", "T"):
            raise ValueError("luat_ban_dau phải là 'B' hoặc 'T'")
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.luat_chinh: str = luat_ban_dau
        self.target_van: Optional[str] = phan_tich_tieng(van_ban_dau)["van"] if van_ban_dau and len(van_ban_dau) > 0 and van_ban_dau not in VALID_RIME_SET else van_ban_dau
        self.nhap_van_cau_1: bool = nhap_van_cau_1
        self.tranh_tam_binh: bool = tranh_tam_binh
        self.tranh_lac_van: bool = tranh_lac_van

        self.lines: dict[int, LineAnalysis] = {}
        self.used_rhyme_words: set[str] = set()

    def reset(self) -> None:
        self.lines.clear()
        self.used_rhyme_words.clear()

    def register_line(self, line_idx: int, cau: str) -> LineAnalysis:
        """Phân tích câu thơ thứ `line_idx` (1..8) vừa có và cập nhật trạng thái luật toàn bài."""
        if not (1 <= line_idx <= 8):
            raise ValueError("line_idx phải nằm trong 1..8")
        analysis = self.extractor.extract(cau, require_7_syllables=True)
        self.lines[line_idx] = analysis

        if line_idx == 1:
            # Chốt Luật Bằng / Trắc theo chữ thứ 2 của Câu 1
            self.luat_chinh = analysis.syllables[1].bang_trac
            if analysis.syllables[6].bang_trac == "B":
                self.nhap_van_cau_1 = True
                self.target_van = analysis.van_cuoi
                self.used_rhyme_words.add(analysis.syllables[6].tieng)
            else:
                self.nhap_van_cau_1 = False
        elif line_idx == 2:
            if self.target_van is None and analysis.syllables[6].bang_trac == "B":
                self.target_van = analysis.van_cuoi
            if analysis.syllables[6].bang_trac == "B":
                self.used_rhyme_words.add(analysis.syllables[6].tieng)
        elif line_idx in (4, 6, 8):
            self.used_rhyme_words.add(analysis.syllables[6].tieng)

        return analysis

    def get_line_constraints(self, line_idx: int) -> list[SlotConstraint]:
        """Sinh danh sách đúng 7 `SlotConstraint` cho câu thứ `line_idx` (1..8)."""
        if not (1 <= line_idx <= 8):
            raise ValueError("line_idx phải từ 1..8")

        x = self.luat_chinh if GIONG_CAU_1[line_idx - 1] else dao_thanh(self.luat_chinh)
        rhyming_lines = (1, 2, 4, 6, 8) if self.nhap_van_cau_1 else (2, 4, 6, 8)
        co_van = line_idx in rhyming_lines
        t7 = "B" if co_van else "T"

        tone_map: dict[int, str] = {
            1: "ANY",
            2: x,
            3: "ANY",
            4: dao_thanh(x),
            5: "ANY",
            6: x,
            7: t7,
        }
        if self.tranh_tam_binh and tone_map[6] == "B" and tone_map[7] == "B":
            tone_map[5] = "T"

        # Kiểm tra cặp câu Đối: Câu 4 đối với Câu 3 (liên Thực), Câu 6 đối với Câu 5 (liên Luận)
        parallel_source: Optional[LineAnalysis] = None
        if line_idx == 4 and 3 in self.lines:
            parallel_source = self.lines[3]
        elif line_idx == 6 and 5 in self.lines:
            parallel_source = self.lines[5]

        # Tránh tự cấm chữ vần của chính câu đó nếu đang kiểm tra lại câu đã đăng ký
        own_rhyme_word = self.lines[line_idx].syllables[6].tieng if line_idx in self.lines else None
        forbid_words = {w for w in self.used_rhyme_words if w != own_rhyme_word}

        constraints: list[SlotConstraint] = []
        for pos_1based in range(1, 8):
            c = SlotConstraint(
                index=pos_1based,
                bang_trac=tone_map[pos_1based],
                van=(self.target_van if (pos_1based == 7 and co_van) else None),
                forbid_van=(
                    self.target_van
                    if (pos_1based == 7 and not co_van and self.tranh_lac_van and self.target_van)
                    else None
                ),
                forbidden_words=(forbid_words if (pos_1based == 7 and co_van) else set()),
            )
            if parallel_source is not None:
                src_syl = parallel_source.syllables[pos_1based - 1]
                c.pos = src_syl.pos
                c.word_bio = src_syl.word_bio
                c.special_bio = src_syl.special_bio if src_syl.special_bio != "O" else "ANY"
                c.require_tu_lay = src_syl.is_tu_lay
            constraints.append(c)

        return constraints

    @staticmethod
    def render_charpoet_mask(constraints: list[SlotConstraint], level: int = 3) -> str:
        """
        Biểu diễn mặt nạ 7 chữ theo phong cách Typed Mask (mở rộng từ `[M]` của bài báo CharPoet):
        - level=1: Chỉ gắn nhãn Thanh điệu B/T và Vần (vd: `[M] [T] [M] [B] [M] [T] [B:vần=eo]`)
        - level=2: Thêm dấu nối biên từ ghép/từ láy `_` (vd: `[M]_[T] [M] [B] [M] [T] [B:vần=eo]`)
        - level=3: Đầy đủ Thanh + Từ loại (POS) + Từ láy/Hán Việt + Vần cho các cặp câu Đối (4 & 6)
        """
        slots: list[str] = []
        for c in constraints:
            head = c.bang_trac if c.bang_trac in ("B", "T") else "M"
            attrs = [head]
            if level >= 3:
                if c.pos != "ANY":
                    attrs.append(c.pos)
                if c.require_tu_lay:
                    attrs.append("TL")
                elif c.special_bio not in ("ANY", "O"):
                    attrs.append(c.special_bio)
            if c.van:
                attrs.append(f"vần={c.van}")
            token_str = f"[{':'.join(attrs)}]"

            if level >= 2 and c.word_bio == "I" and slots:
                slots[-1] = f"{slots[-1]}_{token_str}"
            else:
                slots.append(token_str)
        return " ".join(slots)

    @staticmethod
    def export_multichannel_mask(constraints: list[SlotConstraint]) -> dict[str, list[Any]]:
        """Xuất ma trận mặt nạ đa kênh (7 vị trí) để truyền sang bộ giải mã hoặc JSON API."""
        return {
            "tone_mask": [c.bang_trac for c in constraints],
            "rime_mask": [c.van for c in constraints],
            "pos_mask": [c.pos for c in constraints],
            "word_bio_mask": [c.word_bio for c in constraints],
            "special_bio_mask": [c.special_bio for c in constraints],
            "tu_lay_mask": [c.require_tu_lay for c in constraints],
        }

    def get_full_poem_premask(self, level: int = 3) -> dict[int, str]:
        """Sinh khung mặt nạ sẵn cho cả 8 câu của bài Thất ngôn bát cú Đường luật."""
        return {
            i: self.render_charpoet_mask(self.get_line_constraints(i), level=level)
            for i in range(1, 9)
        }

    def build_gpt_masked_prompt(
        self,
        topic: str,
        target_line_idx: Optional[int] = None,
        mask_level: int = 3,
    ) -> str:
        """
        Tạo Prompt hoàn chỉnh chứa Luật + Khung Mask sẵn để đưa thẳng vào các mô hình GPT:
        - Nếu `target_line_idx` là `1..8`: tạo prompt cuốn chiếu để sinh đúng Câu `target_line_idx`
          (kết thúc bằng dòng `Câu k:\\n` để nối trực tiếp vào Prefix-Trie Constrained Decoding).
        - Nếu `target_line_idx is None`: xuất khung mặt nạ tổng thể của toàn bộ 8 câu một lượt.
        """
        ten_luat = "Luật Bằng" if self.luat_chinh == "B" else "Luật Trắc"
        van_info = f"vần '{self.target_van}'" if self.target_van else "vần Bằng tự chọn ở chữ thứ 7"

        lines_out = [
            "Hãy sáng tác bài thơ Thất ngôn bát cú Đường luật (8 câu, mỗi câu đúng 7 chữ) giàu hình ảnh, đúng niêm luật.",
            f"Chủ đề: {topic}",
            f"Quy chuẩn: {ten_luat}, gieo {van_info}. Ký hiệu mặt nạ: [B]=thanh Bằng, [T]=thanh Trắc, [M]=tự do, dấu '_' nối từ ghép/từ láy, TL=từ láy.",
        ]

        if target_line_idx is None:
            lines_out.append("\nKhung mặt nạ 8 câu cần điền:")
            for idx, mask_str in self.get_full_poem_premask(level=mask_level).items():
                if idx in self.lines:
                    lines_out.append(f"Câu {idx}: {self.lines[idx].raw_text}")
                else:
                    lines_out.append(f"Câu {idx}: {mask_str}")
            lines_out.append("\nBài thơ hoàn chỉnh:")
            return "\n".join(lines_out) + "\n"

        if self.lines:
            lines_out.append("\nCác câu thơ trước đã hoàn thành:")
            for idx in sorted(self.lines):
                if idx < target_line_idx:
                    lines_out.append(f"Câu {idx}: {self.lines[idx].raw_text}")

        constraints = self.get_line_constraints(target_line_idx)
        mask_str = self.render_charpoet_mask(constraints, level=mask_level)
        lines_out.append(f"\nKhung mặt nạ bắt buộc cho Câu {target_line_idx}: {mask_str}")
        if target_line_idx in (4, 6) and (target_line_idx - 1) in self.lines:
            prev_text = self.lines[target_line_idx - 1].raw_text
            lines_out.append(f"(Lưu ý: Câu {target_line_idx} phải đối ý, đối thanh và đối từ loại/từ láy với Câu {target_line_idx - 1}: '{prev_text}')")
        lines_out.append(f"Câu {target_line_idx}:")
        return "\n".join(lines_out) + "\n"

    # Phương vị từ trong tiếng Việt vừa có thể gán nhãn E vừa có thể gán nhãn N khi đối nhau (vd: 'dưới núi' <-> 'bên sông')
    LOCATIVE_WORDS: frozenset[str] = frozenset(
        {"dưới", "trên", "bên", "trong", "ngoài", "giữa", "trước", "sau", "cạnh", "ven"}
    )

    def validate_line(
        self,
        line_idx: int,
        cau: str,
        check_parallel_pos: bool = False,
        allow_broad_parallel: bool = True,
    ) -> dict[str, Any]:
        """
        Kiểm tra chi tiết 1 câu ứng viên tại vị trí `line_idx` (1..8).
        - Mặc định `check_parallel_pos=False`: kiểm tra các luật cứng bắt buộc (7 chữ, Bằng/Trắc, Vần,
          Không lạc vận, Không trùng chữ vần).
        - Khi `check_parallel_pos=True`: kiểm tra thêm Luật Đối ở Câu 4 và Câu 6. Nếu `allow_broad_parallel=True`
          (chuẩn thơ Đường luật Việt Nam - Hoạt đối / Đối rộng): cho phép Từ láy đối Từ láy bất kể nhãn POS,
          Vị từ đối Vị từ (`V` <-> `A`), và Phương vị từ (`dưới`, `bên`, `trên`...) đối nhau giữa `E` <-> `N`.
        """
        analysis = self.extractor.extract(cau, require_7_syllables=True)
        constraints = self.get_line_constraints(line_idx)
        slot_errors: dict[int, list[str]] = {}
        soft_parallel_notes: dict[int, list[str]] = {}

        for syl_feat, rule in zip(analysis.syllables, constraints):
            errs = rule.check_syllable(syl_feat.tieng)
            p_notes: list[str] = []

            if line_idx in (4, 6):
                if rule.require_tu_lay and not syl_feat.is_tu_lay:
                    p_notes.append("thiếu đối Từ láy")
                elif rule.pos != "ANY" and syl_feat.pos != "ANY" and syl_feat.pos != rule.pos:
                    broad_ok = False
                    if allow_broad_parallel:
                        # 1. Cả hai cùng là Từ láy (vd: Lom_khom [A] <-> Lác_đác [N/A])
                        if rule.require_tu_lay and syl_feat.is_tu_lay:
                            broad_ok = True
                        # 2. Hoạt đối nhóm Vị từ (Động từ V <-> Tính từ A, vd: đau lòng <-> mỏi miệng)
                        elif {rule.pos, syl_feat.pos} <= {"V", "A"}:
                            broad_ok = True
                        # 3. Phương vị từ (vd: dưới [E] <-> bên [N])
                        elif syl_feat.tieng in self.LOCATIVE_WORDS and {rule.pos, syl_feat.pos} <= {"E", "N"}:
                            broad_ok = True
                    if not broad_ok:
                        p_notes.append(f"lệch đối POS (cần {rule.pos}, hiện là {syl_feat.pos})")

            if p_notes:
                soft_parallel_notes[syl_feat.index] = p_notes
                if check_parallel_pos:
                    errs.extend(p_notes)

            if errs:
                slot_errors[syl_feat.index] = errs

        return {
            "is_valid": len(slot_errors) == 0,
            "line_idx": line_idx,
            "analysis": analysis,
            "constraints": constraints,
            "slot_errors": slot_errors,
            "soft_parallel_notes": soft_parallel_notes,
        }
