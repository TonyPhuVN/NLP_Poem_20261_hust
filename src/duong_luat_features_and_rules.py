# -*- coding: utf-8 -*-
"""
Module 1 & 2: Trích xuất đặc trưng (Âm vị, Vần, Bằng/Trắc, POS Tagging, Cấu tạo từ Đơn/Ghép/Láy
& Nguồn gốc từ Hán-Việt/Thuần Việt từ trọng số `phobert-final`) và Xác định Luật + Khung Mặt Nạ Sẵn
(Pre-Masking) cho thể thơ Thất Ngôn Bát Cú Đường Luật — tối ưu hóa cho `vinai/PhoGPT-4B-Chat`.

Kết hợp trực tiếp:
1. Code phân tích vần & bằng/trắc từ `NLP_vần_BT.ipynb` (đã nâng cấp xử lý thủ cú nhập vận /
   bất nhập vận, khóa chữ thứ 5 chống Hạ tam bình, chống trùng chữ vần và chuẩn hóa vần `uy/quy`).
2. Trọng số & quy trình Fine-tuning `vinai/phobert-base` (`RobertaForTokenClassification`,
   `PhobertTokenizer` với `use_fast=False`) trên 79.439 bài thơ (`poems_40pct_word_bio_labeled.jsonl`)
   với 12 nhãn BIO thực tế:
   `B-DON_HV, B-DON_TV, B-GHEP_HV, I-GHEP_HV, B-GHEP_TV, I-GHEP_TV, B-LAY_HV, I-LAY_HV, B-LAY_TV, I-LAY_TV, B-KHAC, O`
   (Test F1 = 99.966%, Accuracy = 99.983%).
3. VnCoreNLP POS Tagging (`wseg`, `pos`) kèm bộ nhận diện Từ láy âm vị học và sinh Prompt chuẩn
   template `### Câu hỏi: ... ### Trả lời:` cho `vinai/PhoGPT-4B-Chat`.
"""

from __future__ import annotations

import glob
import inspect
import json
import math
import os
import platform
import random
import re
import shutil
import unicodedata as ud
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# ==============================================================================
# SỐ LIỆU KẾT QUẢ FINE-TUNING & ĐỊNH DANH TRỌNG SỐ `phobert_tho/phobert-final` TRÊN DRIVE
# ==============================================================================

PHOBERT_BIO_LABELS: tuple[str, ...] = (
    "B-DON_HV",
    "B-DON_TV",
    "B-GHEP_HV",
    "B-GHEP_TV",
    "B-KHAC",
    "B-LAY_HV",
    "B-LAY_TV",
    "I-GHEP_HV",
    "I-GHEP_TV",
    "I-LAY_HV",
    "I-LAY_TV",
    "O",
)

PHOBERT_THO_DRIVE_FILES: dict[str, str] = {
    "config.json": "1H0jcpRvt797kR0eCS4gOATrXqRrKf2CX",
    "label_list.json": "1HqSbzYP3Ls346ezekFUfIAwWMlX6n9fh",
    "tokenizer_config.json": "1jpDOPF7IViJiSvNdyXVsOL8vKk2qmyLx",
    "added_tokens.json": "15ZMfwzOFOVBAH9golbNt_fuI5aOeOSdB",
    "vocab.txt": "1OPgoak2v25jEDRyzxX4ZkekW17bflcxM",
    "bpe.codes": "1JkKdCYktGsgaChjLEFrIhSA4DpOBlXGV",
    "model.safetensors": "1rAkqc_nhiCPWT6SbDQw6poWAtHe--lEI",
}

PHOBERT_THO_TRAINING_SUMMARY: dict[str, Any] = {
    "base_model": "vinai/phobert-base",
    "total_poems": 79439,
    "train_examples": 62130,
    "val_examples": 6477,
    "test_examples": 10832,
    "epochs": 8,
    "best_checkpoint": "checkpoint-62136",
    "train_loss": 0.022627,
    "val_metrics": {
        "loss": 0.000564,
        "precision": 0.999865,
        "recall": 0.999368,
        "f1": 0.999616,
        "accuracy": 0.999818,
    },
    "test_metrics": {
        "loss": 0.000718,
        "precision": 0.999892,
        "recall": 0.999421,
        "f1": 0.999656,
        "accuracy": 0.999830,
    },
    "epoch_history": [
        (1, 7767, 0.004992, 0.997197, 0.997124, 0.997161, 0.998806),
        (2, 15534, 0.001405, 0.999402, 0.999008, 0.999205, 0.999651),
        (3, 23301, 0.000964, 0.999667, 0.999211, 0.999439, 0.999733),
        (4, 31068, 0.000641, 0.999791, 0.999312, 0.999552, 0.999791),
        (5, 38835, 0.000653, 0.999791, 0.999323, 0.999557, 0.999788),
        (6, 46602, 0.000645, 0.999814, 0.999301, 0.999557, 0.999804),
        (7, 54369, 0.000575, 0.999848, 0.999368, 0.999608, 0.999817),
        (8, 62136, 0.000564, 0.999865, 0.999368, 0.999616, 0.999818),
    ],
}


def print_phobert_training_report() -> None:
    """In bảng tổng hợp kết quả huấn luyện thực tế của `phobert_tho/phobert-final`."""
    s = PHOBERT_THO_TRAINING_SUMMARY
    print("=" * 78)
    print(f"BÁO CÁO TRỌNG SỐ ĐÃ HUẤN LUYỆN: {s['base_model']} -> phobert-final")
    print(
        f"Tập dữ liệu : {s['total_poems']:,} bài thơ | "
        f"Train: {s['train_examples']:,} | Val: {s['val_examples']:,} | Test: {s['test_examples']:,}"
    )
    print(f"Nhãn BIO (12): {', '.join(PHOBERT_BIO_LABELS)}")
    print("-" * 78)
    print(f"{'Epoch':<6} | {'Step':<7} | {'Val Loss':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Accuracy':<10}")
    print("-" * 78)
    for ep, st, ls, pr, rc, f1, acc in s["epoch_history"]:
        print(f"{ep:<6} | {st:<7} | {ls:<10.6f} | {pr*100:<9.4f}% | {rc*100:<9.4f}% | {f1*100:<9.4f}% | {acc*100:<9.4f}%")
    print("-" * 78)
    tm = s["test_metrics"]
    print(
        f"KẾT QUẢ TEST ({s['test_examples']:,} mẫu): "
        f"Loss={tm['loss']:.6f} | P={tm['precision']*100:.4f}% | "
        f"R={tm['recall']*100:.4f}% | F1={tm['f1']*100:.4f}% | Acc={tm['accuracy']*100:.4f}%"
    )
    print("=" * 78)


def ensure_phobert_bio_checkpoint(
    preferred_dir: str = "/content/drive/MyDrive/phobert_tho/phobert-final",
    download_dir: str = "/content/phobert-final",
    auto_download_from_drive: bool = True,
) -> Optional[str]:
    """
    Kiểm tra thư mục trọng số `phobert-final` trên Google Drive đã mount;
    nếu chạy trên tài khoản Colab chưa gắn shortcut `phobert_tho`, tự động tải bộ trọng số
    `phobert-final` đã train từ Google Drive ID của nhóm về `download_dir` bằng `gdown`.
    """
    required_files = ("config.json", "model.safetensors", "vocab.txt", "bpe.codes")
    for cand_dir in (preferred_dir, download_dir):
        if cand_dir and os.path.isdir(cand_dir):
            if all(os.path.exists(os.path.join(cand_dir, fn)) for fn in required_files):
                return cand_dir

    if not auto_download_from_drive:
        return None

    try:
        import gdown
    except ImportError:
        print("[Lưu ý] Chưa cài `gdown` nên không tự tải phobert-final từ Drive ID.")
        return None

    os.makedirs(download_dir, exist_ok=True)
    print(f">>> Đang tải bộ trọng số đã fine-tune `phobert-final` từ Google Drive về '{download_dir}'...")
    for fname, file_id in PHOBERT_THO_DRIVE_FILES.items():
        dst = os.path.join(download_dir, fname)
        if not os.path.exists(dst):
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, dst, quiet=False)

    if all(os.path.exists(os.path.join(download_dir, fn)) for fn in required_files):
        return download_dir
    return None


# ==============================================================================
# SỐ LIỆU KẾT QUẢ FINE-TUNING & TRỌNG SỐ QLORA `PhoGPT-Poetry/M1_qlora` (KHỐI 1)
# ==============================================================================

PHOGPT_M1_ADAPTER_DRIVE_FILES: dict[str, str] = {
    "adapter_config.json": "1TFTPU3SpLzCYdJaMY7vF39EwRru5wAiv",
    "adapter_model.safetensors": "12hTbLXmAtwFzuWv2Odsqrq2V5RKfropd",
    "special_tokens_map.json": "1A0iMduC3KuRIo5Jkjv9DiBf8l95hajVi",
    "tokenizer.json": "1vJW_6JLNve7-_jUYUwHumzvP5LfXyRoT",
    "tokenizer_config.json": "1LCdcah71yj0kQ0CLwj1L1ZgSRCi5JA57",
    "README.md": "1sk6wW-jFUcDGEjlu3K0hxfpnAsDr9dMc",
}

PHOGPT_M1_TRAINING_SUMMARY: dict[str, Any] = {
    "base_model": "vinai/PhoGPT-4B-Chat",
    "run_name": "M1_qlora",
    "target_modules": ["Wqkv", "out_proj", "up_proj", "down_proj"],
    "train_samples": 3049,
    "val_samples": 168,
    "lora_r": 16,
    "lora_alpha": 32,
    "learning_rate": 1e-4,
    "epochs": 3.0,
    "final_val_loss": 3.091665,
    "comparison": {
        "M0_baseline": {
            "test_loss": 3.5501,
            "perplexity": 34.82,
            "distinct_1": 0.3278,
            "distinct_2": 0.8639,
            "rep_3gram": 0.0029,
            "rep_line": 0.0000,
        },
        "M1_qlora": {
            "test_loss": 3.2272,
            "perplexity": 25.21,
            "distinct_1": 0.4886,
            "distinct_2": 0.9219,
            "rep_3gram": 0.0000,
            "rep_line": 0.0000,
        },
    },
}


def print_phogpt_m1_training_report() -> None:
    """In bảng tổng hợp kết quả Fine-tuning QLoRA `PhoGPT-4B-Chat` (`M1_qlora`) từ `PhoGPT-Poetry`."""
    s = PHOGPT_M1_TRAINING_SUMMARY
    m0 = s["comparison"]["M0_baseline"]
    m1 = s["comparison"]["M1_qlora"]
    print("=" * 78)
    print(f"BÁO CÁO TRỌNG SỐ QLORA ĐÃ HUẤN LUYỆN: {s['base_model']} -> {s['run_name']}/final_adapter")
    print(
        f"Dữ liệu SFT : Train={s['train_samples']:,} | Val={s['val_samples']:,} (30% A / 40% B / 30% C, 0% Data Leakage)"
    )
    print(
        f"Cấu hình    : 4-bit NF4 | target_modules={s['target_modules']} | "
        f"r={s['lora_r']}, alpha={s['lora_alpha']}, lr={s['learning_rate']}, epochs={s['epochs']}"
    )
    print(f"Final Val Loss: {s['final_val_loss']:.4f}")
    print("-" * 78)
    print(f"{'Phiên bản':<15} | {'Test Loss ↓':<12} | {'Perplexity ↓':<13} | {'Distinct-1 ↑':<13} | {'Distinct-2 ↑':<13} | {'Lặp 3-gram ↓':<12}")
    print("-" * 78)
    print(f"{'M0_baseline':<15} | {m0['test_loss']:<12.4f} | {m0['perplexity']:<13.2f} | {m0['distinct_1']:<13.4f} | {m0['distinct_2']:<13.4f} | {m0['rep_3gram']:<12.4f}")
    print(f"{'M1_qlora':<15} | {m1['test_loss']:<12.4f} | {m1['perplexity']:<13.2f} | {m1['distinct_1']:<13.4f} | {m1['distinct_2']:<13.4f} | {m1['rep_3gram']:<12.4f}")
    print("=" * 78)


def ensure_phogpt_lora_adapter(
    preferred_dirs: tuple[str, ...] = (
        "/content/drive/MyDrive/PhoGPT-Poetry/checkpoints/M1_qlora/final_adapter",
        "/content/drive/MyDrive/PhoGPT_Poetry/checkpoints/M1_qlora/final_adapter",
    ),
    download_dir: str = "/content/phogpt-m1-qlora-adapter",
    auto_download_from_drive: bool = True,
) -> Optional[str]:
    """
    Tìm thư mục LoRA adapter `M1_qlora/final_adapter` đã fine-tune của nhóm trên Google Drive;
    nếu tài khoản Colab chưa gắn shortcut `PhoGPT-Poetry`, tự động tải adapter (~100MB) qua `gdown`.
    """
    req = ("adapter_config.json", "adapter_model.safetensors")
    for cand in list(preferred_dirs) + [download_dir]:
        if cand and os.path.isdir(cand) and all(os.path.exists(os.path.join(cand, fn)) for fn in req):
            return cand

    if not auto_download_from_drive:
        return None

    try:
        import gdown
    except ImportError:
        print("[Lưu ý] Chưa cài `gdown` nên không tự tải M1_qlora/final_adapter từ Drive ID.")
        return None

    os.makedirs(download_dir, exist_ok=True)
    print(f">>> Đang tải trọng số LoRA `M1_qlora/final_adapter` từ Google Drive về '{download_dir}'...")
    for fname, fid in PHOGPT_M1_ADAPTER_DRIVE_FILES.items():
        dst = os.path.join(download_dir, fname)
        if not os.path.exists(dst):
            gdown.download(f"https://drive.google.com/uc?id={fid}", dst, quiet=False)

    if all(os.path.exists(os.path.join(download_dir, fn)) for fn in req):
        return download_dir
    return None


def parse_bio_lexical_tag(bio_tag: str) -> tuple[str, str, str]:
    """
    Phân rã nhãn trong tập 12 nhãn của `phobert-final` thành `(bio_prefix, morph_type, origin_type)`:
    - `B-LAY_TV`  -> `('B', 'LAY', 'TV')`  (Từ láy Thuần Việt)
    - `I-GHEP_HV` -> `('I', 'GHEP', 'HV')` (Từ ghép Hán-Việt)
    - `B-DON_HV`  -> `('B', 'DON', 'HV')`  (Từ đơn Hán-Việt)
    - `O`         -> `('O', 'ANY', 'ANY')`
    """
    if not bio_tag or bio_tag == "O":
        return "O", "ANY", "ANY"

    prefix = "B"
    body = bio_tag
    if bio_tag.startswith(("B-", "I-")):
        prefix = bio_tag[0]
        body = bio_tag[2:]

    upper_body = body.upper()
    if "LAY" in upper_body or upper_body in ("TL", "REDUP", "TULAY"):
        morph = "LAY"
    elif "GHEP" in upper_body or upper_body == "TG":
        morph = "GHEP"
    elif "DON" in upper_body:
        morph = "DON"
    else:
        morph = "ANY"

    if upper_body.endswith("_HV") or upper_body == "HV":
        origin = "HV"
    elif upper_body.endswith("_TV") or upper_body == "TV":
        origin = "TV"
    else:
        origin = "ANY"

    return prefix, morph, origin


# ==============================================================================
# PHẦN 1A: PHÂN TÍCH ÂM VỊ, VẦN, THANH ĐIỆU & KHO ÂM TIẾT TIẾNG VIỆT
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

COARSE_POS_MAP: dict[str, str] = {
    "N": "N", "Np": "N", "Nc": "N", "Nu": "N", "Ny": "N", "Nb": "N",
    "V": "V", "Vb": "V", "Vy": "V",
    "A": "A",
    "M": "NUM", "L": "NUM",
    "E": "E",
    "P": "P",
    "R": "R",
    "C": "C", "Cc": "C",
}


def tach_tieng(cau: str) -> list[str]:
    """Tách câu thơ thành danh sách các tiếng (chữ cái tiếng Việt chuẩn NFC, viết thường)."""
    return re.findall(r"[^\W\d_]+", ud.normalize("NFC", cau).lower())


def tach_tieng_giu_hoa(cau: str) -> list[str]:
    """Tách câu thành các tiếng nhưng giữ nguyên chữ hoa/thường gốc."""
    return re.findall(r"[^\W\d_]+", ud.normalize("NFC", cau))


def phan_tich_tieng(tieng: str) -> dict[str, str]:
    """Nhận 1 tiếng tiếng Việt, trả về âm đầu, vần gốc, vần hiệp thơ, tên thanh và Bằng/Trắc."""
    tieng_norm = ud.normalize("NFC", tieng.strip().lower())
    d = ud.normalize("NFD", tieng_norm)

    m = TONE_RE.search(d)
    thanh = TONES[m.group()] if m else "ngang"

    khong_dau = ud.normalize("NFC", TONE_RE.sub("", d))
    match = ONSET_RE.match(khong_dau)
    am_dau, van = match.groups() if match else ("", khong_dau)
    am_dau = am_dau or ""

    if am_dau == "gi" and (
        van == "" or van[0] not in "aăâeoôơuưy" or van.startswith("ê")
    ):
        van = "i" + van
    if am_dau == "qu":
        if van.startswith("ô"):
            van = "u" + van
        elif van == "y":
            van = "uy"

    van_goc = van

    if re.match(r"^(o[aăe]|u[âêơ]|uy(?=.))", van):
        van = van[1:]
    if van.startswith("y"):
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


STANDARD_VIETNAMESE_RIMES: tuple[str, ...] = (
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
    mark = NAME_TO_TONE_MARK[tone_name]
    if not mark:
        return rime
    if "ươ" in rime:
        idx = rime.index("ơ")
        return ud.normalize("NFC", rime[: idx + 1] + mark + rime[idx + 1 :])
    for ch in ("ă", "â", "ê", "ô", "ơ", "ư"):
        if ch in rime:
            idx = rime.index(ch)
            return ud.normalize("NFC", rime[: idx + 1] + mark + rime[idx + 1 :])

    vowel_indices = [i for i, ch in enumerate(rime) if ch in "aeiouy"]
    if not vowel_indices:
        return rime
    if len(vowel_indices) == 1:
        idx = vowel_indices[0]
    elif len(vowel_indices) == 2:
        has_coda = vowel_indices[-1] < len(rime) - 1
        if has_coda:
            idx = vowel_indices[1]
        elif rime in ("oa", "oe", "uy") and modern_style:
            idx = vowel_indices[1]
        else:
            idx = vowel_indices[0]
    else:
        idx = vowel_indices[1]
    return ud.normalize("NFC", rime[: idx + 1] + mark + rime[idx + 1 :])


def _ket_hop_hop_le(onset: str, rime: str) -> bool:
    first = rime[0]
    if onset in ("k", "gh", "ngh"):
        if onset == "k":
            return first in ("i", "e", "ê", "y") and not rime.startswith("yê")
        return first in ("i", "e", "ê")
    if onset in ("c", "g", "ng"):
        return first not in ("i", "e", "ê", "y")
    if onset == "p":
        return rime in ("in",)
    if onset == "qu":
        if rime in ("ôc", "ôt"):
            return True
        if first in ("o", "ô", "ơ", "u", "ư") or rime.startswith("iê"):
            return False
        return True
    if onset == "gi":
        return first not in ("i", "y")
    if onset != "" and rime.startswith("y") and onset not in ("h", "k", "l", "m", "qu", "s", "t", "th", "v"):
        return False
    if onset not in ("", "qu", "h", "k", "l", "m", "s", "t", "th", "v") and rime == "y":
        return False
    if onset != "" and rime.startswith("yê") and onset != "qu":
        return False
    if onset == "" and rime.startswith("iê"):
        return False
    return True


def is_valid_vietnamese_syllable(word: str) -> bool:
    """FSA kiểm tra một chuỗi có phải là 1 âm tiết tiếng Việt chuẩn hay không."""
    if not word or not re.fullmatch(r"[a-zA-ZÀ-ỹ]+", word):
        return False
    info = phan_tich_tieng(word)
    if info["am_dau"] not in VALID_ONSETS:
        return False
    if info["van_goc"] not in VALID_RIME_SET:
        return False
    if info["van_goc"].endswith(CHECKED_ENDINGS) and info["thanh"] not in ("sắc", "nặng"):
        return False
    return True


def build_standard_vietnamese_syllables(
    extra_texts: Optional[list[str]] = None,
    jsonl_path: Optional[str] = None,
    max_jsonl_rows: int = 15000,
) -> list[str]:
    """Xây dựng kho âm tiết tiếng Việt hợp lệ phục vụ Prefix-Trie Constrained Decoding & Mask-Filling."""
    syllables: set[str] = set()

    for onset in VALID_ONSETS:
        for rime in STANDARD_VIETNAMESE_RIMES:
            if not _ket_hop_hop_le(onset, rime):
                continue
            is_checked = rime.endswith(CHECKED_ENDINGS)
            valid_tones = ("sắc", "nặng") if is_checked else ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")
            for t_name in valid_tones:
                syllables.add(onset + _dat_dau_thanh(rime, t_name, modern_style=False))
                if rime in ("oa", "oe", "uy"):
                    syllables.add(onset + _dat_dau_thanh(rime, t_name, modern_style=True))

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

    if jsonl_path and os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line_i, line in enumerate(f):
                if max_jsonl_rows and line_i >= max_jsonl_rows:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                for w in row.get("words", []):
                    for s in tach_tieng(w):
                        if is_valid_vietnamese_syllable(s):
                            syllables.add(s)

    if extra_texts:
        for txt in extra_texts:
            for s in tach_tieng(txt):
                if is_valid_vietnamese_syllable(s):
                    syllables.add(s)

    return sorted(syllables)


# ==============================================================================
# PHẦN 1B: FINE-TUNING & SUY LUẬN MÔ HÌNH PHOBERT BIO (`vinai/phobert-base`)
#          KHỚP 100% VỚI NOTEBOOK `phobert_tho` TRÊN GOOGLE DRIVE
# ==============================================================================

def train_bio_token_classifier(
    project_dir: str = "/content/drive/MyDrive/phobert_tho",
    data_path: Optional[str] = None,
    base_model_name: str = "vinai/phobert-base",
    num_train_epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Quy trình Fine-tuning PhoBERT (`RobertaForTokenClassification`) trên tập 79.439 bài thơ
    `poems_40pct_word_bio_labeled.jsonl` (tích hợp từ notebook huấn luyện trên Drive của nhóm):
    - Chia Train / Val / Test bằng `GroupShuffleSplit` theo `title` để chống rò rỉ dữ liệu.
    - Dùng `use_fast=False` cho `PhobertTokenizer` và tự căn chỉnh subtoken (không dùng `word_ids()`).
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

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_path = data_path or f"{project_dir}/poems_40pct_word_bio_labeled.jsonl"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện tại: {data_path}")

    with open(data_path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(examples, groups=[row["title"] for row in examples]))
    train_rows = [examples[i] for i in train_idx]
    test_rows = [examples[i] for i in test_idx]

    val_splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_idx, val_idx = next(val_splitter.split(train_rows, groups=[row["title"] for row in train_rows]))
    fit_rows = [train_rows[i] for i in fit_idx]
    val_rows = [train_rows[i] for i in val_idx]

    unique_labels: set[str] = set()
    for row in train_rows + test_rows:
        unique_labels.update(row["bio_labels"])
    label_list = sorted(unique_labels)
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for label, i in label2id.items()}

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    use_fast_tok = "phobert" not in base_model_name.lower()
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=use_fast_tok, token=hf_token)

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id

    def make_dataset(rows: list[dict[str, Any]]) -> Dataset:
        return Dataset.from_list(
            [{"words": r["words"], "ner_tags": [label2id[t] for t in r["bio_labels"]]} for r in rows]
        )

    def tokenize_and_align(example: dict[str, Any]) -> dict[str, Any]:
        input_ids = [bos_id]
        labels = [-100]
        for word, tag in zip(example["words"], example["ner_tags"]):
            subtoken_ids = tokenizer.encode(word, add_special_tokens=False)
            if not subtoken_ids:
                continue
            input_ids.extend(subtoken_ids)
            labels.append(tag)
            labels.extend([-100] * (len(subtoken_ids) - 1))
        input_ids.append(eos_id)
        labels.append(-100)

        max_length = 256
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    train_ds = make_dataset(fit_rows).map(tokenize_and_align)
    val_ds = make_dataset(val_rows).map(tokenize_and_align)
    test_ds = make_dataset(test_rows).map(tokenize_and_align)

    model = AutoModelForTokenClassification.from_pretrained(
        base_model_name,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
        token=hf_token,
    )

    seqeval = evaluate.load("seqeval")
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        pred_tags, true_tags = [], []
        for pred_row, label_row in zip(predictions, labels):
            valid = label_row != -100
            pred_tags.append([label_list[p] for p in pred_row[valid]])
            true_tags.append([label_list[y] for y in label_row[valid]])
        res = seqeval.compute(predictions=pred_tags, references=true_tags, zero_division=0)
        return {
            "precision": float(res["overall_precision"]),
            "recall": float(res["overall_recall"]),
            "f1": float(res["overall_f1"]),
            "accuracy": float(res["overall_accuracy"]),
        }

    ta_names = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": f"{project_dir}/checkpoints",
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "num_train_epochs": num_train_epochs,
        "weight_decay": 0.01,
        "logging_steps": 20,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": "none",
        "seed": seed,
        "fp16": torch.cuda.is_available(),
    }
    if "eval_strategy" in ta_names:
        ta_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in ta_names:
        ta_kwargs["evaluation_strategy"] = "epoch"

    if "warmup_ratio" in ta_names:
        ta_kwargs["warmup_ratio"] = 0.1
    elif "warmup_steps" in ta_names:
        updates_per_epoch = math.ceil(len(train_ds) / batch_size)
        ta_kwargs["warmup_steps"] = math.ceil(updates_per_epoch * num_train_epochs * 0.1)

    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_names}
    args = TrainingArguments(**ta_kwargs)

    tr_sig = inspect.signature(Trainer.__init__).parameters
    tr_kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
    }
    if "processing_class" in tr_sig:
        tr_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in tr_sig:
        tr_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**tr_kwargs)
    train_res = trainer.train()
    val_res = trainer.evaluate(eval_dataset=val_ds)
    test_res = trainer.evaluate(eval_dataset=test_ds)

    final_dir = f"{project_dir}/phobert-final"
    os.makedirs(final_dir, exist_ok=True)
    # Xóa file tokenizer.json cũ (nếu có từ lần chạy mBERT trước) để không xung đột với PhobertTokenizer
    stale_fast_tok = os.path.join(final_dir, "tokenizer.json")
    if not use_fast_tok and os.path.exists(stale_fast_tok):
        try:
            os.remove(stale_fast_tok)
        except OSError:
            warnings.warn(f"Không xóa được file cũ: {stale_fast_tok}")

    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(f"{final_dir}/label_list.json", "w", encoding="utf-8") as f:
        json.dump(label_list, f, ensure_ascii=False, indent=2)

    return {
        "final_dir": final_dir,
        "label_list": label_list,
        "train_metrics": train_res.metrics,
        "val_metrics": val_res,
        "test_metrics": test_res,
    }


class BIOTokenClassifier:
    """
    Wrapper suy luận (Inference) cho trọng số `phobert-final` (`RobertaForTokenClassification` + `PhobertTokenizer`).
    - Tự động nhận diện `PhobertTokenizer` / `bpe.codes` để đặt `use_fast=False` (tránh crash `word_ids()`
      và tránh đọc nhầm `tokenizer.json` cũ).
    - Căn chỉnh chính xác subtoken đầu tiên của từng tiếng theo đúng hàm `tokenize_and_align` lúc huấn luyện.
    """

    def __init__(self, model_dir: str, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        use_fast = True
        tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        if os.path.exists(os.path.join(model_dir, "bpe.codes")):
            use_fast = False
        elif os.path.exists(tok_cfg_path):
            with open(tok_cfg_path, encoding="utf-8") as f:
                tcfg = json.load(f)
            if "phobert" in str(tcfg.get("tokenizer_class", "")).lower():
                use_fast = False

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=use_fast)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

        label_json = os.path.join(model_dir, "label_list.json")
        if os.path.exists(label_json):
            with open(label_json, encoding="utf-8") as f:
                self.label_list: list[str] = json.load(f)
        else:
            id2label = self.model.config.id2label
            self.label_list = [id2label[i] if i in id2label else id2label[str(i)] for i in range(len(id2label))]

        self.bos_id: int = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.cls_token_id
        )
        self.eos_id: int = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else self.tokenizer.sep_token_id
        )
        self.unk_id: int = self.tokenizer.unk_token_id or 0

    def predict_syllable_tags(self, syllables: list[str]) -> list[str]:
        """Dự đoán chính xác `len(syllables)` nhãn BIO cho danh sách tiếng đầu vào."""
        import torch

        if not syllables:
            return []

        input_ids: list[int] = [self.bos_id]
        word_first_pos: list[Optional[int]] = []
        max_len = 256

        for syl in syllables:
            sub_ids = self.tokenizer.encode(syl.lower(), add_special_tokens=False)
            if not sub_ids:
                sub_ids = [self.unk_id]
            if len(input_ids) + len(sub_ids) + 1 > max_len:
                word_first_pos.append(None)
                continue
            word_first_pos.append(len(input_ids))
            input_ids.extend(sub_ids)

        input_ids.append(self.eos_id)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(input_tensor, device=self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_tensor, attention_mask=attn_mask).logits[0]
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()

        tags: list[str] = []
        for pos in word_first_pos:
            if pos is None or pos >= len(pred_ids):
                tags.append("O")
            else:
                tags.append(self.label_list[pred_ids[pos]])
        return tags


class VnCoreNLPWrapper:
    """Tích hợp VnCoreNLP (`wseg`, `pos`) từ `VNCOREALLUSER.py` để tách từ và gán nhãn POS."""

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
            self.model = py_vncorenlp.VnCoreNLP(annotators=["wseg", "pos"], save_dir=self.save_dir)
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


NON_REDUP_COMPOUNDS: frozenset[str] = frozenset(
    {
        "cỏ_cây", "núi_non", "non_nước", "sông_suối", "trăng_trời", "mây_mưa",
        "hoa_hồng", "đất_đai", "nhà_nước", "con_cái", "cha_chú", "anh_em",
        "đi_đứng", "ăn_ở", "buôn_bán", "học_hành", "tình_tứ", "mặt_mũi",
    }
)

FALLBACK_LEXICON_POS: dict[str, str] = {
    "dưới": "E", "trên": "E", "bên": "E", "trong": "E", "ngoài": "E", "giữa": "E",
    "trước": "E", "sau": "E", "tới": "E", "đến": "E", "về": "E", "qua": "E",
    "theo": "E", "với": "E", "ở": "E", "tại": "E", "từ": "E",
    "một": "NUM", "hai": "NUM", "ba": "NUM", "bốn": "NUM", "năm": "NUM",
    "sáu": "NUM", "bảy": "NUM", "tám": "NUM", "chín": "NUM", "mười": "NUM",
    "trăm": "NUM", "nghìn": "NUM", "ngàn": "NUM", "vạn": "NUM",
    "vài": "NUM", "mấy": "NUM", "mỗi": "NUM", "mọi": "NUM", "những": "NUM", "các": "NUM",
    "ta": "P", "tôi": "P", "mình": "P", "ai": "P", "đâu": "P", "nào": "P", "ấy": "P",
    "đã": "R", "đang": "R", "sẽ": "R", "vẫn": "R", "còn": "R", "cũng": "R",
    "chẳng": "R", "không": "R", "chưa": "R", "hơi": "R", "rất": "R", "lắm": "R",
    "bước": "V", "chen": "V", "nhớ": "V", "thương": "V", "đau": "V", "mỏi": "V",
    "dừng": "V", "đứng": "V", "nhìn": "V", "ngắm": "V", "trông": "V", "nghe": "V",
    "bay": "V", "rơi": "V", "chảy": "V", "trôi": "V", "buôn": "V", "bán": "V",
    "nuôi": "V", "ăn": "V", "gợn": "V", "tựa": "V", "buông": "V", "reo": "V",
    "lạnh": "A", "lẽo": "A", "xanh": "A", "biếc": "A", "vàng": "A", "đỏ": "A",
    "trắng": "A", "đen": "A", "bé": "A", "nhỏ": "A", "to": "A", "lớn": "A",
    "cao": "A", "sâu": "A", "xa": "A", "gần": "A", "vắng": "A", "đông": "A",
    "buồn": "A", "vui": "A", "riêng": "A", "chung": "A", "xế": "A", "tà": "A",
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
    """Nhận diện cặp Từ láy âm vị học (láy toàn bộ, láy vần, láy âm đầu)."""
    p1, p2 = phan_tich_tieng(tieng_1), phan_tich_tieng(tieng_2)
    if f"{p1['tieng']}_{p2['tieng']}" in NON_REDUP_COMPOUNDS:
        return None
    if p1["am_dau"] == p2["am_dau"] and p1["van_goc"] == p2["van_goc"]:
        return "lay_toan_bo"
    if p1["am_dau"] != p2["am_dau"] and p1["van"] == p2["van"] and len(p1["van"]) >= 2:
        if is_segmented_word or (p1["bang_trac"] == p2["bang_trac"]):
            return "lay_van"
    if is_segmented_word and p1["am_dau"] != "" and p1["am_dau"] == p2["am_dau"] and p1["van_goc"] != p2["van_goc"]:
        return "lay_am"
    return None


# ==============================================================================
# PHẦN 1C: MODULE HỢP NHẤT `PoetryFeatureExtractor` (7 TIẾNG / CÂU)
# ==============================================================================

@dataclass
class SyllableFeature:
    index: int                     # Vị trí tiếng trong câu: 1..7
    tieng: str                     # Âm tiết chữ thường
    am_dau: str                    # Phụ âm đầu
    van: str                       # Vần thơ đã chuẩn hóa
    thanh: str                     # Tên thanh: ngang, huyền, sắc, hỏi, ngã, nặng
    bang_trac: str                 # 'B' hoặc 'T'
    pos: str = "ANY"               # Nhãn POS nhóm thô: N, V, A, E, NUM, P, R, C, ANY
    pos_raw: str = "ANY"           # Nhãn POS chi tiết gốc từ VnCoreNLP
    word_bio: str = "B"            # Biên từ: 'B' | 'I'
    special_bio: str = "O"         # Nhãn từ phobert-final: B-DON_HV, B-GHEP_HV, B-LAY_TV, ...
    morph_type: str = "ANY"        # Cấu tạo từ: DON | GHEP | LAY | ANY
    origin_type: str = "ANY"       # Nguồn gốc từ: HV (Hán-Việt) | TV (Thuần Việt) | ANY
    is_tu_lay: bool = False        # Thuộc từ láy hay không
    tu_lay_type: Optional[str] = None


@dataclass
class LineAnalysis:
    raw_text: str
    syllables: list[SyllableFeature]
    mau_bt: str
    van_cuoi: str

    def format_table(self) -> str:
        """In bảng đặc trưng 7 chữ tích hợp Vần, POS, Nhãn PhoBERT BIO (Đơn/Ghép/Láy × HV/TV) và B/T."""
        header = (
            f"{'VT':<3} | {'Tiếng':<9} | {'Vần':<6} | {'POS':<5} | "
            f"{'Biên':<4} | {'PhoBERT BIO':<11} | {'Cấu tạo':<7} | {'Gốc':<4} | {'B/T':<3}"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for s in self.syllables:
            morph = s.morph_type if s.morph_type != "ANY" else ("LAY" if s.is_tu_lay else "-")
            orig = s.origin_type if s.origin_type != "ANY" else "-"
            rows.append(
                f"{s.index:<3} | {s.tieng:<9} | {s.van:<6} | {s.pos:<5} | "
                f"{s.word_bio:<4} | {s.special_bio:<11} | {morph:<7} | {orig:<4} | {s.bang_trac:<3}"
            )
        return "\n".join(rows)


class PoetryFeatureExtractor:
    """
    Bộ trích xuất đặc trưng hợp nhất cho câu thơ 7 chữ:
    1. Phân tích Âm vị, Vần & Bằng/Trắc (Code 1).
    2. Chạy trọng số `phobert-final` (`vinai/phobert-base` fine-tuned) để gán 12 nhãn BIO
       (`DON_HV`, `DON_TV`, `GHEP_HV`, `GHEP_TV`, `LAY_HV`, `LAY_TV`, ...).
    3. Chạy `VnCoreNLP` (`wseg`, `pos`) để lấy từ loại (POS) và ranh giới từ.
    4. Bổ sung nhận diện Từ láy âm vị học cho các vị trí có nhãn `O`.
    """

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
                print(f"[Lưu ý] Chưa nạp VnCoreNLP ({exc}); chuyển sang chế độ POS từ điển & PhoBERT BIO.")

    def extract(
        self,
        cau: str,
        require_7_syllables: bool = True,
        precomputed_bio_tags: Optional[list[str]] = None,
    ) -> LineAnalysis:
        """
        Trích xuất đặc trưng câu thơ. Cho phép truyền `precomputed_bio_tags` (khi đọc trực tiếp từ
        `poems_40pct_word_bio_labeled.jsonl` để tạo dữ liệu SFT cho PhoGPT-Chat cực nhanh).
        """
        tieng_list = tach_tieng(cau)
        if require_7_syllables and len(tieng_list) != 7:
            raise ValueError(f"Câu thơ cần đúng 7 chữ, hiện có {len(tieng_list)} chữ: {cau!r}")

        phon_list = [phan_tich_tieng(t) for t in tieng_list]
        n = len(phon_list)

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

        if all(p == "ANY" for p in coarse_pos_list):
            for i, p in enumerate(phon_list):
                coarse_pos_list[i] = FALLBACK_LEXICON_POS.get(p["tieng"], "ANY")
                raw_pos_list[i] = coarse_pos_list[i]

        # Nhãn BIO từ trọng số `phobert-final` (hoặc từ JSONL có sẵn)
        if precomputed_bio_tags is not None and len(precomputed_bio_tags) == n:
            special_bio_list = list(precomputed_bio_tags)
        elif self.bio_classifier is not None and n > 0:
            special_bio_list = self.bio_classifier.predict_syllable_tags(tieng_list)
        else:
            special_bio_list = ["O"] * n

        morph_list = ["ANY"] * n
        origin_list = ["ANY"] * n
        is_tu_lay_list = [False] * n
        tu_lay_type_list: list[Optional[str]] = [None] * n

        for i, tag in enumerate(special_bio_list):
            prefix, morph, origin = parse_bio_lexical_tag(tag)
            if prefix == "I":
                word_bio_list[i] = "I"
            elif prefix == "B":
                word_bio_list[i] = "B"
            morph_list[i] = morph
            origin_list[i] = origin
            if morph == "LAY":
                is_tu_lay_list[i] = True
                tu_lay_type_list[i] = tag

        # Kết hợp nhận diện từ láy âm vị học cho các cặp từ chưa được đánh dấu
        i = 0
        while i < n - 1:
            is_seg_pair = (word_bio_list[i] == "B" and word_bio_list[i + 1] == "I")
            has_vncore = self.vncorenlp is not None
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
                if morph_list[i] == "ANY" and morph_list[i + 1] == "ANY":
                    morph_list[i] = "LAY"
                    morph_list[i + 1] = "LAY"
                if not has_vncore and special_bio_list[i] == "O" and special_bio_list[i + 1] == "O":
                    word_bio_list[i] = "B"
                    word_bio_list[i + 1] = "I"
                if special_bio_list[i] == "O" and special_bio_list[i + 1] == "O":
                    special_bio_list[i] = "B-LAY_TV"
                    special_bio_list[i + 1] = "I-LAY_TV"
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
                morph_type=morph_list[idx],
                origin_type=origin_list[idx],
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
# PHẦN 2: LUẬT THẤT NGÔN BÁT CÚ ĐƯỜNG LUẬT & BỘ TẠO PRE-MASK CHO PHOGPT-CHAT
# ==============================================================================

GIONG_CAU_1: tuple[bool, ...] = (True, False, False, True, True, False, False, True)


def dao_thanh(bt: str) -> str:
    return "T" if bt == "B" else "B"


@dataclass
class SlotConstraint:
    """Ràng buộc đầy đủ cho 1 vị trí tiếng (1..7) trong câu thơ Thất ngôn bát cú Đường luật."""
    index: int
    bang_trac: str = "ANY"               # 'B', 'T', hoặc 'ANY'
    van: Optional[str] = None            # Hiệp vần ở vị trí 7 các câu gieo vần
    forbid_van: Optional[str] = None     # Cấm lạc vận ở vị trí 7 các câu không gieo vần (3, 5, 7)
    forbidden_words: set[str] = field(default_factory=set)  # Cấm trùng chữ vần đã dùng
    pos: str = "ANY"                     # Đối từ loại (Câu 4 đối 3; Câu 6 đối 5)
    word_bio: str = "ANY"                # Đối biên từ 'B' / 'I'
    special_bio: str = "ANY"             # Nhãn PhoBERT BIO chi tiết (vd: B-GHEP_HV, B-LAY_TV)
    morph_type: str = "ANY"              # Đối cấu tạo từ: DON | GHEP | LAY | ANY
    origin_type: str = "ANY"             # Đối nguồn gốc từ: HV | TV | ANY
    require_tu_lay: bool = False         # Bắt buộc/ưu tiên đối Từ láy

    def check_syllable(self, syl: str) -> list[str]:
        errs: list[str] = []
        p = phan_tich_tieng(syl)
        if self.bang_trac in ("B", "T") and p["bang_trac"] != self.bang_trac:
            errs.append(f"sai B/T (cần {self.bang_trac}, hiện là {p['bang_trac']})")
        if self.van and p["van"] != self.van:
            errs.append(f"lệch vần (cần '{self.van}', hiện là '{p['van']}')")
        if self.forbid_van and p["van"] == self.forbid_van:
            errs.append(f"lạc vận (trùng vần '{self.forbid_van}' ở câu không gieo vần)")
        if p["tieng"] in self.forbidden_words:
            errs.append(f"trùng chữ vần đã dùng ('{p['tieng']}')")
        return errs


def luat_cau(cau_1: str, i: int, tranh_tam_binh: bool = True) -> dict[str, Any]:
    """Hàm tương thích ngược với `NLP_vần_BT.ipynb`."""
    if not (1 <= i <= 8):
        raise ValueError(f"Số thứ tự câu i phải từ 1..8, nhận được: {i}")
    c1 = phan_tich_cau(cau_1)
    a = c1["mau_bt"][1]
    nhap_van = (c1["mau_bt"][6] == "B")
    x = a if GIONG_CAU_1[i - 1] else dao_thanh(a)
    co_van = (i in (1, 2, 4, 6, 8)) if nhap_van else (i in (2, 4, 6, 8))
    bt_rule: dict[int, str] = {2: x, 4: dao_thanh(x), 6: x, 7: "B" if co_van else "T"}
    if tranh_tam_binh and bt_rule[6] == "B" and bt_rule[7] == "B":
        bt_rule[5] = "T"
    return {
        "bang_trac": bt_rule,
        "van": (c1["van"] if nhap_van else None) if co_van else None,
        "nhap_van_cau_1": nhap_van,
    }


def kiem_tra(cau_1: str, cau: str, i: int, tranh_tam_binh: bool = True) -> list[str]:
    """Kiểm tra câu thứ `i` so với luật suy từ `cau_1` (danh sách rỗng = hợp lệ)."""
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
    Quản lý trạng thái Luật & Sinh Khung Mặt Nạ Sẵn (Pre-Masking) cho 8 câu Thất ngôn bát cú Đường luật.
    Hỗ trợ xuất Prompt theo đúng chuẩn Instruction Template `### Câu hỏi: ... ### Trả lời:` của `vinai/PhoGPT-4B-Chat`.
    """

    LOCATIVE_WORDS: frozenset[str] = frozenset(
        {"dưới", "trên", "bên", "trong", "ngoài", "giữa", "trước", "sau", "cạnh", "ven"}
    )

    def __init__(
        self,
        extractor: Optional[PoetryFeatureExtractor] = None,
        luat_ban_dau: str = "B",
        van_ban_dau: Optional[str] = None,
        nhap_van_cau_1: bool = True,
        tranh_tam_binh: bool = True,
        tranh_lac_van: bool = True,
    ):
        if luat_ban_dau not in ("B", "T"):
            raise ValueError("luat_ban_dau phải là 'B' hoặc 'T'")
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.luat_chinh: str = luat_ban_dau
        self.target_van: Optional[str] = (
            phan_tich_tieng(van_ban_dau)["van"]
            if van_ban_dau and len(van_ban_dau) > 0 and van_ban_dau not in VALID_RIME_SET
            else van_ban_dau
        )
        self.nhap_van_cau_1: bool = nhap_van_cau_1
        self.tranh_tam_binh: bool = tranh_tam_binh
        self.tranh_lac_van: bool = tranh_lac_van

        self.lines: dict[int, LineAnalysis] = {}
        self.used_rhyme_words: set[str] = set()

    def reset(self) -> None:
        self.lines.clear()
        self.used_rhyme_words.clear()

    def register_line(
        self,
        line_idx: int,
        cau: str,
        precomputed_bio_tags: Optional[list[str]] = None,
    ) -> LineAnalysis:
        if not (1 <= line_idx <= 8):
            raise ValueError("line_idx phải nằm trong 1..8")
        analysis = self.extractor.extract(
            cau,
            require_7_syllables=True,
            precomputed_bio_tags=precomputed_bio_tags,
        )
        self.lines[line_idx] = analysis

        if line_idx == 1:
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
        if not (1 <= line_idx <= 8):
            raise ValueError("line_idx phải từ 1..8")

        x = self.luat_chinh if GIONG_CAU_1[line_idx - 1] else dao_thanh(self.luat_chinh)
        rhyming_lines = (1, 2, 4, 6, 8) if self.nhap_van_cau_1 else (2, 4, 6, 8)
        co_van = line_idx in rhyming_lines
        t7 = "B" if co_van else "T"

        tone_map: dict[int, str] = {1: "ANY", 2: x, 3: "ANY", 4: dao_thanh(x), 5: "ANY", 6: x, 7: t7}
        if self.tranh_tam_binh and tone_map[6] == "B" and tone_map[7] == "B":
            tone_map[5] = "T"

        parallel_source: Optional[LineAnalysis] = None
        if line_idx == 4 and 3 in self.lines:
            parallel_source = self.lines[3]
        elif line_idx == 6 and 5 in self.lines:
            parallel_source = self.lines[5]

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
                c.morph_type = src_syl.morph_type
                c.origin_type = src_syl.origin_type
                c.require_tu_lay = src_syl.is_tu_lay
            constraints.append(c)

        return constraints

    @staticmethod
    def render_charpoet_mask(constraints: list[SlotConstraint], level: int = 3) -> str:
        """
        Biểu diễn mặt nạ 7 chữ theo phong cách Typed Mask (mở rộng từ CharPoet + 12 nhãn PhoBERT BIO):
        - level=1: Thanh điệu B/T + Vần (vd: `[M] [T] [M] [B] [M] [T] [B:vần=a]`)
        - level=2: Thêm biên từ `_` (vd: `[M]_[T] [M] [B] [M] [T] [B:vần=a]`)
        - level=3: Đầy đủ Thanh + POS + Nhãn Cấu tạo/Nguồn gốc từ (`LAY_TV`, `GHEP_HV`, `DON_HV`...) cho câu Đối (4 & 6)
        """
        slots: list[str] = []
        for c in constraints:
            head = c.bang_trac if c.bang_trac in ("B", "T") else "M"
            attrs = [head]
            if level >= 3:
                if c.pos != "ANY":
                    attrs.append(c.pos)
                if c.morph_type != "ANY" and c.origin_type != "ANY":
                    attrs.append(f"{c.morph_type}_{c.origin_type}")
                elif c.require_tu_lay:
                    attrs.append("LAY")
                elif c.morph_type != "ANY":
                    attrs.append(c.morph_type)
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
        return {
            "tone_mask": [c.bang_trac for c in constraints],
            "rime_mask": [c.van for c in constraints],
            "pos_mask": [c.pos for c in constraints],
            "word_bio_mask": [c.word_bio for c in constraints],
            "special_bio_mask": [c.special_bio for c in constraints],
            "morph_mask": [c.morph_type for c in constraints],
            "origin_mask": [c.origin_type for c in constraints],
            "tu_lay_mask": [c.require_tu_lay for c in constraints],
        }

    def get_full_poem_premask(self, level: int = 3) -> dict[int, str]:
        return {
            i: self.render_charpoet_mask(self.get_line_constraints(i), level=level)
            for i in range(1, 9)
        }

    def build_gpt_masked_prompt(
        self,
        topic: str,
        target_line_idx: Optional[int] = None,
        mask_level: int = 3,
        chat_format: str = "phogpt_m1",  # 'phogpt_m1' (chuẩn M1_qlora), 'phogpt_masked', hoặc 'plain'
    ) -> str:
        """
        Tạo Prompt đưa vào mô hình sinh thơ:
        - `chat_format="phogpt_m1"` (MẶC ĐỊNH — khớp 100% với trọng số `PhoGPT-Poetry/M1_qlora/final_adapter`):
          Tuyệt đối KHÔNG nhồi từ khóa luật thơ hay ký hiệu `[M:B:T]` vào text prompt (đúng quy ước Mục 4.4
          của `02_build_instructions.ipynb`). Sử dụng Dạng B cho Câu 1 và Dạng C (`Ngữ cảnh:` chữ thường)
          cho Câu 2..8, kết thúc tại `### Trả lời:` (không xuống dòng) để Khối 0/2 ép mặt nạ trực tiếp
          ở tầng `Prefix-Trie Constrained Decoding` + `PhoBERT BIO/POS Reranking`.
        - `chat_format="phogpt_masked"`: Chèn tường minh chuỗi Typed Pre-Mask vào trong `### Câu hỏi:`.
        - `chat_format="plain"`: Dạng văn bản tiếp nối thuần cho các base CausalLM (như GPT-2).
        """
        clean_topic = topic.strip()

        if chat_format == "phogpt_m1":
            prev_lower_lines = [
                " ".join(s.tieng for s in self.lines[idx].syllables)
                for idx in sorted(self.lines)
                if target_line_idx is None or idx < target_line_idx
            ]
            if not prev_lower_lines:
                # Khớp chính xác mẫu Dạng B lúc train M1_qlora
                instruction = f"Hãy viết một đoạn thơ về {clean_topic}, sử dụng ngôn ngữ cô đọng và giàu hình ảnh."
                return f"### Câu hỏi: {instruction}\n\n### Trả lời:"
            # Khớp chính xác mẫu Dạng C lúc train M1_qlora
            context_block = "\n".join(prev_lower_lines)
            instruction = f"Viết tiếp đoạn thơ về chủ đề {clean_topic}."
            return f"### Câu hỏi: {instruction}\n\nNgữ cảnh:\n{context_block}\n\n### Trả lời:"

        ten_luat = "Luật Bằng" if self.luat_chinh == "B" else "Luật Trắc"
        van_info = f"vần '{self.target_van}'" if self.target_van else "vần Bằng tự chọn ở chữ thứ 7"

        inst_lines = [
            "Sáng tác thơ Thất ngôn bát cú Đường luật (8 câu, mỗi câu đúng 7 chữ) giàu hình ảnh, đúng niêm luật.",
            f"Chủ đề: {clean_topic}",
            f"Quy chuẩn: {ten_luat}, gieo {van_info}. Ký hiệu mặt nạ: [B]=Bằng, [T]=Trắc, [M]=tự do, '_'=nối từ ghép/từ láy, LAY/GHEP/DON=từ láy/ghép/đơn, HV/TV=Hán-Việt/Thuần Việt.",
        ]

        if target_line_idx is None:
            inst_lines.append("Hãy điền đầy đủ 8 câu thơ theo khung mặt nạ sau (mỗi dòng chỉ viết đúng 7 chữ của câu thơ):")
            for idx, mask_str in self.get_full_poem_premask(level=mask_level).items():
                if idx in self.lines:
                    inst_lines.append(f"Câu {idx}: {self.lines[idx].raw_text}")
                else:
                    inst_lines.append(f"Câu {idx}: {mask_str}")
            instruction = "\n".join(inst_lines)
            if chat_format in ("phogpt", "phogpt_masked"):
                return f"### Câu hỏi:\n{instruction}\n\n### Trả lời:\n"
            return instruction + "\n\nBài thơ hoàn chỉnh:\n"

        if self.lines:
            prev_block = [
                f"Câu {idx}: {self.lines[idx].raw_text}"
                for idx in sorted(self.lines)
                if idx < target_line_idx
            ]
            if prev_block:
                inst_lines.append("Các câu thơ trước đã hoàn thành:\n" + "\n".join(prev_block))

        constraints = self.get_line_constraints(target_line_idx)
        mask_str = self.render_charpoet_mask(constraints, level=mask_level)
        inst_lines.append(f"Khung mặt nạ bắt buộc cho Câu {target_line_idx}: {mask_str}")
        if target_line_idx in (4, 6) and (target_line_idx - 1) in self.lines:
            prev_text = self.lines[target_line_idx - 1].raw_text
            inst_lines.append(
                f"Yêu cầu Đối: Câu {target_line_idx} phải đối thanh, đối từ loại và đối cấu tạo từ (Đơn/Ghép/Láy, Hán-Việt/Thuần Việt) với Câu {target_line_idx - 1} ('{prev_text}')."
            )
        inst_lines.append(f"Chỉ viết đúng 7 chữ của Câu {target_line_idx}, không giải thích hay đánh số đầu dòng.")
        instruction = "\n".join(inst_lines)

        if chat_format in ("phogpt", "phogpt_masked"):
            return f"### Câu hỏi:\n{instruction}\n\n### Trả lời:\n"
        return instruction + f"\nCâu {target_line_idx}:\n"

    def validate_line(
        self,
        line_idx: int,
        cau: str,
        check_parallel_pos: bool = False,
        allow_broad_parallel: bool = True,
    ) -> dict[str, Any]:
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
                        if rule.require_tu_lay and syl_feat.is_tu_lay:
                            broad_ok = True
                        elif {rule.pos, syl_feat.pos} <= {"V", "A"}:
                            broad_ok = True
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
