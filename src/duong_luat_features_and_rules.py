# -*- coding: utf-8 -*-
"""
Module 1 & 2: Trích xuất đặc trưng Đa nhiệm (Âm vị, Vần, Bằng/Trắc, Multi-Task PhoBERT
dự đoán đồng thời Từ loại `N / V / A / O` + 9/12 nhãn Cấu tạo/Nguồn gốc từ `BIO` + Vector ngữ nghĩa 768 chiều)
và Bộ Luật + Khung Mặt Nạ Sẵn (Pre-Masking) chuẩn thể thơ Thất Ngôn Bát Cú Đường Luật.

Tích hợp đầy đủ:
1. Trọng số `phobert-multitask-final` (`MultiTaskPhoBERTForTokenClassification` trên `vinai/phobert-base`)
   từ `phobert_tho` trên Google Drive:
   - Nhánh 1 (`bio_classifier`): `B-DON_HV, B-DON_TV, B-GHEP_HV, B-GHEP_TV, B-LAY_TV, I-GHEP_HV, I-GHEP_TV, I-LAY_TV, O`
     (Test BIO F1 = 99.96%).
   - Nhánh 2 (`pos_classifier`): `N` (Danh từ), `V` (Động từ), `A` (Tính từ), `O` (Từ loại khác / Hư từ)
     (Test POS Macro-F1 = 95.24%, Accuracy = 95.50%).
   - Trích xuất đồng thời vector ngữ cảnh 768 chiều của từng tiếng phục vụ chấm **Đối Ý nghĩa** ở Câu 3-4, 5-6.
2. Từ điển xác suất Từ loại âm tiết thơ (`SyllablePOSLexicon`) học trực tiếp từ 79.407 bài thơ
   trong `poems_clean_bio_pos_vncorenlp.jsonl` để dẫn hướng Danh/Động/Tính từ ngay trong lúc giải mã Prefix-Trie.
3. Đầy đủ luật Thất Ngôn Bát Cú Đường Luật: Niêm (1-8, 2-3, 4-5, 6-7), Luật B/T, Chống Hạ tam bình / Hạ tam trắc /
   Cô bình, Độc vận Bằng (chống trùng chữ vần & lạc vận), và Phép Đối 3 chiều ở Liên Thực (3-4) & Liên Luận (5-6):
   **Đối Thanh (B-T tương ứng) + Đối Từ loại (N/V/A/O & Đơn/Ghép/Láy × HV/TV) + Đối Ý nghĩa (Semantic Parallelism & Cấm Đồng tự đối)**.
"""

from __future__ import annotations

from collections import Counter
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
# SỐ LIỆU KẾT QUẢ FINE-TUNING MULTI-TASK PHOBERT (`BIO` + `POS N/V/A/O`) TRÊN DRIVE
# ==============================================================================

MULTITASK_BIO_LABELS: tuple[str, ...] = (
    "B-DON_HV",
    "B-DON_TV",
    "B-GHEP_HV",
    "B-GHEP_TV",
    "B-LAY_TV",
    "I-GHEP_HV",
    "I-GHEP_TV",
    "I-LAY_TV",
    "O",
)

# Tương thích ngược với bộ 12 nhãn của bản single-task `phobert-final`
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

POS_NVA_LABELS: tuple[str, ...] = ("A", "N", "O", "V")
POS_BIT_MAP: dict[str, int] = {"N": 1, "V": 2, "A": 4, "O": 8}

PHOBERT_MULTITASK_DRIVE_FILES: dict[str, str] = {
    "config.json": "1gkolrZ-SHo5Y4BZiUV07Bt8KrHd_Kww1",
    "label_list.json": "1UpyWVwgIBiW0LN8Nito3Im8O4Ew8UfAJ",
    "pos_label_list.json": "1VBqyop0p5_ZBvQ6vOSVOaLSbk4I0NI5J",
    "tokenizer_config.json": "1GJF9F_IxR88DE4JMuwM72QXXLYUSpNZ2",
    "added_tokens.json": "1mGIUQGIULmUvz5JUdwp1G4JTDBvQYvOZ",
    "vocab.txt": "16BMyWqOX_iX0rxfCFm_oi-CH4EvY9C5u",
    "bpe.codes": "1pmsdb-vXSXo5ie26jMepUhaBqYpQeMGb",
    "model.safetensors": "1j5cNYImT5h0KUoEDPjaM_sSoo52vblG9",
}

PHOBERT_SINGLE_DRIVE_FILES: dict[str, str] = {
    "config.json": "1H0jcpRvt797kR0eCS4gOATrXqRrKf2CX",
    "label_list.json": "1HqSbzYP3Ls346ezekFUfIAwWMlX6n9fh",
    "tokenizer_config.json": "1jpDOPF7IViJiSvNdyXVsOL8vKk2qmyLx",
    "added_tokens.json": "15ZMfwzOFOVBAH9golbNt_fuI5aOeOSdB",
    "vocab.txt": "1OPgoak2v25jEDRyzxX4ZkekW17bflcxM",
    "bpe.codes": "1JkKdCYktGsgaChjLEFrIhSA4DpOBlXGV",
    "model.safetensors": "1rAkqc_nhiCPWT6SbDQw6poWAtHe--lEI",
}

PHOBERT_MULTITASK_TRAINING_SUMMARY: dict[str, Any] = {
    "base_model": "vinai/phobert-base",
    "architecture": "MultiTaskPhoBERTForTokenClassification",
    "total_poems": 79407,
    "train_examples": 53971,
    "val_examples": 9520,
    "test_examples": 15916,
    "epochs": 6,
    "train_loss": 0.265370,
    "val_metrics": {
        "loss": 0.126847,
        "combined_f1": 0.975789,
        "bio_f1": 0.999571,
        "bio_precision": 0.999522,
        "bio_recall": 0.999620,
        "bio_accuracy": 0.999632,
        "pos_macro_f1": 0.952007,
        "pos_accuracy": 0.954712,
    },
    "test_metrics": {
        "loss": 0.126554,
        "combined_f1": 0.975989,
        "bio_f1": 0.999561,
        "bio_precision": 0.999491,
        "bio_recall": 0.999632,
        "bio_accuracy": 0.999620,
        "pos_macro_f1": 0.952417,
        "pos_accuracy": 0.955044,
    },
}


def print_phobert_training_report() -> None:
    """In bảng tổng hợp kết quả huấn luyện thực tế của `phobert-multitask-final` (BIO + POS N/V/A/O)."""
    s = PHOBERT_MULTITASK_TRAINING_SUMMARY
    vm = s["val_metrics"]
    tm = s["test_metrics"]
    print("=" * 84)
    print(f"BÁO CÁO TRỌNG SỐ KHỐI 2: {s['base_model']} -> phobert-multitask-final ({s['architecture']})")
    print(
        f"Tập dữ liệu : {s['total_poems']:,} bài thơ | "
        f"Train: {s['train_examples']:,} | Val: {s['val_examples']:,} | Test: {s['test_examples']:,}"
    )
    print(f"Nhãn BIO (9): {', '.join(MULTITASK_BIO_LABELS)}")
    print("Nhãn POS (4): N (Danh từ), V (Động từ), A (Tính từ), O (Từ loại khác / Hư từ)")
    print("-" * 84)
    print(
        f"{'Tập đánh giá':<14} | {'Loss':<9} | {'Combined F1':<11} | "
        f"{'BIO F1':<10} | {'POS Macro-F1':<12} | {'POS Accuracy':<12}"
    )
    print("-" * 84)
    print(
        f"{'Validation':<14} | {vm['loss']:<9.6f} | {vm['combined_f1']*100:<10.4f}% | "
        f"{vm['bio_f1']*100:<9.4f}% | {vm['pos_macro_f1']*100:<11.4f}% | {vm['pos_accuracy']*100:<11.4f}%"
    )
    print(
        f"{'Final Test':<14} | {tm['loss']:<9.6f} | {tm['combined_f1']*100:<10.4f}% | "
        f"{tm['bio_f1']*100:<9.4f}% | {tm['pos_macro_f1']*100:<11.4f}% | {tm['pos_accuracy']*100:<11.4f}%"
    )
    print("=" * 84)


def ensure_phobert_bio_checkpoint(
    preferred_dir: str = "/content/drive/MyDrive/phobert_tho/phobert-multitask-final",
    download_dir: str = "/content/phobert-multitask-final",
    auto_download_from_drive: bool = True,
) -> Optional[str]:
    """
    Ưu tiên tìm thư mục trọng số `phobert-multitask-final` (hoặc fallback `phobert-final`) trên Google Drive;
    nếu tài khoản Colab chưa gắn shortcut `phobert_tho`, tự động tải bộ trọng số `phobert-multitask-final`
    (có đầy đủ cả 2 đầu dự đoán BIO + POS N/V/A/O) từ Google Drive ID của nhóm qua `gdown`.
    """
    multitask_req = ("config.json", "model.safetensors", "vocab.txt", "bpe.codes", "pos_label_list.json")
    single_req = ("config.json", "model.safetensors", "vocab.txt", "bpe.codes")

    candidate_dirs = [
        preferred_dir,
        "/content/drive/MyDrive/phobert_tho/phobert-multitask-final",
        download_dir,
        "/content/drive/MyDrive/phobert_tho/phobert-final",
        "/content/phobert-final",
    ]
    # 1. Ưu tiên tuyệt đối checkpoint Multi-Task (có pos_label_list.json)
    for cand in candidate_dirs:
        if cand and os.path.isdir(cand) and all(os.path.exists(os.path.join(cand, fn)) for fn in multitask_req):
            return cand

    # 2. Tự tải `phobert-multitask-final` từ Google Drive ID nếu được bật
    if auto_download_from_drive:
        try:
            import gdown

            os.makedirs(download_dir, exist_ok=True)
            print(
                f">>> Đang tải trọng số Multi-Task `phobert-multitask-final` (BIO + POS N/V/A/O) về '{download_dir}'..."
            )
            for fname, file_id in PHOBERT_MULTITASK_DRIVE_FILES.items():
                dst = os.path.join(download_dir, fname)
                if not os.path.exists(dst):
                    gdown.download(f"https://drive.google.com/uc?id={file_id}", dst, quiet=False)
            if all(os.path.exists(os.path.join(download_dir, fn)) for fn in multitask_req):
                return download_dir
        except ImportError:
            print("[Lưu ý] Chưa cài `gdown` nên không tự tải phobert-multitask-final từ Drive ID.")
        except Exception as exc:
            print(f"[Lưu ý] Không tải được phobert-multitask-final qua gdown ({exc}); kiểm tra checkpoint cục bộ.")

    # 3. Fallback về checkpoint single-task nếu có sẵn trên đĩa
    for cand in candidate_dirs:
        if cand and os.path.isdir(cand) and all(os.path.exists(os.path.join(cand, fn)) for fn in single_req):
            return cand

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
    print("=" * 84)
    print(f"BÁO CÁO TRỌNG SỐ KHỐI 1: {s['base_model']} -> {s['run_name']}/final_adapter")
    print(
        f"Dữ liệu SFT : Train={s['train_samples']:,} | Val={s['val_samples']:,} (30% A / 40% B / 30% C, 0% Data Leakage)"
    )
    print(
        f"Cấu hình    : 4-bit NF4 | target_modules={s['target_modules']} | "
        f"r={s['lora_r']}, alpha={s['lora_alpha']}, lr={s['learning_rate']}, epochs={s['epochs']}"
    )
    print(f"Final Val Loss: {s['final_val_loss']:.4f}")
    print("-" * 84)
    print(f"{'Phiên bản':<15} | {'Test Loss ↓':<12} | {'Perplexity ↓':<13} | {'Distinct-1 ↑':<13} | {'Distinct-2 ↑':<13} | {'Lặp 3-gram ↓':<12}")
    print("-" * 84)
    print(f"{'M0_baseline':<15} | {m0['test_loss']:<12.4f} | {m0['perplexity']:<13.2f} | {m0['distinct_1']:<13.4f} | {m0['distinct_2']:<13.4f} | {m0['rep_3gram']:<12.4f}")
    print(f"{'M1_qlora':<15} | {m1['test_loss']:<12.4f} | {m1['perplexity']:<13.2f} | {m1['distinct_1']:<13.4f} | {m1['distinct_2']:<13.4f} | {m1['rep_3gram']:<12.4f}")
    print("=" * 84)


def ensure_phogpt_lora_adapter(
    preferred_dirs: tuple[str, ...] = (
        "/content/drive/MyDrive/PhoGPT-Poetry/checkpoints/M1_qlora/final_adapter",
        "/content/drive/MyDrive/PhoGPT_Poetry/checkpoints/M1_qlora/final_adapter",
    ),
    download_dir: str = "/content/phogpt-m1-qlora-adapter",
    auto_download_from_drive: bool = True,
) -> Optional[str]:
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
    Phân rã nhãn BIO của `phobert-multitask-final` thành `(bio_prefix, morph_type, origin_type)`:
    - `B-LAY_TV`  -> `('B', 'LAY', 'TV')`
    - `I-GHEP_HV` -> `('I', 'GHEP', 'HV')`
    - `B-DON_HV`  -> `('B', 'DON', 'HV')`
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

# Quy chuẩn từ loại về đúng 4 nhóm `N` (Danh từ), `V` (Động từ), `A` (Tính từ), `O` (Khác / Hư từ)
# đồng bộ 100% với `map_vncorenlp_pos` trong notebook `phobert-multitask-final`
NOUN_TAGS: frozenset[str] = frozenset({"N", "Np", "Nc", "Nu", "Ny", "Nb"})
VERB_TAGS: frozenset[str] = frozenset({"V", "Vb", "Vy"})
ADJ_TAGS: frozenset[str] = frozenset({"A", "Ab"})


def map_vncorenlp_pos_to_nvao(tag: str) -> str:
    """Ánh xạ nhãn từ loại VLSP2013 sang `N` (Danh), `V` (Động), `A` (Tính), `O` (Khác)."""
    if tag in NOUN_TAGS:
        return "N"
    if tag in VERB_TAGS:
        return "V"
    if tag in ADJ_TAGS:
        return "A"
    return "O"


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
# TỪ ĐIỂN XÁC SUẤT TỪ LOẠI THƠ (`SyllablePOSLexicon`: DANH `N` / ĐỘNG `V` / TÍNH `A` / KHÁC `O`)
# Học trực tiếp từ `poems_clean_bio_pos_vncorenlp.jsonl` + kho từ vựng thơ Đường luật nền tảng
# ==============================================================================

FALLBACK_LEXICON_POS_NVAO: dict[str, str] = {
    # Danh từ thơ Đường luật phổ biến (N)
    "ao": "N", "thu": "N", "xuân": "N", "hạ": "N", "đông": "N", "nước": "N", "lửa": "N",
    "chiếc": "N", "thuyền": "N", "đò": "N", "bến": "N", "sông": "N", "suối": "N", "biển": "N",
    "hồ": "N", "sóng": "N", "làn": "N", "khói": "N", "sương": "N", "mây": "N", "gió": "N",
    "mưa": "N", "nắng": "N", "trăng": "N", "nguyệt": "N", "nhật": "N", "sao": "N", "trời": "N",
    "đất": "N", "núi": "N", "non": "N", "sơn": "N", "hà": "N", "giang": "N", "đèo": "N",
    "rừng": "N", "cây": "N", "cỏ": "N", "lá": "N", "hoa": "N", "cành": "N", "gốc": "N",
    "trúc": "N", "mai": "N", "đào": "N", "liễu": "N", "sen": "N", "cúc": "N", "bèo": "N",
    "đá": "N", "cát": "N", "bờ": "N", "ngõ": "N", "đường": "N", "lối": "N", "dặm": "N",
    "nhà": "N", "cửa": "N", "hiên": "N", "thềm": "N", "sân": "N", "vườn": "N", "chợ": "N",
    "làng": "N", "quê": "N", "hương": "N", "quốc": "N", "gia": "N", "thành": "N", "lầu": "N",
    "gác": "N", "trướng": "N", "tường": "N", "màn": "N", "đèn": "N", "lò": "N", "gối": "N",
    "cần": "N", "câu": "N", "cá": "N", "chim": "N", "nhạn": "N", "én": "N", "cò": "N",
    "cuốc": "N", "gà": "N", "ngựa": "N", "người": "N", "khách": "N", "tiều": "N", "chú": "N",
    "kẻ": "N", "con": "N", "cái": "N", "cha": "N", "mẹ": "N", "chồng": "N", "vợ": "N",
    "thân": "N", "mình": "N", "lòng": "N", "tim": "N", "hồn": "N", "tâm": "N", "tình": "N",
    "duyên": "N", "nợ": "N", "phận": "N", "đời": "N", "kiếp": "N", "tuổi": "N", "năm": "N",
    "tháng": "N", "ngày": "N", "đêm": "N", "chiều": "N", "sớm": "N", "khuya": "N", "canh": "N",
    "buổi": "N", "mùa": "N", "bóng": "N", "hình": "N", "sắc": "N", "tiếng": "N", "lời": "N",
    "ý": "N", "thơ": "N", "rượu": "N", "chén": "N", "bầu": "N", "túi": "N", "áo": "N",
    "tóc": "N", "mắt": "N", "miệng": "N", "tay": "N", "chân": "N", "vai": "N", "mặt": "N",
    "nỗi": "N", "niềm": "N", "cõi": "N", "chốn": "N", "phương": "N", "miền": "N", "mảnh": "N",
    # Động từ thơ Đường luật phổ biến (V)
    "bước": "V", "đi": "V", "về": "V", "lại": "V", "qua": "V", "sang": "V", "tới": "V",
    "đến": "V", "dừng": "V", "đứng": "V", "ngồi": "V", "nằm": "V", "tựa": "V", "nghiêng": "V",
    "nhìn": "V", "ngắm": "V", "trông": "V", "ngóng": "V", "chờ": "V", "đợi": "V", "mong": "V",
    "nhớ": "V", "thương": "V", "yêu": "V", "ghét": "V", "giận": "V", "hờn": "V", "sầu": "V",
    "khóc": "V", "cười": "V", "than": "V", "hỏi": "V", "gọi": "V", "kêu": "V", "nghe": "V",
    "nói": "V", "kể": "V", "viết": "V", "ngâm": "V", "hát": "V", "ca": "V", "reo": "V",
    "bay": "V", "rơi": "V", "rụng": "V", "nở": "V", "tàn": "V", "phai": "V", "chảy": "V",
    "trôi": "V", "lướt": "V", "gợn": "V", "lay": "V", "đưa": "V", "thổi": "V", "chiếu": "V",
    "soi": "V", "tỏa": "V", "vương": "V", "quyện": "V", "chen": "V", "phủ": "V", "che": "V",
    "giăng": "V", "buông": "V", "thả": "V", "ôm": "V", "mang": "V", "gửi": "V", "trao": "V",
    "giữ": "V", "tìm": "V", "gặp": "V", "chia": "V", "xa": "V", "cách": "V", "hợp": "V",
    "tan": "V", "đốt": "V", "khua": "V", "giục": "V", "nhấp": "V", "uống": "V", "say": "V",
    "buôn": "V", "bán": "V", "nuôi": "V", "ăn": "V", "ở": "V", "lặn": "V", "lội": "V",
    "phá": "V", "dựng": "V", "xây": "V", "mở": "V", "khép": "V", "đóng": "V", "treo": "V",
    # Tính từ thơ Đường luật phổ biến (A)
    "lạnh": "A", "lẽo": "A", "ấm": "A", "nóng": "A", "mát": "A", "xanh": "A", "biếc": "A",
    "vàng": "A", "đỏ": "A", "hồng": "A", "trắng": "A", "đen": "A", "tím": "A", "bạc": "A",
    "trong": "A", "veo": "A", "đục": "A", "mờ": "A", "sáng": "A", "tối": "A", "tỏ": "A",
    "cao": "A", "thấp": "A", "sâu": "A", "cạn": "A", "rộng": "A", "dài": "A", "ngắn": "A",
    "nhỏ": "A", "bé": "A", "tẻo": "A", "teo": "A", "to": "A", "lớn": "A", "đầy": "A",
    "vơi": "A", "vắng": "A", "đông": "A", "thưa": "A", "ưa": "A", "buồn": "A", "vui": "A",
    "đau": "A", "mỏi": "A", "mệt": "A", "nhàn": "A", "khổ": "A", "nghèo": "A", "giàu": "A",
    "xưa": "A", "cũ": "A", "mới": "A", "trẻ": "A", "già": "A", "xế": "A", "tà": "A",
    "riêng": "A", "chung": "A", "thật": "A", "giả": "A", "thanh": "A", "tĩnh": "A", "lặng": "A",
    "êm": "A", "nhẹ": "A", "nặng": "A", "nhanh": "A", "chậm": "A", "khéo": "A", "hay": "A",
    "đẹp": "A", "xinh": "A", "thơm": "A", "ngọt": "A", "đắng": "A", "cay": "A", "mặn": "A",
    "lom": "A", "khom": "A", "lác": "A", "đác": "A", "bâng": "A", "khuâng": "A", "chập": "A", "chờn": "A",
    # Từ loại khác / Hư từ: số từ, giới từ, phó từ, đại từ, liên từ (O)
    "dưới": "O", "trên": "O", "bên": "O", "ngoài": "O", "giữa": "O", "trước": "O", "sau": "O",
    "theo": "O", "với": "O", "tại": "O", "từ": "O", "của": "O", "cho": "O",
    "một": "O", "hai": "O", "ba": "O", "bốn": "O", "năm": "O", "sáu": "O", "bảy": "O",
    "tám": "O", "chín": "O", "mười": "O", "trăm": "O", "nghìn": "O", "ngàn": "O", "vạn": "O",
    "vài": "O", "mấy": "O", "mỗi": "O", "mọi": "O", "những": "O", "các": "O",
    "ta": "O", "tôi": "O", "ai": "O", "đâu": "O", "nào": "O", "ấy": "O", "đây": "O",
    "đã": "O", "đang": "O", "sẽ": "O", "vẫn": "O", "còn": "O", "cũng": "O", "chẳng": "O",
    "không": "O", "chưa": "O", "hơi": "O", "rất": "O", "lắm": "O", "như": "O", "mà": "O",
}


class SyllablePOSLexicon:
    """
    Thống kê phân phối Từ loại (`N`, `V`, `A`, `O`) và Nguồn gốc từ (`HV`, `TV`) cho từng âm tiết
    từ tập dữ liệu `poems_clean_bio_pos_vncorenlp.jsonl` (79.407 bài thơ trong `phobert_tho`),
    giúp dẫn hướng Danh từ / Động từ / Tính từ theo thời gian thực ngay trong Prefix-Trie!
    """

    def __init__(
        self,
        bio_pos_jsonl_path: Optional[str] = None,
        max_rows: int = 25000,
        min_secondary_prob: float = 0.18,
    ):
        self.pos_counts: dict[str, Counter[str]] = {}
        self.origin_counts: dict[str, Counter[str]] = {}
        self.min_secondary_prob = min_secondary_prob

        # 1. Khởi tạo hạt giống từ từ điển thơ Đường luật cơ sở
        for word, p_tag in FALLBACK_LEXICON_POS_NVAO.items():
            self.pos_counts[word] = Counter({p_tag: 3})

        # 2. Học phân phối thực nghiệm từ `poems_clean_bio_pos_vncorenlp.jsonl` (nếu có)
        if bio_pos_jsonl_path and os.path.exists(bio_pos_jsonl_path):
            with open(bio_pos_jsonl_path, encoding="utf-8") as f:
                for idx, raw_line in enumerate(f):
                    if max_rows and idx >= max_rows:
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    words = row.get("words") or []
                    pos_labels = row.get("pos_labels") or []
                    bio_labels = row.get("bio_labels") or []

                    for w, p_lbl in zip(words, pos_labels):
                        wl = w.strip().lower()
                        if wl and p_lbl in POS_BIT_MAP:
                            if wl not in self.pos_counts:
                                self.pos_counts[wl] = Counter()
                            self.pos_counts[wl][p_lbl] += 1

                    for w, b_lbl in zip(words, bio_labels):
                        wl = w.strip().lower()
                        if not wl or b_lbl == "O":
                            continue
                        _, _, orig = parse_bio_lexical_tag(b_lbl)
                        if orig in ("HV", "TV"):
                            if wl not in self.origin_counts:
                                self.origin_counts[wl] = Counter()
                            self.origin_counts[wl][orig] += 1

    def get_pos_distribution(self, word: str) -> dict[str, float]:
        cnt = self.pos_counts.get(word.lower())
        if not cnt:
            return {}
        total = sum(cnt.values())
        if total <= 0:
            return {}
        return {k: v / total for k, v in cnt.items()}

    def get_dominant_pos(self, word: str) -> str:
        cnt = self.pos_counts.get(word.lower())
        if not cnt:
            return "ANY"
        return cnt.most_common(1)[0][0]

    def get_pos_bits(self, word: str) -> tuple[int, int]:
        """Trả về `(valid_pos_bitmask, dominant_pos_bit)` cho phép toán bit O(1) trên cây Trie."""
        dist = self.get_pos_distribution(word)
        if not dist:
            return 0, 0
        dom_tag = max(dist.items(), key=lambda kv: kv[1])[0]
        dom_bit = POS_BIT_MAP.get(dom_tag, 0)
        valid_bits = dom_bit
        for tag, prob in dist.items():
            if prob >= self.min_secondary_prob:
                valid_bits |= POS_BIT_MAP.get(tag, 0)
        return valid_bits, dom_bit

    def get_dominant_origin(self, word: str) -> str:
        cnt = self.origin_counts.get(word.lower())
        if not cnt:
            return "ANY"
        return cnt.most_common(1)[0][0]


# ==============================================================================
# PHẦN 1B: KIẾN TRÚC MULTI-TASK PHOBERT (`BIO` + `POS N/V/A/O`) & BỘ SUY LUẬN
#          ĐỒNG BỘ 100% VỚI NOTEBOOK `phobert-multitask-final` TRÊN GOOGLE DRIVE
# ==============================================================================

def _build_multitask_phobert_class() -> Any:
    """Khởi tạo lớp `MultiTaskPhoBERTForTokenClassification` kế thừa `RobertaPreTrainedModel`."""
    import torch.nn as nn
    from transformers import RobertaModel, RobertaPreTrainedModel

    class MultiTaskPhoBERTForTokenClassification(RobertaPreTrainedModel):
        def __init__(self, config: Any):
            super().__init__(config)
            self.num_bio_labels = getattr(config, "num_bio_labels", len( getattr(config, "id2label", MULTITASK_BIO_LABELS) ))
            self.num_pos_labels = getattr(config, "num_pos_labels", 4)
            self.pos_loss_weight = getattr(config, "pos_loss_weight", 1.0)

            self.roberta = RobertaModel(config, add_pooling_layer=False)
            dropout_prob = (
                config.classifier_dropout
                if getattr(config, "classifier_dropout", None) is not None
                else config.hidden_dropout_prob
            )
            self.dropout = nn.Dropout(dropout_prob)
            self.bio_classifier = nn.Linear(config.hidden_size, self.num_bio_labels)
            self.pos_classifier = nn.Linear(config.hidden_size, self.num_pos_labels)

            self.post_init()

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            labels: Any = None,
            pos_labels: Any = None,
            return_hidden_states: bool = False,
        ) -> dict[str, Any]:
            outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state
            seq_out = self.dropout(last_hidden)

            bio_logits = self.bio_classifier(seq_out)
            pos_logits = self.pos_classifier(seq_out)

            loss = None
            if labels is not None and pos_labels is not None:
                loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
                loss_bio = loss_fn(bio_logits.view(-1, self.num_bio_labels), labels.view(-1))
                loss_pos = loss_fn(pos_logits.view(-1, self.num_pos_labels), pos_labels.view(-1))
                loss = loss_bio + self.pos_loss_weight * loss_pos

            result: dict[str, Any] = {
                "loss": loss,
                "bio_logits": bio_logits,
                "pos_logits": pos_logits,
            }
            if return_hidden_states:
                result["hidden_states"] = last_hidden
            return result

    return MultiTaskPhoBERTForTokenClassification


class BIOTokenClassifier:
    """
    Wrapper suy luận đa năng cho Khối 2:
    - Tự động nhận diện `MultiTaskPhoBERTForTokenClassification` (`phobert-multitask-final`) để dự đoán
      ĐỒNG THỜI trong 1 lần chạy:
      1. Nhãn cấu tạo & nguồn gốc từ `BIO` (`DON_HV`, `GHEP_HV`, `LAY_TV`...)
      2. Nhãn từ loại `POS` (`N`: Danh từ, `V`: Động từ, `A`: Tính từ, `O`: Khác)
      3. Vector biểu diễn ngữ cảnh 768 chiều (`syllable_embeddings` [7, 768] & `line_embedding` [768])
         để tính **Độ tương đồng Đối Ý nghĩa (Semantic Parallelism)** giữa Câu 3-4 và Câu 5-6!
    - Vẫn tương thích ngược hoàn toàn với checkpoint đơn nhiệm `phobert-final`.
    """

    def __init__(self, model_dir: str, device: Optional[str] = None):
        import torch
        from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer, RobertaConfig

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

        cfg_dict: dict[str, Any] = {}
        cfg_json_path = os.path.join(model_dir, "config.json")
        if os.path.exists(cfg_json_path):
            with open(cfg_json_path, encoding="utf-8") as f:
                cfg_dict = json.load(f)

        archs = cfg_dict.get("architectures") or []
        pos_json_path = os.path.join(model_dir, "pos_label_list.json")
        self.is_multitask: bool = (
            "MultiTaskPhoBERTForTokenClassification" in archs
            or "num_pos_labels" in cfg_dict
            or os.path.exists(pos_json_path)
        )

        label_json = os.path.join(model_dir, "label_list.json")
        if os.path.exists(label_json):
            with open(label_json, encoding="utf-8") as f:
                self.label_list: list[str] = json.load(f)
        else:
            id2label = cfg_dict.get("id2label") or {}
            self.label_list = [id2label[str(i)] if str(i) in id2label else id2label[i] for i in range(len(id2label))]

        if self.is_multitask:
            if os.path.exists(pos_json_path):
                with open(pos_json_path, encoding="utf-8") as f:
                    self.pos_label_list: list[str] = json.load(f)
            elif "pos_id2label" in cfg_dict:
                pid2l = cfg_dict["pos_id2label"]
                self.pos_label_list = [pid2l[str(i)] if str(i) in pid2l else pid2l[i] for i in range(len(pid2l))]
            else:
                self.pos_label_list = list(POS_NVA_LABELS)

            MultiTaskCls = _build_multitask_phobert_class()
            r_cfg = RobertaConfig.from_pretrained(model_dir)
            r_cfg.num_bio_labels = getattr(r_cfg, "num_bio_labels", len(self.label_list))
            r_cfg.num_pos_labels = getattr(r_cfg, "num_pos_labels", len(self.pos_label_list))
            self.model = MultiTaskCls.from_pretrained(model_dir, config=r_cfg).to(self.device)
        else:
            self.pos_label_list = []
            cfg = AutoConfig.from_pretrained(model_dir)
            self.model = AutoModelForTokenClassification.from_pretrained(model_dir, config=cfg).to(self.device)

        self.model.eval()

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
        self.unk_id: int = self.tokenizer.unk_token_id if self.tokenizer.unk_token_id is not None else 0

    def predict_rich(
        self,
        syllables: list[str],
        return_embeddings: bool = True,
    ) -> dict[str, Any]:
        """
        Dự đoán đồng thời cho danh sách tiếng `syllables`:
        - `bio_tags`: list[str]
        - `pos_tags`: Optional[list[str]] (`N`, `V`, `A`, `O` nếu là `phobert-multitask-final`)
        - `syllable_embeddings`: Optional[list[list[float]]] (vector đơn vị L2 kích thước 768 cho từng tiếng)
        - `line_embedding`: Optional[list[float]] (vector đơn vị L2 kích thước 768 đại diện ngữ nghĩa toàn câu)
        """
        import torch
        import torch.nn.functional as F

        if not syllables:
            return {"bio_tags": [], "pos_tags": None, "syllable_embeddings": None, "line_embedding": None}

        input_ids: list[int] = [self.bos_id]
        word_first_pos: list[Optional[int]] = []
        max_len = 256

        for syl in syllables:
            sub_ids = self.tokenizer.encode(syl.strip().lower(), add_special_tokens=False)
            if not sub_ids:
                sub_ids = [self.unk_id]
            if len(input_ids) + len(sub_ids) > max_len - 1:
                word_first_pos.append(None)
                continue
            word_first_pos.append(len(input_ids))
            input_ids.extend(sub_ids)

        input_ids.append(self.eos_id)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(input_tensor, device=self.device)

        with torch.no_grad():
            if self.is_multitask:
                out = self.model(
                    input_ids=input_tensor,
                    attention_mask=attn_mask,
                    return_hidden_states=return_embeddings,
                )
                bio_pred_ids = torch.argmax(out["bio_logits"][0], dim=-1).cpu().tolist()
                pos_pred_ids = torch.argmax(out["pos_logits"][0], dim=-1).cpu().tolist()
                hidden = out.get("hidden_states")[0] if return_embeddings else None
            else:
                out = self.model(
                    input_ids=input_tensor,
                    attention_mask=attn_mask,
                    output_hidden_states=return_embeddings,
                )
                bio_pred_ids = torch.argmax(out.logits[0], dim=-1).cpu().tolist()
                pos_pred_ids = None
                hidden = out.hidden_states[-1][0] if (return_embeddings and out.hidden_states) else None

        bio_tags: list[str] = []
        pos_tags: Optional[list[str]] = [] if self.is_multitask else None
        syl_vecs = []

        for pos in word_first_pos:
            if pos is None or pos >= len(bio_pred_ids):
                bio_tags.append("O")
                if pos_tags is not None:
                    pos_tags.append("O")
                if hidden is not None:
                    syl_vecs.append(torch.zeros(hidden.shape[-1], device=hidden.device))
            else:
                bio_tags.append(self.label_list[bio_pred_ids[pos]])
                if pos_tags is not None and pos_pred_ids is not None:
                    pos_tags.append(self.pos_label_list[pos_pred_ids[pos]])
                if hidden is not None:
                    syl_vecs.append(hidden[pos])

        syl_emb_list: Optional[list[list[float]]] = None
        line_emb_list: Optional[list[float]] = None
        if hidden is not None and syl_vecs:
            stacked = torch.stack(syl_vecs, dim=0).float()  # [n_syl, 768]
            norm_syl = F.normalize(stacked, p=2, dim=-1)
            mean_line = F.normalize(stacked.mean(dim=0, keepdim=True), p=2, dim=-1)[0]
            syl_emb_list = norm_syl.cpu().tolist()
            line_emb_list = mean_line.cpu().tolist()

        return {
            "bio_tags": bio_tags,
            "pos_tags": pos_tags,
            "syllable_embeddings": syl_emb_list,
            "line_embedding": line_emb_list,
        }

    def predict_syllable_tags(self, syllables: list[str]) -> list[str]:
        """API tương thích ngược: chỉ trả về danh sách nhãn BIO."""
        return self.predict_rich(syllables, return_embeddings=False)["bio_tags"]


class VnCoreNLPWrapper:
    """Tích hợp VnCoreNLP (`wseg`, `pos`) bổ trợ tách từ & gán nhãn POS khi chạy độc lập."""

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
            candidates.extend(["/content/vncorenlp", "/content/vncorenlp_model", "/tmp/vncorenlp_model"])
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
    pos: str = "O"                 # Nhãn POS chuẩn 4 lớp: 'N' (Danh), 'V' (Động), 'A' (Tính), 'O' (Khác)
    pos_raw: str = "O"             # Nhãn POS chi tiết gốc từ VnCoreNLP (nếu có)
    word_bio: str = "B"            # Biên từ: 'B' | 'I'
    special_bio: str = "O"         # Nhãn từ phobert-multitask-final: B-DON_HV, B-GHEP_HV, B-LAY_TV, ...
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
    syllable_embeddings: Optional[list[list[float]]] = field(default=None, repr=False)
    line_embedding: Optional[list[float]] = field(default=None, repr=False)

    def format_table(self) -> str:
        """In bảng đặc trưng 7 chữ tích hợp Vần, POS (N/V/A/O), PhoBERT BIO và B/T."""
        header = (
            f"{'VT':<3} | {'Tiếng':<9} | {'Vần':<6} | {'POS(N/V/A)':<10} | "
            f"{'Biên':<4} | {'PhoBERT BIO':<11} | {'Cấu tạo':<7} | {'Gốc':<4} | {'B/T':<3}"
        )
        sep = "-" * len(header)
        pos_names = {"N": "N(Danh)", "V": "V(Động)", "A": "A(Tính)", "O": "O(Khác)"}
        rows = [header, sep]
        for s in self.syllables:
            morph = s.morph_type if s.morph_type != "ANY" else ("LAY" if s.is_tu_lay else "-")
            orig = s.origin_type if s.origin_type != "ANY" else "-"
            p_disp = pos_names.get(s.pos, s.pos)
            rows.append(
                f"{s.index:<3} | {s.tieng:<9} | {s.van:<6} | {p_disp:<10} | "
                f"{s.word_bio:<4} | {s.special_bio:<11} | {morph:<7} | {orig:<4} | {s.bang_trac:<3}"
            )
        return "\n".join(rows)


def compute_couplet_semantic_similarity(
    prev_analysis: LineAnalysis,
    cand_analysis: LineAnalysis,
) -> dict[str, float]:
    """
    Chấm điểm **Đối Ý nghĩa (Semantic Parallelism)** giữa câu trên (Câu 3 / Câu 5) và câu dưới (Câu 4 / Câu 6):
    1. `slot_cosine`: Trung bình độ tương đồng cosine giữa các cặp vector ngữ cảnh 768 chiều của PhoBERT
       tại cùng vị trí `i = 1..7` (trong không gian nhúng PhoBERT, các cặp từ cùng trường nghĩa hoặc phản nghĩa
       đối xứng như `núi <-> sông`, `nhớ <-> thương`, `trăng <-> gió`, `buồn <-> vui` có cosine cao 0.55–0.88).
    2. `line_cosine`: Độ gắn kết chủ đề toàn câu giữa hai vế đối.
    3. `same_slot_repeats`: Số vị trí bị phạm lỗi **Đồng tự đối** (lặp lại y hệt chữ của câu trên tại cùng cột `i`).
    """
    prev_words = [s.tieng for s in prev_analysis.syllables]
    cand_words = [s.tieng for s in cand_analysis.syllables]
    same_slot_repeats = sum(1 for a, b in zip(prev_words, cand_words) if a == b)

    slot_cos = 0.0
    line_cos = 0.0
    has_emb = (
        prev_analysis.syllable_embeddings is not None
        and cand_analysis.syllable_embeddings is not None
        and len(prev_analysis.syllable_embeddings) == 7
        and len(cand_analysis.syllable_embeddings) == 7
    )

    if has_emb:
        slot_sims: list[float] = []
        for idx in range(7):
            if prev_words[idx] == cand_words[idx]:
                # Phạm Đồng tự đối -> không thưởng điểm tương đồng ngữ nghĩa tại vị trí lặp chữ
                slot_sims.append(0.0)
            else:
                v1 = prev_analysis.syllable_embeddings[idx]
                v2 = cand_analysis.syllable_embeddings[idx]
                dot = sum(x * y for x, y in zip(v1, v2))
                slot_sims.append(max(0.0, min(1.0, dot)))
        slot_cos = sum(slot_sims) / 7.0

        if prev_analysis.line_embedding and cand_analysis.line_embedding:
            raw_lcos = sum(x * y for x, y in zip(prev_analysis.line_embedding, cand_analysis.line_embedding))
            # Điểm ngọt (sweet-spot) cho vế đối: liên kết chặt chủ đề (0.55-0.90) nhưng không sao chép y nguyên (>0.96)
            if raw_lcos > 0.96:
                line_cos = max(0.0, 1.0 - (raw_lcos - 0.96) * 10.0) * 0.5
            else:
                line_cos = max(0.0, min(1.0, raw_lcos))
    else:
        # Fallback khi không chạy neural backbone: chấm đối xứng cấu trúc thực từ (N/V/A) khác mặt chữ
        content_matches = sum(
            1
            for s1, s2 in zip(prev_analysis.syllables, cand_analysis.syllables)
            if s1.tieng != s2.tieng and s1.pos == s2.pos and s1.pos in ("N", "V", "A")
        )
        slot_cos = content_matches / 7.0
        line_cos = slot_cos

    combined = 0.65 * slot_cos + 0.35 * line_cos - 0.35 * same_slot_repeats
    return {
        "semantic_score": round(max(0.0, combined), 4),
        "slot_cosine": round(slot_cos, 4),
        "line_cosine": round(line_cos, 4),
        "same_slot_repeats": float(same_slot_repeats),
    }


class PoetryFeatureExtractor:
    """
    Bộ trích xuất đặc trưng hợp nhất cho Khối 2:
    - Ưu tiên dùng trực tiếp `MultiTaskPhoBERTForTokenClassification` (`phobert-multitask-final`) để lấy
      đồng thời **POS (`N` / `V` / `A` / `O`)**, **BIO (`DON`/`GHEP`/`LAY` × `HV`/`TV`)** và **Vector ngữ nghĩa 768d**.
    - Kết hợp thêm `VnCoreNLP` (nếu bật) hoặc `SyllablePOSLexicon` (từ `poems_clean_bio_pos_vncorenlp.jsonl`)
      làm nguồn bổ trợ/fallback tin cậy.
    """

    def __init__(
        self,
        bio_model_dir: Optional[str] = None,
        pos_lexicon: Optional[SyllablePOSLexicon] = None,
        bio_pos_jsonl_path: Optional[str] = None,
        use_vncorenlp: bool = False,
        vncorenlp_dir: Optional[str] = None,
        auto_download_vncorenlp: bool = False,
        device: Optional[str] = None,
    ):
        self.bio_classifier: Optional[BIOTokenClassifier] = None
        if bio_model_dir and os.path.exists(bio_model_dir):
            self.bio_classifier = BIOTokenClassifier(bio_model_dir, device=device)

        self.pos_lexicon = pos_lexicon or SyllablePOSLexicon(bio_pos_jsonl_path=bio_pos_jsonl_path)

        # Nếu đã có Multi-Task PhoBERT dự đoán trực tiếp POS (Macro-F1 = 95.24%), không bắt buộc tốn RAM chạy JVM VnCoreNLP
        self.vncorenlp: Optional[VnCoreNLPWrapper] = None
        should_load_vncore = use_vncorenlp and (
            self.bio_classifier is None or not self.bio_classifier.is_multitask
        )
        if should_load_vncore:
            try:
                self.vncorenlp = VnCoreNLPWrapper(
                    save_dir=vncorenlp_dir,
                    auto_download=auto_download_vncorenlp,
                )
            except Exception as exc:
                print(f"[Lưu ý] Chưa nạp VnCoreNLP ({exc}); sử dụng POS từ Multi-Task PhoBERT / Lexicon.")

    def extract(
        self,
        cau: str,
        require_7_syllables: bool = True,
        precomputed_bio_tags: Optional[list[str]] = None,
        precomputed_pos_tags: Optional[list[str]] = None,
        return_embeddings: bool = True,
    ) -> LineAnalysis:
        tieng_list = tach_tieng(cau)
        if require_7_syllables and len(tieng_list) != 7:
            raise ValueError(f"Câu thơ cần đúng 7 chữ, hiện có {len(tieng_list)} chữ: {cau!r}")

        phon_list = [phan_tich_tieng(t) for t in tieng_list]
        n = len(phon_list)

        raw_pos_list = ["O"] * n
        nvao_pos_list: list[Optional[str]] = [None] * n
        word_bio_list = ["B"] * n

        # 1. Nguồn chính: Multi-Task PhoBERT (`phobert-multitask-final`: BIO + POS N/V/A/O + Embeddings 768d)
        special_bio_list = ["O"] * n
        syl_embeddings: Optional[list[list[float]]] = None
        line_embedding: Optional[list[float]] = None

        if precomputed_bio_tags is not None and len(precomputed_bio_tags) == n:
            special_bio_list = list(precomputed_bio_tags)
            if precomputed_pos_tags is not None and len(precomputed_pos_tags) == n:
                nvao_pos_list = [map_vncorenlp_pos_to_nvao(p) if p not in POS_BIT_MAP else p for p in precomputed_pos_tags]
        elif self.bio_classifier is not None and n > 0:
            rich = self.bio_classifier.predict_rich(tieng_list, return_embeddings=return_embeddings)
            special_bio_list = rich["bio_tags"]
            syl_embeddings = rich["syllable_embeddings"]
            line_embedding = rich["line_embedding"]
            if rich["pos_tags"] is not None and len(rich["pos_tags"]) == n:
                for i, p_tag in enumerate(rich["pos_tags"]):
                    nvao_pos_list[i] = p_tag if p_tag in POS_BIT_MAP else "O"
                    raw_pos_list[i] = nvao_pos_list[i]

        # 2. Nguồn bổ trợ: VnCoreNLP (khi chạy offline hoặc dùng checkpoint đơn nhiệm cũ)
        if self.vncorenlp is not None and n > 0:
            clean_text = " ".join(tach_tieng_giu_hoa(cau))
            annotated = self.vncorenlp.annotate_7_syllables(clean_text)
            if len(annotated) == n:
                for i, (_, r_pos, w_bio) in enumerate(annotated):
                    raw_pos_list[i] = r_pos
                    if nvao_pos_list[i] is None:
                        nvao_pos_list[i] = map_vncorenlp_pos_to_nvao(r_pos)
                    word_bio_list[i] = w_bio

        # 3. Fallback từ SyllablePOSLexicon cho bất kỳ vị trí nào chưa có nhãn POS
        final_pos_list: list[str] = []
        for i, p in enumerate(phon_list):
            if nvao_pos_list[i] is not None:
                final_pos_list.append(nvao_pos_list[i] or "O")
            else:
                dom = self.pos_lexicon.get_dominant_pos(p["tieng"])
                resolved = dom if dom in POS_BIT_MAP else "O"
                final_pos_list.append(resolved)
                raw_pos_list[i] = resolved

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
            origin_list[i] = origin if origin != "ANY" else self.pos_lexicon.get_dominant_origin(phon_list[i]["tieng"])
            if morph == "LAY":
                is_tu_lay_list[i] = True
                tu_lay_type_list[i] = tag

        # 4. Bổ sung nhận diện Từ láy âm vị học cho các cặp tiếng liền kề
        i = 0
        while i < n - 1:
            is_seg_pair = (word_bio_list[i] == "B" and word_bio_list[i + 1] == "I")
            has_seg = (self.vncorenlp is not None) or (self.bio_classifier is not None)
            tl_type = detect_tu_lay_pair(
                tieng_list[i],
                tieng_list[i + 1],
                is_segmented_word=(is_seg_pair if has_seg else False),
            )
            if tl_type is not None:
                is_tu_lay_list[i] = True
                is_tu_lay_list[i + 1] = True
                tu_lay_type_list[i] = tu_lay_type_list[i] or tl_type
                tu_lay_type_list[i + 1] = tu_lay_type_list[i + 1] or tl_type
                if morph_list[i] == "ANY" and morph_list[i + 1] == "ANY":
                    morph_list[i] = "LAY"
                    morph_list[i + 1] = "LAY"
                if special_bio_list[i] == "O" and special_bio_list[i + 1] == "O":
                    word_bio_list[i] = "B"
                    word_bio_list[i + 1] = "I"
                    special_bio_list[i] = "B-LAY_TV"
                    special_bio_list[i + 1] = "I-LAY_TV"
                if final_pos_list[i] == "O" and final_pos_list[i + 1] == "O":
                    final_pos_list[i] = "A"
                    final_pos_list[i + 1] = "A"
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
                pos=final_pos_list[idx],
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
            syllable_embeddings=syl_embeddings,
            line_embedding=line_embedding,
        )


# ==============================================================================
# PHẦN 2: LUẬT THẤT NGÔN BÁT CÚ ĐƯỜNG LUẬT CHUẨN & PHÉP ĐỐI 3 CHIỀU (CÂU 3-4, 5-6)
# ==============================================================================

# Quy tắc Niêm chuẩn: Câu 1-8, 2-3, 4-5, 6-7 cùng nhóm thanh (1,4,5,8 giống Câu 1; 2,3,6,7 ngược Câu 1)
GIONG_CAU_1: tuple[bool, ...] = (True, False, False, True, True, False, False, True)
NIEM_PAIRS: tuple[tuple[int, int], ...] = ((1, 8), (2, 3), (4, 5), (6, 7))
DOI_COUPLETS: tuple[tuple[int, int], ...] = ((3, 4), (5, 6))


def dao_thanh(bt: str) -> str:
    return "T" if bt == "B" else "B"


@dataclass
class SlotConstraint:
    """Ràng buộc đầy đủ cho 1 vị trí tiếng (1..7) trong câu thơ Thất ngôn bát cú Đường luật."""
    index: int
    bang_trac: str = "ANY"                    # Ràng buộc thanh cứng: 'B', 'T', hoặc 'ANY'
    preferred_bang_trac: Optional[str] = None # Thanh ưu tiên đối xứng (B <-> T ở vị trí 1, 3 của Câu 4 & 6)
    van: Optional[str] = None                 # Hiệp vần Bằng ở vị trí 7 các câu gieo vần
    forbid_van: Optional[str] = None          # Cấm lạc vận ở vị trí 7 các câu không gieo vần (3, 5, 7)
    forbidden_words: set[str] = field(default_factory=set)  # Cấm trùng chữ vần hoặc cấm Đồng tự đối!
    counterpart_word: Optional[str] = None    # Chữ tương ứng ở câu trên (Câu 3/5) để kiểm tra đối nghĩa & cấm lặp
    pos: str = "ANY"                          # Đối từ loại chuẩn 4 lớp: 'N' (Danh), 'V' (Động), 'A' (Tính), 'O' (Khác)
    word_bio: str = "ANY"                     # Đối biên từ 'B' / 'I'
    special_bio: str = "ANY"                  # Nhãn PhoBERT BIO chi tiết
    morph_type: str = "ANY"                   # Đối cấu tạo từ: DON | GHEP | LAY | ANY
    origin_type: str = "ANY"                  # Đối nguồn gốc từ: HV | TV | ANY
    require_tu_lay: bool = False              # Thuộc vị trí từ láy cần đối xứng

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
            if self.counterpart_word and p["tieng"] == self.counterpart_word:
                errs.append(f"phạm Đồng tự đối (lặp nguyên chữ '{p['tieng']}' ở cùng vị trí câu trên)")
            else:
                errs.append(f"trùng chữ vần đã dùng ('{p['tieng']}')")
        return errs


def luat_cau(
    cau_1: str,
    i: int,
    tranh_tam_binh: bool = True,
    tranh_tam_trac: bool = True,
) -> dict[str, Any]:
    """Hàm tương thích ngược với `NLP_vần_BT.ipynb` (bổ sung chống Hạ tam bình & Hạ tam trắc)."""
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
    elif tranh_tam_trac and bt_rule[6] == "T" and bt_rule[7] == "T":
        bt_rule[5] = "B"
    return {
        "bang_trac": bt_rule,
        "van": (c1["van"] if nhap_van else None) if co_van else None,
        "nhap_van_cau_1": nhap_van,
    }


def kiem_tra(
    cau_1: str,
    cau: str,
    i: int,
    tranh_tam_binh: bool = True,
    tranh_tam_trac: bool = False,
) -> list[str]:
    """Kiểm tra câu thứ `i` so với luật suy từ `cau_1` (danh sách rỗng = hợp lệ)."""
    p = phan_tich_cau(cau)
    l = luat_cau(cau_1, i, tranh_tam_binh=tranh_tam_binh, tranh_tam_trac=tranh_tam_trac)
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
    Quản lý toàn diện Luật Thất Ngôn Bát Cú Đường Luật (Đề - Thực - Luận - Kết):
    - Đảm bảo đúng Luật Bằng/Trắc, Niêm (1-8, 2-3, 4-5, 6-7), Độc vận Bằng (cấm trùng vần & lạc vận),
      chống Hạ tam bình (`B-B-B`), chống Hạ tam trắc (`T-T-T`) và cứu Cô bình.
    - Kiểm soát chặt chẽ **Phép Đối ở Cặp Thực (Câu 3-4) và Cặp Luận (Câu 5-6)** trên cả 3 bình diện:
      1. **Đối Thanh (`B <-> T` tương ứng):** Khóa cứng đảo thanh ở `2, 4, 5, 6, 7` và ưu tiên/khóa đảo thanh ở `1, 3`.
      2. **Đối Từ loại (`N <-> N`, `V <-> V`, `A <-> A`, `O <-> O` & `DON/GHEP/LAY` × `HV/TV`).**
      3. **Đối Ý nghĩa (Semantic Parallelism & Cấm Đồng tự đối tại cùng vị trí `1..7`).**
    """

    def __init__(
        self,
        extractor: Optional[PoetryFeatureExtractor] = None,
        luat_ban_dau: str = "B",
        van_ban_dau: Optional[str] = None,
        nhap_van_cau_1: bool = True,
        tranh_tam_binh: bool = True,
        tranh_tam_trac: bool = True,
        tranh_lac_van: bool = True,
        strict_couplet_tone_7slots: bool = False,
        forbid_same_slot_word_in_couplet: bool = True,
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
        self.tranh_tam_trac: bool = tranh_tam_trac
        self.tranh_lac_van: bool = tranh_lac_van
        self.strict_couplet_tone_7slots: bool = strict_couplet_tone_7slots
        self.forbid_same_slot_word_in_couplet: bool = forbid_same_slot_word_in_couplet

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
        precomputed_pos_tags: Optional[list[str]] = None,
    ) -> LineAnalysis:
        if not (1 <= line_idx <= 8):
            raise ValueError("line_idx phải nằm trong 1..8")
        analysis = self.extractor.extract(
            cau,
            require_7_syllables=True,
            precomputed_bio_tags=precomputed_bio_tags,
            precomputed_pos_tags=precomputed_pos_tags,
            return_embeddings=True,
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
        elif self.tranh_tam_trac and tone_map[6] == "T" and tone_map[7] == "T":
            tone_map[5] = "B"

        parallel_source: Optional[LineAnalysis] = None
        if line_idx == 4 and 3 in self.lines:
            parallel_source = self.lines[3]
        elif line_idx == 6 and 5 in self.lines:
            parallel_source = self.lines[5]

        own_line = self.lines.get(line_idx)
        own_rhyme_word = own_line.syllables[6].tieng if own_line else None
        rhyme_forbid_words = {w for w in self.used_rhyme_words if w != own_rhyme_word}

        constraints: list[SlotConstraint] = []
        for pos_1based in range(1, 8):
            forbid_set: set[str] = set(rhyme_forbid_words) if (pos_1based == 7 and co_van) else set()
            req_bt = tone_map[pos_1based]
            pref_bt: Optional[str] = None
            counterpart_w: Optional[str] = None

            if parallel_source is not None:
                src_syl = parallel_source.syllables[pos_1based - 1]
                opp_bt = dao_thanh(src_syl.bang_trac)
                counterpart_w = src_syl.tieng

                # Đối Thanh ở Câu 3-4 và 5-6:
                # Chữ 2, 4, 5, 6, 7 luôn đảo thanh cứng B <-> T (khớp 100% nhị tứ lục phân minh & tránh tam bình/tam trắc).
                # Chữ 1, 3 ưu tiên đảo thanh B <-> T (hoặc khóa cứng luôn nếu bật strict_couplet_tone_7slots=True).
                if pos_1based == 5 and req_bt == "ANY":
                    req_bt = opp_bt
                elif pos_1based in (1, 3):
                    if self.strict_couplet_tone_7slots:
                        req_bt = opp_bt
                    else:
                        pref_bt = opp_bt

                # Cấm Đồng tự đối (không cho chữ tại vị trí i của Câu 4/6 trùng mặt chữ với vị trí i của Câu 3/5)
                own_cur_word = own_line.syllables[pos_1based - 1].tieng if own_line else None
                if self.forbid_same_slot_word_in_couplet and counterpart_w != own_cur_word:
                    forbid_set.add(counterpart_w)

            c = SlotConstraint(
                index=pos_1based,
                bang_trac=req_bt,
                preferred_bang_trac=pref_bt,
                van=(self.target_van if (pos_1based == 7 and co_van) else None),
                forbid_van=(
                    self.target_van
                    if (pos_1based == 7 and not co_van and self.tranh_lac_van and self.target_van)
                    else None
                ),
                forbidden_words=forbid_set,
                counterpart_word=counterpart_w,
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
        Biểu diễn mặt nạ 7 chữ theo phong cách Typed Mask (mở rộng từ CharPoet + Multi-Task PhoBERT BIO & POS):
        - Ví dụ Câu 4 đối Câu 3: `[T~:V] [B:N:DON_TV] [B~:A:LAY_TV]_[T:A:LAY_TV] [T:V] [B:N:GHEP_HV]_[B:N:GHEP_HV:vần=an]`
          (ký hiệu `T~`/`B~` ở chữ 1, 3 biểu thị ưu tiên đảo thanh đối xứng B <-> T).
        """
        slots: list[str] = []
        for c in constraints:
            if c.bang_trac in ("B", "T"):
                head = c.bang_trac
            elif c.preferred_bang_trac in ("B", "T"):
                head = f"{c.preferred_bang_trac}~"
            else:
                head = "M"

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
            "preferred_tone_mask": [c.preferred_bang_trac for c in constraints],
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
        chat_format: str = "phogpt_m1",
    ) -> str:
        """
        Tạo Prompt đưa vào mô hình sinh thơ:
        - `chat_format="phogpt_m1"` (MẶC ĐỊNH — khớp 100% với trọng số `PhoGPT-Poetry/M1_qlora/final_adapter`):
          0% từ khóa luật thơ bị cấm, dẫn mạch tự nhiên theo cấu trúc **Đề (1-2) -> Thực (3-4) -> Luận (5-6) -> Kết (7-8)**,
          đặc biệt định hướng hình ảnh/ý nghĩa sóng đôi tương ứng cho **Câu 4 (đối Câu 3)** và **Câu 6 (đối Câu 5)**.
        """
        clean_topic = topic.strip()

        if chat_format == "phogpt_m1":
            prev_lower_lines = [
                " ".join(s.tieng for s in self.lines[idx].syllables)
                for idx in sorted(self.lines)
                if target_line_idx is None or idx < target_line_idx
            ]
            if not prev_lower_lines:
                instruction = (
                    f"Hãy viết một đoạn thơ cổ điển về {clean_topic}, "
                    f"sử dụng ngôn ngữ cô đọng và giàu hình ảnh."
                )
                return f"### Câu hỏi: {instruction}\n\n### Trả lời:"

            context_block = "\n".join(prev_lower_lines)
            cur_idx = target_line_idx or (len(prev_lower_lines) + 1)
            stage_instructions = {
                2: f"Viết tiếp câu thơ mở rộng khung cảnh và cảm xúc về {clean_topic}.",
                3: f"Viết tiếp câu thơ khắc họa chi tiết hình ảnh thiên nhiên, cảnh vật gắn với {clean_topic}.",
                4: f"Viết tiếp câu thơ khắc họa một hình ảnh cảnh vật sóng đôi, cân xứng và hòa quyện ý nghĩa với câu thơ ngay trước về {clean_topic}.",
                5: f"Viết tiếp câu thơ chuyển sang chiều sâu tâm trạng và suy tư con người về {clean_topic}.",
                6: f"Viết tiếp câu thơ diễn tả nỗi lòng sóng đôi, tương ứng và đối chiếu ý nghĩa với câu thơ ngay trước về {clean_topic}.",
                7: f"Viết tiếp câu thơ lắng đọng cảm xúc, mở hướng khép lại mạch thơ về {clean_topic}.",
                8: f"Viết câu thơ cuối kết đọng trọn vẹn dư âm cảm xúc về {clean_topic}.",
            }
            instruction = stage_instructions.get(
                cur_idx,
                f"Viết tiếp đoạn thơ về chủ đề {clean_topic}.",
            )
            return f"### Câu hỏi: {instruction}\n\nNgữ cảnh:\n{context_block}\n\n### Trả lời:"

        ten_luat = "Luật Bằng" if self.luat_chinh == "B" else "Luật Trắc"
        van_info = f"vần '{self.target_van}'" if self.target_van else "vần Bằng tự chọn ở chữ thứ 7"

        inst_lines = [
            "Sáng tác thơ Thất ngôn bát cú Đường luật (8 câu, mỗi câu đúng 7 chữ) giàu hình ảnh, đúng niêm luật.",
            f"Chủ đề: {clean_topic}",
            f"Quy chuẩn: {ten_luat}, gieo {van_info}. Ký hiệu mặt nạ: [B]=Bằng, [T]=Trắc, [M]=tự do, N/V/A/O=Danh/Động/Tính/Khác, LAY/GHEP/DON=láy/ghép/đơn, HV/TV=Hán-Việt/Thuần Việt.",
        ]

        if target_line_idx is None:
            inst_lines.append("Hãy điền đầy đủ 8 câu thơ theo khung mặt nạ sau:")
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
                f"Yêu cầu Đối: Câu {target_line_idx} phải đối thanh (B-T), đối từ loại (N/V/A/O) và đối ý nghĩa với Câu {target_line_idx - 1} ('{prev_text}')."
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
        allow_broad_parallel: bool = False,
    ) -> dict[str, Any]:
        """
        Kiểm tra chi tiết 1 câu ứng viên tại vị trí `line_idx` (1..8).
        - Mặc định `allow_broad_parallel=False`: so khớp nghiêm ngặt Từ loại `N <-> N`, `V <-> V`, `A <-> A`, `O <-> O`
          từ `phobert-multitask-final` cho cặp Đối (Câu 3-4, 5-6).
        """
        analysis = self.extractor.extract(cau, require_7_syllables=True, return_embeddings=check_parallel_pos)
        constraints = self.get_line_constraints(line_idx)
        slot_errors: dict[int, list[str]] = {}
        soft_parallel_notes: dict[int, list[str]] = {}

        for syl_feat, rule in zip(analysis.syllables, constraints):
            # Khi kiểm tra luật cứng đơn thuần, không báo lỗi Đồng tự đối làm hỏng sửa vần MLM trừ khi bật check_parallel_pos
            errs = []
            p = phan_tich_tieng(syl_feat.tieng)
            if rule.bang_trac in ("B", "T") and p["bang_trac"] != rule.bang_trac:
                errs.append(f"sai B/T (cần {rule.bang_trac}, hiện là {p['bang_trac']})")
            if rule.van and p["van"] != rule.van:
                errs.append(f"lệch vần (cần '{rule.van}', hiện là '{p['van']}')")
            if rule.forbid_van and p["van"] == rule.forbid_van:
                errs.append(f"lạc vận (trùng vần '{rule.forbid_van}' ở câu không gieo vần)")
            if p["tieng"] in rule.forbidden_words:
                if rule.counterpart_word and p["tieng"] == rule.counterpart_word:
                    if check_parallel_pos:
                        errs.append(f"phạm Đồng tự đối ('{p['tieng']}')")
                    else:
                        soft_parallel_notes.setdefault(syl_feat.index, []).append(f"phạm Đồng tự đối ('{p['tieng']}')")
                else:
                    errs.append(f"trùng chữ vần đã dùng ('{p['tieng']}')")

            p_notes: list[str] = list(soft_parallel_notes.get(syl_feat.index, []))
            if line_idx in (4, 6):
                if rule.require_tu_lay and not syl_feat.is_tu_lay:
                    p_notes.append("thiếu đối Từ láy")
                if rule.pos in POS_BIT_MAP and syl_feat.pos in POS_BIT_MAP and syl_feat.pos != rule.pos:
                    broad_ok = allow_broad_parallel and (
                        (rule.require_tu_lay and syl_feat.is_tu_lay)
                        or ({rule.pos, syl_feat.pos} <= {"V", "A"})
                    )
                    if not broad_ok:
                        p_notes.append(f"lệch đối POS (cần {rule.pos}, hiện là {syl_feat.pos})")

            if p_notes:
                soft_parallel_notes[syl_feat.index] = p_notes
                if check_parallel_pos:
                    for note in p_notes:
                        if note not in errs:
                            errs.append(note)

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

    def evaluate_couplet_parallelism(self, line_a_idx: int, line_b_idx: int) -> dict[str, Any]:
        """
        Đánh giá toàn diện Phép Đối giữa `line_a_idx` và `line_b_idx` (Câu 3 <-> 4 hoặc Câu 5 <-> 6)
        trên đúng 3 yêu cầu của thơ Thất ngôn bát cú Đường luật:
        1. **Đối Thanh (B <-> T tương ứng):** Tỷ lệ đối thanh ở các trục chính (2, 4, 6, 7) và trên toàn bộ 7 tiếng (1..7).
        2. **Đối Từ loại (N / V / A / O & Cấu tạo từ):** Tỷ lệ khớp nhãn `N <-> N`, `V <-> V`, `A <-> A`, `O <-> O`.
        3. **Đối Ý nghĩa (Semantic Parallelism):** Điểm tương đồng đối ứng vector ngữ cảnh PhoBERT & không phạm Đồng tự đối.
        """
        if line_a_idx not in self.lines or line_b_idx not in self.lines:
            raise ValueError(f"Cần đăng ký đủ Câu {line_a_idx} và Câu {line_b_idx} trước khi chấm Đối.")

        la = self.lines[line_a_idx]
        lb = self.lines[line_b_idx]

        key_slots = (1, 3, 5, 6)  # 0-based cho chữ 2, 4, 6, 7
        tone_key_matches = sum(
            1 for idx in key_slots if lb.syllables[idx].bang_trac == dao_thanh(la.syllables[idx].bang_trac)
        )
        tone_all_matches = sum(
            1 for sa, sb in zip(la.syllables, lb.syllables) if sb.bang_trac == dao_thanh(sa.bang_trac)
        )

        pos_exact_matches = sum(
            1 for sa, sb in zip(la.syllables, lb.syllables) if sa.pos == sb.pos
        )
        content_slots = [i for i, sa in enumerate(la.syllables) if sa.pos in ("N", "V", "A")]
        content_pos_matches = sum(
            1 for i in content_slots if lb.syllables[i].pos == la.syllables[i].pos
        )
        bio_boundary_matches = sum(
            1 for sa, sb in zip(la.syllables, lb.syllables) if sa.word_bio == sb.word_bio
        )

        sem = compute_couplet_semantic_similarity(la, lb)

        return {
            "couplet": f"Câu {line_a_idx} <-> Câu {line_b_idx}",
            "line_a": la.raw_text,
            "line_b": lb.raw_text,
            "bt_a": la.mau_bt,
            "bt_b": lb.mau_bt,
            "pos_a": [s.pos for s in la.syllables],
            "pos_b": [s.pos for s in lb.syllables],
            "bio_a": [s.special_bio for s in la.syllables],
            "bio_b": [s.special_bio for s in lb.syllables],
            "tone_key_2467_ratio": round(tone_key_matches / 4.0, 4),
            "tone_all_7_ratio": round(tone_all_matches / 7.0, 4),
            "pos_exact_7_ratio": round(pos_exact_matches / 7.0, 4),
            "content_nva_ratio": round(content_pos_matches / max(len(content_slots), 1), 4),
            "word_boundary_ratio": round(bio_boundary_matches / 7.0, 4),
            "semantic_parallel_score": sem["semantic_score"],
            "slot_semantic_cosine": sem["slot_cosine"],
            "line_semantic_cosine": sem["line_cosine"],
            "same_slot_word_repeats": int(sem["same_slot_repeats"]),
        }

    def validate_full_poem(self) -> dict[str, Any]:
        """Kiểm định toàn diện cả bài Thất ngôn bát cú Đường luật (8 câu × 7 chữ)."""
        line_reports: dict[int, dict[str, Any]] = {}
        all_hard_ok = len(self.lines) == 8

        for idx in range(1, 9):
            if idx not in self.lines:
                all_hard_ok = False
                continue
            rep = self.validate_line(idx, self.lines[idx].raw_text, check_parallel_pos=False)
            line_reports[idx] = rep
            if not rep["is_valid"]:
                all_hard_ok = False

        # Kiểm tra 4 cặp Niêm: (1,8), (2,3), (4,5), (6,7) cùng thanh ở chữ 2, 4, 6
        niem_checks: dict[str, bool] = {}
        for a, b in NIEM_PAIRS:
            if a in self.lines and b in self.lines:
                bt_a, bt_b = self.lines[a].mau_bt, self.lines[b].mau_bt
                niem_checks[f"{a}-{b}"] = (bt_a[1] == bt_b[1] and bt_a[3] == bt_b[3] and bt_a[5] == bt_b[5])
            else:
                niem_checks[f"{a}-{b}"] = False

        # Kiểm tra Độc vận & Không trùng chữ vần
        rhyming_idxs = [i for i in ((1, 2, 4, 6, 8) if self.nhap_van_cau_1 else (2, 4, 6, 8)) if i in self.lines]
        rhyme_words = [self.lines[i].syllables[6].tieng for i in rhyming_idxs]
        rhyme_vans = [self.lines[i].van_cuoi for i in rhyming_idxs]
        rhyme_ok = (len(set(rhyme_vans)) == 1) and (len(rhyme_words) == len(set(rhyme_words)))

        # Đánh giá chi tiết 2 cặp câu Đối: Liên Thực (3-4) và Liên Luận (5-6)
        couplets: dict[str, Any] = {}
        for a, b in DOI_COUPLETS:
            if a in self.lines and b in self.lines:
                couplets[f"{a}-{b}"] = self.evaluate_couplet_parallelism(a, b)

        return {
            "is_strictly_valid_prosody": all_hard_ok and all(niem_checks.values()) and rhyme_ok,
            "luat_chinh": "Luật Bằng" if self.luat_chinh == "B" else "Luật Trắc",
            "target_van": self.target_van,
            "rhyme_words": rhyme_words,
            "rhyme_unique_and_matched": rhyme_ok,
            "niem_checks": niem_checks,
            "couplet_parallelism": couplets,
            "line_reports": line_reports,
        }
