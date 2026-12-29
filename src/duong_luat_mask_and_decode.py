# -*- coding: utf-8 -*-
"""
Module 3, 4 & 5:
- Mask-Filling (Pre-Masking + Hậu kiểm sửa lỗi cục bộ bằng `vinai/phobert-base` Masked LM)
- Fine-tuning `vinai/PhoGPT-4B-Chat` bằng QLoRA (4-bit PEFT) trực tiếp trên tập thơ Đường luật
  đã gán nhãn BIO `poems_40pct_word_bio_labeled.jsonl` (79.439 bài thơ từ `phobert_tho`).
- Prefix-Trie (DFSA) Constrained Decoding + Beam Reranking (kết hợp POS + 12 nhãn PhoBERT BIO
  Đơn/Ghép/Láy × Hán-Việt/Thuần Việt) để sinh thơ Thất Ngôn Bát Cú Đường Luật đúng luật 100%.
"""

from __future__ import annotations

import inspect
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from duong_luat_features_and_rules import (
    DuongLuatRuleEngine,
    LineAnalysis,
    PoetryFeatureExtractor,
    SlotConstraint,
    build_standard_vietnamese_syllables,
    detect_tu_lay_pair,
    is_valid_vietnamese_syllable,
    phan_tich_tieng,
    tach_tieng,
    tach_tieng_giu_hoa,
)


# ==============================================================================
# PHẦN 3: MASK-FILLING MODULE (PHÁT HIỆN LỖI & SỬA CỤC BỘ BẰNG PHOBERT MLM)
# ==============================================================================

def mask_violating_positions(
    cau: str,
    rule_engine: DuongLuatRuleEngine,
    line_idx: int,
    mask_token: str = "<mask>",
    check_parallel_pos: bool = False,
    use_word_segmentation_underscore: bool = False,
) -> dict[str, Any]:
    """
    Kiểm tra 1 câu 7 chữ ứng viên ở vị trí `line_idx` (1..8).
    Chỉ thay đúng những tiếng vi phạm luật (sai B/T, lệch vần, lạc vận, trùng chữ vần)
    bằng `mask_token`, giữ nguyên các tiếng đã hợp lệ.
    """
    val = rule_engine.validate_line(
        line_idx=line_idx,
        cau=cau,
        check_parallel_pos=check_parallel_pos,
    )
    analysis: LineAnalysis = val["analysis"]
    slot_errors: dict[int, list[str]] = val["slot_errors"]
    orig_tokens = tach_tieng_giu_hoa(cau)

    masked_tokens: list[str] = []
    for idx_0, feat in enumerate(analysis.syllables):
        pos_1based = feat.index
        if pos_1based in slot_errors:
            masked_tokens.append(mask_token)
        else:
            tok_str = orig_tokens[idx_0] if idx_0 < len(orig_tokens) else feat.tieng
            if (
                use_word_segmentation_underscore
                and feat.word_bio == "I"
                and masked_tokens
                and masked_tokens[-1] != mask_token
                and (pos_1based - 1) not in slot_errors
            ):
                masked_tokens[-1] = f"{masked_tokens[-1]}_{tok_str}"
            else:
                masked_tokens.append(tok_str)

    return {
        "is_valid": val["is_valid"],
        "masked_line": " ".join(masked_tokens),
        "violating_indices": sorted(slot_errors.keys()),
        "slot_errors": slot_errors,
        "constraints": val["constraints"],
        "analysis": analysis,
    }


class MaskedLMConstraintFiller:
    """
    Điền lại các vị trí `<mask>` / `[MASK]` bằng mô hình Masked LM (`vinai/phobert-base`
    hoặc `vinai/phobert-base-v2`), kết hợp bộ lọc ràng buộc luật Đường luật (Bằng/Trắc, Vần,
    Không trùng vần, ưu tiên khớp POS & Từ láy).
    """

    def __init__(
        self,
        model_name_or_path: str = "vinai/phobert-base",
        extractor: Optional[PoetryFeatureExtractor] = None,
        device: Optional[str] = None,
        top_k_candidates: int = 300,
    ):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.model_name = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fast = "phobert" not in model_name_or_path.lower() and not os.path.exists(
            os.path.join(model_name_or_path, "bpe.codes")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=use_fast)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name_or_path).to(self.device)
        self.model.eval()
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.top_k = top_k_candidates

        if self.tokenizer.mask_token is None:
            raise ValueError(f"Tokenizer '{model_name_or_path}' không hỗ trợ mask_token cho MLM.")
        self.mask_token: str = self.tokenizer.mask_token
        self.mask_token_id: int = self.tokenizer.mask_token_id

    def _clean_candidate_token(self, token_id: int) -> Optional[str]:
        if token_id in self.tokenizer.all_special_ids:
            return None
        raw_tok = self.tokenizer.convert_ids_to_tokens(token_id)
        if not raw_tok or raw_tok.startswith("##") or raw_tok.endswith("@@") or "_" in raw_tok:
            return None
        decoded = self.tokenizer.decode([token_id], clean_up_tokenization_spaces=True).strip()
        parts = tach_tieng(decoded)
        if len(parts) != 1:
            return None
        syl = parts[0]
        if not is_valid_vietnamese_syllable(syl):
            return None
        return syl

    def repair_line(
        self,
        cau: str,
        rule_engine: DuongLuatRuleEngine,
        line_idx: int,
        check_parallel_pos: bool = False,
    ) -> dict[str, Any]:
        info = mask_violating_positions(
            cau=cau,
            rule_engine=rule_engine,
            line_idx=line_idx,
            mask_token=self.mask_token,
            check_parallel_pos=check_parallel_pos,
            use_word_segmentation_underscore=False,
        )
        if info["is_valid"]:
            return {
                "repaired_line": cau.strip(),
                "original_line": cau.strip(),
                "masked_template": cau.strip(),
                "repaired_positions": {},
                "remaining_errors": {},
            }

        constraints: list[SlotConstraint] = info["constraints"]
        current_words = tach_tieng_giu_hoa(cau)
        remaining_slots = list(info["violating_indices"])
        masked_template = info["masked_line"]
        repaired_positions: dict[int, dict[str, Any]] = {}

        while remaining_slots:
            display_tokens = [
                self.mask_token if (idx + 1) in remaining_slots else current_words[idx]
                for idx in range(7)
            ]
            masked_text = " ".join(display_tokens)
            encoded = self.tokenizer(masked_text, return_tensors="pt")
            encoded = {k: v.to(self.device) for k, v in encoded.items() if k in ("input_ids", "attention_mask")}
            input_ids = encoded["input_ids"][0]
            mask_tensor_positions = (input_ids == self.mask_token_id).nonzero(as_tuple=True)[0].tolist()

            if len(mask_tensor_positions) != len(remaining_slots):
                break

            with torch.no_grad():
                logits = self.model(**encoded).logits[0]
                probs = torch.softmax(logits, dim=-1)

            best_choice: Optional[tuple[float, int, str]] = None

            for slot_1based, seq_pos in zip(remaining_slots, mask_tensor_positions):
                rule = constraints[slot_1based - 1]
                k = min(self.top_k, probs.shape[-1])
                top_probs, top_ids = torch.topk(probs[seq_pos], k=k)

                slot_best: Optional[tuple[float, str]] = None
                for p_val, tid in zip(top_probs.cpu().tolist(), top_ids.cpu().tolist()):
                    cand_syl = self._clean_candidate_token(tid)
                    if cand_syl is None or rule.check_syllable(cand_syl):
                        continue

                    score = float(p_val)
                    if rule.require_tu_lay:
                        matched_redup = False
                        if slot_1based > 1 and (slot_1based - 1) not in remaining_slots:
                            if detect_tu_lay_pair(current_words[slot_1based - 2], cand_syl, is_segmented_word=True):
                                matched_redup = True
                        if slot_1based < 7 and (slot_1based + 1) not in remaining_slots:
                            if detect_tu_lay_pair(cand_syl, current_words[slot_1based], is_segmented_word=True):
                                matched_redup = True
                        if matched_redup:
                            score *= 2.5

                    if rule.pos != "ANY":
                        trial_words = list(current_words)
                        trial_words[slot_1based - 1] = cand_syl
                        trial_feat = self.extractor.extract(" ".join(trial_words), require_7_syllables=True)
                        cand_pos = trial_feat.syllables[slot_1based - 1].pos
                        if cand_pos != "ANY" and cand_pos != rule.pos:
                            continue

                    slot_best = (score, cand_syl)
                    break

                if slot_best is None:
                    for p_val, tid in zip(top_probs.cpu().tolist(), top_ids.cpu().tolist()):
                        cand_syl = self._clean_candidate_token(tid)
                        if cand_syl is not None and not rule.check_syllable(cand_syl):
                            slot_best = (float(p_val), cand_syl)
                            break

                if slot_best is not None:
                    sc, chosen = slot_best
                    if best_choice is None or sc > best_choice[0]:
                        best_choice = (sc, slot_1based, chosen)

            if best_choice is None:
                break

            best_score, filled_slot, filled_syl = best_choice
            old_word = current_words[filled_slot - 1]
            if filled_slot == 1:
                filled_syl = filled_syl.capitalize()
            current_words[filled_slot - 1] = filled_syl
            repaired_positions[filled_slot] = {
                "old": old_word,
                "new": filled_syl,
                "confidence": round(best_score, 6),
            }
            remaining_slots.remove(filled_slot)

        repaired_line = " ".join(current_words)
        final_check = rule_engine.validate_line(
            line_idx=line_idx,
            cau=repaired_line,
            check_parallel_pos=check_parallel_pos,
        )
        return {
            "repaired_line": repaired_line,
            "original_line": cau.strip(),
            "masked_template": masked_template,
            "repaired_positions": repaired_positions,
            "remaining_errors": final_check["slot_errors"],
        }


# ==============================================================================
# PHẦN 4: NẠP & FINE-TUNE `vinai/PhoGPT-4B-Chat` BẰNG QLORA (4-BIT PEFT)
#         TRÊN TẬP THƠ ĐƯỜNG LUẬT CÓ GẮN PRE-MASK TỪ `phobert_tho`
# ==============================================================================

def _detect_lora_target_modules(model: Any) -> list[str]:
    """Tự động phát hiện các lớp Linear chuẩn cho LoRA trên kiến trúc MPT (PhoGPT), Llama/Qwen hoặc GPT-2."""
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    # 1. Kiến trúc MPT của vinai/PhoGPT-4B-Chat
    mpt_targets = [m for m in ("Wqkv", "out_proj", "up_proj", "down_proj") if m in module_names]
    if "Wqkv" in mpt_targets:
        return mpt_targets
    # 2. Kiến trúc Llama / Mistral / Qwen
    llama_targets = [
        m for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        if m in module_names
    ]
    if llama_targets:
        return llama_targets
    # 3. Kiến trúc GPT-2
    gpt2_targets = [m for m in ("c_attn", "c_proj", "c_fc") if m in module_names]
    if gpt2_targets:
        return gpt2_targets
    return ["Wqkv", "out_proj"]


def load_phogpt_chat_model(
    model_id: str = "vinai/PhoGPT-4B-Chat",
    lora_adapter_dir: Optional[str] = None,
    load_in_4bit: bool = True,
    for_training: bool = False,
) -> tuple[Any, Any]:
    """
    Nạp `vinai/PhoGPT-4B-Chat` (kiến trúc `MPTForCausalLM` với `trust_remote_code=True`)
    tối ưu cho Google Colab T4 GPU (4-bit NF4 Quantization):
    - Ép `attn_impl = "torch"` để tránh lỗi thiếu Triton FlashAttention trên T4.
    - Tự động ghép nối trọng số LoRA đã fine-tune từ `lora_adapter_dir` (nếu có).
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(config, "attn_config") and isinstance(config.attn_config, dict):
        config.attn_config["attn_impl"] = "torch"
    if for_training and hasattr(config, "use_cache"):
        config.use_cache = False

    has_cuda = torch.cuda.is_available()
    model_kwargs: dict[str, Any] = {
        "config": config,
        "trust_remote_code": True,
    }

    if has_cuda and load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model_kwargs["device_map"] = "auto"
    elif has_cuda:
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    if lora_adapter_dir and os.path.exists(os.path.join(lora_adapter_dir, "adapter_config.json")):
        from peft import PeftModel

        print(f">>> Đang nạp trọng số LoRA đã fine-tune của PhoGPT-Chat tại: {lora_adapter_dir}")
        model = PeftModel.from_pretrained(model, lora_adapter_dir, is_trainable=for_training)

    if not for_training:
        model.eval()
    return model, tokenizer


def build_phogpt_sft_examples_from_jsonl(
    jsonl_path: str,
    max_poems: int = 1200,
    mask_level: int = 3,
    chat_format: str = "phogpt",
    fast_extractor: Optional[PoetryFeatureExtractor] = None,
) -> list[dict[str, str]]:
    """
    Trích lọc các bài thơ Thất ngôn bát cú (8 câu × 7 chữ) từ tập `poems_40pct_word_bio_labeled.jsonl`
    trên Google Drive của nhóm (79.439 bài thơ), tận dụng sẵn 12 nhãn `bio_labels` (`DON_HV`, `GHEP_HV`,
    `LAY_TV`...) + `DuongLuatRuleEngine` để sinh cặp dữ liệu huấn luyện có điều kiện mặt nạ
    (`prompt` -> `completion`) theo đúng chuẩn `### Câu hỏi: ... ### Trả lời:` của `PhoGPT-4B-Chat`.
    """
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu thơ: {jsonl_path}")

    # Dùng extractor nhẹ (tận dụng precomputed_bio_tags có sẵn trong JSONL để xử lý hàng nghìn bài trong vài giây)
    helper_extractor = fast_extractor or PoetryFeatureExtractor(bio_model_dir=None, use_vncorenlp=False)
    sft_rows: list[dict[str, str]] = []
    poems_collected = 0

    with open(jsonl_path, encoding="utf-8") as f:
        for raw_line in f:
            if poems_collected >= max_poems:
                break
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)

            spec_genre = str(row.get("specific_genre", "")).lower()
            if spec_genre and "thất ngôn bát cú" not in spec_genre:
                continue

            content = str(row.get("content", ""))
            raw_verses = [v.strip() for v in re.split(r"<\s*\n\s*>|\n", content) if v.strip()]
            if len(raw_verses) != 8:
                continue

            verse_syllables = [tach_tieng(v) for v in raw_verses]
            if any(len(s_list) != 7 for s_list in verse_syllables):
                continue

            flat_words = row.get("words", [])
            flat_bios = row.get("bio_labels", [])
            has_aligned_bio = len(flat_words) == 56 and len(flat_bios) == 56

            clean_lines = [" ".join(s_list).capitalize() for s_list in verse_syllables]
            topic = str(row.get("title", "")).strip() or "Thơ Đường luật cổ điển"

            engine = DuongLuatRuleEngine(extractor=helper_extractor)
            # Tiền kiểm câu 1 để lấy Luật chính và Vần chính trước khi dựng prompt cho Câu 1
            first_bio = flat_bios[0:7] if has_aligned_bio else None
            c1_preview = helper_extractor.extract(clean_lines[0], precomputed_bio_tags=first_bio)
            engine.luat_chinh = c1_preview.syllables[1].bang_trac
            engine.nhap_van_cau_1 = c1_preview.syllables[6].bang_trac == "B"
            engine.target_van = c1_preview.van_cuoi if engine.nhap_van_cau_1 else None

            valid_poem = True
            poem_pairs: list[dict[str, str]] = []
            for line_idx in range(1, 9):
                line_text = clean_lines[line_idx - 1]
                line_bio = flat_bios[(line_idx - 1) * 7 : line_idx * 7] if has_aligned_bio else None
                prompt_str = engine.build_gpt_masked_prompt(
                    topic=topic,
                    target_line_idx=line_idx,
                    mask_level=mask_level,
                    chat_format=chat_format,
                )
                poem_pairs.append(
                    {
                        "title": topic,
                        "line_idx": str(line_idx),
                        "prompt": prompt_str,
                        "completion": line_text + "\n",
                    }
                )
                try:
                    engine.register_line(line_idx, line_text, precomputed_bio_tags=line_bio)
                except ValueError:
                    valid_poem = False
                    break

            if valid_poem:
                sft_rows.extend(poem_pairs)
                poems_collected += 1

    return sft_rows


def finetune_phogpt_chat_qlora(
    jsonl_path: str,
    output_adapter_dir: str = "/content/drive/MyDrive/phobert_tho/phogpt-4b-chat-lora-tho",
    model_id: str = "vinai/PhoGPT-4B-Chat",
    max_poems: int = 1000,
    num_train_epochs: float = 1.0,
    max_steps: int = 400,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_length: int = 384,
) -> dict[str, Any]:
    """
    Fine-tune `vinai/PhoGPT-4B-Chat` bằng QLoRA (4-bit NF4 + PEFT LoRA trên các lớp `Wqkv`, `out_proj`,
    `up_proj`, `down_proj` của kiến trúc MPT) với cơ chế **Response-Only Loss Masking** (gán `-100`
    cho toàn bộ phần `### Câu hỏi: ... ### Trả lời:\n` để mô hình tập trung học điền đúng 7 chữ thơ
    theo Khung Pre-Mask).
    """
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from sklearn.model_selection import GroupShuffleSplit
    from transformers import Trainer, TrainingArguments

    print(f">>> Đang trích xuất dữ liệu SFT Thất ngôn bát cú có gắn Pre-Mask từ: {jsonl_path}")
    sft_examples = build_phogpt_sft_examples_from_jsonl(
        jsonl_path=jsonl_path,
        max_poems=max_poems,
        mask_level=3,
        chat_format="phogpt",
    )
    if len(sft_examples) < 16:
        raise ValueError(f"Số mẫu SFT trích được quá ít ({len(sft_examples)} mẫu). Hãy kiểm tra file JSONL.")

    print(f">>> Đã tạo {len(sft_examples):,} mẫu câu thơ có gắn Pre-Mask (tương ứng ~{len(sft_examples)//8:,} bài thơ).")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    train_idx, val_idx = next(splitter.split(sft_examples, groups=[x["title"] for x in sft_examples]))
    train_raw = [sft_examples[i] for i in train_idx]
    val_raw = [sft_examples[i] for i in val_idx]

    model, tokenizer = load_phogpt_chat_model(
        model_id=model_id,
        lora_adapter_dir=None,
        load_in_4bit=torch.cuda.is_available(),
        for_training=True,
    )

    supports_gc = bool(getattr(model, "supports_gradient_checkpointing", False))
    if torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=supports_gc)

    target_modules = _detect_lora_target_modules(model)
    print(f">>> Áp dụng LoRA trên các module của {model_id}: {target_modules}")

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    def tokenize_sft_row(example: dict[str, str]) -> dict[str, list[int]]:
        prompt_ids = tokenizer.encode(example["prompt"], add_special_tokens=False)
        comp_ids = tokenizer.encode(example["completion"], add_special_tokens=False)
        if eos_id is not None and (not comp_ids or comp_ids[-1] != eos_id):
            comp_ids = comp_ids + [eos_id]

        # Nếu chuỗi quá dài, cắt bớt phần đầu prompt để luôn giữ trọn khung Mask cuối prompt & câu thơ
        if len(prompt_ids) + len(comp_ids) > max_seq_length:
            keep_prompt = max(32, max_seq_length - len(comp_ids))
            prompt_ids = prompt_ids[-keep_prompt:]

        input_ids = prompt_ids + comp_ids
        # Chỉ tính hàm mất mát (Cross-Entropy Loss) trên đúng phần câu thơ trả lời (completion)
        labels = ([-100] * len(prompt_ids)) + list(comp_ids)
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    train_ds = Dataset.from_list(train_raw).map(
        tokenize_sft_row,
        remove_columns=list(train_raw[0].keys()),
    )
    val_ds = Dataset.from_list(val_raw).map(
        tokenize_sft_row,
        remove_columns=list(val_raw[0].keys()),
    )

    def collate_causal_lm(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        """Pad động theo batch và TUYỆT ĐỐI không sinh `token_type_ids` (tránh TypeError trên MPT/PhoGPT)."""
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids, batch_attn, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [pad_id] * pad_len)
            batch_attn.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attn, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    ta_names = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": f"{output_adapter_dir}_checkpoints",
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "max_steps": max_steps,
        "logging_steps": 20,
        "save_strategy": "steps",
        "save_steps": max(50, max_steps // 2),
        "save_total_limit": 2,
        "fp16": torch.cuda.is_available(),
        "optim": "paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
        "report_to": "none",
        "remove_unused_columns": False,
    }
    if "eval_strategy" in ta_names:
        ta_kwargs["eval_strategy"] = "steps"
        ta_kwargs["eval_steps"] = max(50, max_steps // 2)
    elif "evaluation_strategy" in ta_names:
        ta_kwargs["evaluation_strategy"] = "steps"
        ta_kwargs["eval_steps"] = max(50, max_steps // 2)
    if "warmup_ratio" in ta_names:
        ta_kwargs["warmup_ratio"] = 0.05

    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_names}
    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_causal_lm,
    )

    train_out = trainer.train()
    eval_out = trainer.evaluate()

    os.makedirs(output_adapter_dir, exist_ok=True)
    model.save_pretrained(output_adapter_dir)
    tokenizer.save_pretrained(output_adapter_dir)

    metrics_payload = {
        "base_model": model_id,
        "lora_target_modules": target_modules,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "num_sft_train_lines": len(train_ds),
        "num_sft_val_lines": len(val_ds),
        "train_metrics": train_out.metrics,
        "eval_metrics": eval_out,
    }
    with open(os.path.join(output_adapter_dir, "phogpt_qlora_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    model.eval()
    print(f">>> Đã lưu trọng số LoRA của PhoGPT-Chat tại: {output_adapter_dir}")
    return {
        "model": model,
        "tokenizer": tokenizer,
        "adapter_dir": output_adapter_dir,
        "metrics": metrics_payload,
    }


# ==============================================================================
# PHẦN 5: PREFIX-TRIE (DFSA) CONSTRAINED DECODING CHO PHOGPT-CHAT & CÁC MÔ HÌNH GPT
# ==============================================================================

class TrieNode:
    """Nút trạng thái trong cây tiền tố DFSA trên không gian `token_id`."""
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: dict[int, TrieNode] = {}
        self.is_end: bool = False


class SyllableTrie:
    """Cây tiền tố lưu các chuỗi subword `token_id` tạo thành âm tiết tiếng Việt hợp lệ."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.num_sequences: int = 0

    def insert(self, token_ids: list[int]) -> None:
        if not token_ids:
            return
        node = self.root
        for tid in token_ids:
            nxt = node.children.get(tid)
            if nxt is None:
                nxt = TrieNode()
                node.children[tid] = nxt
            node = nxt
        node.is_end = True
        self.num_sequences += 1


class SyllableTrieBank:
    """
    Ngân hàng Prefix-Trie tiền xử lý theo chính Tokenizer của `PhoGPT-4B-Chat` (hoặc bất kỳ LLM nào):
    - Dùng Contextual Anchor Tokenization (`"a\\n" + syl` cho tiếng đầu dòng và `"a " + syl` cho tiếng 2..7).
    - Hỗ trợ cả Prefix-Trie đa subword (`max_tokens_per_syllable=None`) lẫn Static 1-step Hard Masking (`=1`).
    """

    def __init__(
        self,
        tokenizer: Any,
        syllables: Optional[list[str]] = None,
        harvest_from_tokenizer: bool = True,
        max_tokens_per_syllable: Optional[int] = None,
        allow_capitalized_bos: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_tokens_per_syllable = max_tokens_per_syllable
        self.allow_capitalized_bos = allow_capitalized_bos

        base_syllables = set(syllables or build_standard_vietnamese_syllables())
        if harvest_from_tokenizer:
            base_syllables.update(self._harvest_valid_syllables_from_tokenizer())
        self.all_syllables: list[str] = sorted(base_syllables)

        self._bos_anchor_ids: list[int] = self.tokenizer.encode("a\n", add_special_tokens=False)
        self._mid_anchor_ids: list[int] = self.tokenizer.encode("a", add_special_tokens=False)
        self.newline_token_id: int = self._detect_newline_token_id()
        self.eos_token_id: int = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else self.newline_token_id
        )

        self._bos_seqs: dict[str, list[list[int]]] = {}
        self._mid_seqs: dict[str, list[list[int]]] = {}
        self.by_tone: dict[str, list[str]] = {"ANY": [], "B": [], "T": []}
        self.by_rime_and_tone: dict[tuple[str, str], list[str]] = {}

        for syl in self.all_syllables:
            info = phan_tich_tieng(syl)
            bt, van = info["bang_trac"], info["van"]

            bos_variants = [syl, syl.capitalize()] if (allow_capitalized_bos and syl.capitalize() != syl) else [syl]
            b_seqs = [seq for v in bos_variants if (seq := self._encode_in_context(v, bos=True))]
            m_seqs = [seq] if (seq := self._encode_in_context(syl, bos=False)) else []

            if not b_seqs and not m_seqs:
                continue

            self._bos_seqs[syl] = b_seqs
            self._mid_seqs[syl] = m_seqs
            self.by_tone["ANY"].append(syl)
            self.by_tone[bt].append(syl)
            self.by_rime_and_tone.setdefault((van, bt), []).append(syl)
            self.by_rime_and_tone.setdefault((van, "ANY"), []).append(syl)

        self.tries_bos: dict[str, SyllableTrie] = {
            t: self._build_trie(self.by_tone[t], bos=True) for t in ("ANY", "B", "T")
        }
        self.tries_mid: dict[str, SyllableTrie] = {
            t: self._build_trie(self.by_tone[t], bos=False) for t in ("ANY", "B", "T")
        }

    def _harvest_valid_syllables_from_tokenizer(self) -> set[str]:
        found: set[str] = set()
        try:
            vocab = self.tokenizer.get_vocab()
        except Exception:
            return found
        for tid in vocab.values():
            try:
                txt = self.tokenizer.decode([tid], clean_up_tokenization_spaces=True).strip()
            except Exception:
                continue
            if txt and txt.isalpha():
                low = txt.lower()
                if is_valid_vietnamese_syllable(low):
                    found.add(low)
        return found

    def _detect_newline_token_id(self) -> int:
        full = self.tokenizer.encode("a\n", add_special_tokens=False)
        if len(full) > len(self._mid_anchor_ids) and full[: len(self._mid_anchor_ids)] == self._mid_anchor_ids:
            return full[len(self._mid_anchor_ids)]
        nl = self.tokenizer.encode("\n", add_special_tokens=False)
        if nl:
            return nl[-1]
        raise RuntimeError("Tokenizer không mã hóa được ký tự xuống dòng '\\n'.")

    def _encode_in_context(self, word: str, bos: bool) -> list[int]:
        if bos:
            full = self.tokenizer.encode("a\n" + word, add_special_tokens=False)
            anc = self._bos_anchor_ids
            if len(full) > len(anc) and full[: len(anc)] == anc:
                ids = full[len(anc) :]
            else:
                ids = self.tokenizer.encode(word, add_special_tokens=False)
        else:
            full = self.tokenizer.encode("a " + word, add_special_tokens=False)
            anc = self._mid_anchor_ids
            if len(full) > len(anc) and full[: len(anc)] == anc:
                ids = full[len(anc) :]
            else:
                ids = self.tokenizer.encode(" " + word, add_special_tokens=False)

        if self.newline_token_id in ids:
            return []
        if self.max_tokens_per_syllable is not None and len(ids) > self.max_tokens_per_syllable:
            return []
        return ids

    def _build_trie(
        self,
        syllables: list[str],
        bos: bool,
        forbidden_words: Optional[set[str]] = None,
        forbid_van: Optional[str] = None,
    ) -> SyllableTrie:
        trie = SyllableTrie()
        seq_map = self._bos_seqs if bos else self._mid_seqs
        for syl in syllables:
            if forbidden_words and syl in forbidden_words:
                continue
            if forbid_van and phan_tich_tieng(syl)["van"] == forbid_van:
                continue
            for seq in seq_map.get(syl, ()):
                trie.insert(seq)
        return trie

    def get_slot_trie(self, constraint: SlotConstraint, bos: bool) -> SyllableTrie:
        bt = constraint.bang_trac if constraint.bang_trac in ("B", "T") else "ANY"
        if constraint.van:
            cands = self.by_rime_and_tone.get((constraint.van, bt), [])
            trie = self._build_trie(cands, bos=bos, forbidden_words=constraint.forbidden_words)
            if trie.num_sequences > 0:
                return trie
            trie = self._build_trie(cands, bos=bos)
            if trie.num_sequences > 0:
                return trie

        if constraint.forbid_van or constraint.forbidden_words:
            trie = self._build_trie(
                self.by_tone[bt],
                bos=bos,
                forbidden_words=constraint.forbidden_words,
                forbid_van=constraint.forbid_van,
            )
            if trie.num_sequences > 0:
                return trie

        return self.tries_bos[bt] if bos else self.tries_mid[bt]

    def single_token_coverage_report(self) -> dict[str, Any]:
        total = len(self._mid_seqs)
        one_tok = sum(1 for seqs in self._mid_seqs.values() if any(len(s) == 1 for s in seqs))
        two_tok = sum(1 for seqs in self._mid_seqs.values() if any(len(s) <= 2 for s in seqs))
        return {
            "total_valid_syllables": total,
            "1_token_count": one_tok,
            "1_token_coverage_pct": round(100.0 * one_tok / max(total, 1), 2),
            "le_2_token_coverage_pct": round(100.0 * two_tok / max(total, 1), 2),
        }


class DuongLuatTrieLogitsProcessor(LogitsProcessor):
    """
    `LogitsProcessor` ép mô hình `PhoGPT-4B-Chat` (hoặc bất kỳ GPT nào) giải mã đúng 1 câu thơ 7 chữ:
    gán `logit = -inf` cho mọi token vi phạm số chữ, sai Bằng/Trắc, sai Vần hoặc trùng chữ vần.
    """

    def __init__(
        self,
        prompt_len: int,
        constraints: list[SlotConstraint],
        trie_bank: SyllableTrieBank,
    ):
        if len(constraints) != 7:
            raise ValueError("Thất ngôn bát cú cần đúng 7 SlotConstraint cho mỗi câu.")
        self.prompt_len = prompt_len
        self.trie_bank = trie_bank
        self.newline_id = trie_bank.newline_token_id
        self.slot_tries: list[SyllableTrie] = [
            trie_bank.get_slot_trie(c, bos=(idx == 0))
            for idx, c in enumerate(constraints)
        ]

    def _allowed_next_tokens(self, generated_ids: list[int]) -> list[int]:
        syl_idx = 0
        node = self.slot_tries[0].root

        for tid in generated_ids:
            if tid == self.newline_id:
                return [self.newline_id]

            nxt_in_word = node.children.get(tid)
            if nxt_in_word is not None:
                node = nxt_in_word
            elif node.is_end and syl_idx < 6:
                syl_idx += 1
                nxt_word_root = self.slot_tries[syl_idx].root
                nxt_node = nxt_word_root.children.get(tid)
                if nxt_node is None:
                    return [self.newline_id]
                node = nxt_node
            else:
                return [self.newline_id]

        allowed: set[int] = set(node.children.keys())
        if node.is_end:
            if syl_idx < 6:
                allowed.update(self.slot_tries[syl_idx + 1].root.children.keys())
            else:
                allowed.add(self.newline_id)

        return list(allowed) if allowed else [self.newline_id]

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        masked_scores = torch.full_like(scores, float("-inf"))
        for batch_i in range(input_ids.shape[0]):
            gen_ids = input_ids[batch_i, self.prompt_len :].tolist()
            allowed_ids = self._allowed_next_tokens(gen_ids)
            masked_scores[batch_i, allowed_ids] = scores[batch_i, allowed_ids]
        return masked_scores


# ==============================================================================
# PHẦN 6: BỘ SINH THƠ THẤT NGÔN BÁT CÚ KHÉP KÍN VỚI PHOGPT-CHAT + PHOBERT BIO
# ==============================================================================

@dataclass
class CandidateLineScore:
    text: str
    total_score: float
    lm_score: float
    pos_match_ratio: float
    bio_match_ratio: float
    morph_match_ratio: float
    origin_match_ratio: float
    tu_lay_match_ratio: float
    repetition_penalty: float


class DuongLuatGPTGenerator:
    """
    Bộ sinh thơ Thất ngôn bát cú Đường luật kết nối trọn vòng khép kín:
    `PhoBERT BIO (phobert-final) + VnCoreNLP POS -> DuongLuatRuleEngine Pre-Mask (### Câu hỏi / ### Trả lời)
     -> Fine-tuned PhoGPT-4B-Chat + Prefix-Trie Constrained Decoding -> Reranking Đối (POS + Đơn/Ghép/Láy + HV/TV)`.
    """

    def __init__(
        self,
        gpt_model: Any,
        gpt_tokenizer: Any,
        extractor: Optional[PoetryFeatureExtractor] = None,
        trie_bank: Optional[SyllableTrieBank] = None,
        mlm_filler: Optional[MaskedLMConstraintFiller] = None,
        device: Optional[str] = None,
        chat_format: str = "phogpt",
    ):
        self.model = gpt_model
        self.tokenizer = gpt_tokenizer
        self.device = device or str(next(gpt_model.parameters()).device)
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.trie_bank = trie_bank or SyllableTrieBank(gpt_tokenizer)
        self.mlm_filler = mlm_filler
        self.chat_format = chat_format

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.trie_bank.eos_token_id

    def _rerank_candidates(
        self,
        candidates: list[tuple[str, float]],
        rule_engine: DuongLuatRuleEngine,
        line_idx: int,
    ) -> list[CandidateLineScore]:
        """
        Chấm điểm các câu ứng viên 7 chữ (đã đúng 100% Bằng/Trắc & Vần nhờ Prefix-Trie):
        - Ở Câu 4 (đối Câu 3) và Câu 6 (đối Câu 5): thưởng điểm Đối POS, Biên từ `B/I`,
          Cấu tạo từ (`DON`/`GHEP`/`LAY`), Nguồn gốc từ (`HV`/`TV`) từ `phobert-final` và Từ láy.
        """
        constraints = rule_engine.get_line_constraints(line_idx)
        prev_words: set[str] = set()
        for prev_analysis in rule_engine.lines.values():
            prev_words.update(s.tieng for s in prev_analysis.syllables)

        is_parallel_line = line_idx in (4, 6) and (line_idx - 1) in rule_engine.lines
        scored: list[CandidateLineScore] = []

        for text, lm_logprob in candidates:
            try:
                analysis = self.extractor.extract(text, require_7_syllables=True)
            except ValueError:
                continue

            pos_hits = pos_total = 0
            bio_hits = bio_total = 0
            morph_hits = morph_total = 0
            orig_hits = orig_total = 0
            tl_hits = tl_total = 0

            if is_parallel_line:
                for feat, rule in zip(analysis.syllables, constraints):
                    if rule.pos != "ANY":
                        pos_total += 1
                        if feat.pos == rule.pos:
                            pos_hits += 1
                    if rule.word_bio != "ANY":
                        bio_total += 1
                        if feat.word_bio == rule.word_bio:
                            bio_hits += 1
                    if rule.morph_type != "ANY":
                        morph_total += 1
                        if feat.morph_type == rule.morph_type:
                            morph_hits += 1
                    if rule.origin_type != "ANY":
                        orig_total += 1
                        if feat.origin_type == rule.origin_type:
                            orig_hits += 1
                    if rule.require_tu_lay:
                        tl_total += 1
                        if feat.is_tu_lay:
                            tl_hits += 1

            pos_ratio = (pos_hits / pos_total) if pos_total else 1.0
            bio_ratio = (bio_hits / bio_total) if bio_total else 1.0
            morph_ratio = (morph_hits / morph_total) if morph_total else 1.0
            orig_ratio = (orig_hits / orig_total) if orig_total else 1.0
            tl_ratio = (tl_hits / tl_total) if tl_total else 1.0

            cur_syls = [s.tieng for s in analysis.syllables]
            intra_repeats = 7 - len(set(cur_syls))
            if any(s.tu_lay_type == "lay_toan_bo" for s in analysis.syllables):
                intra_repeats = max(0, intra_repeats - 1)
            inter_repeats = sum(1 for w in cur_syls if w in prev_words)
            rep_pen = 0.6 * intra_repeats + 0.25 * inter_repeats

            parallel_bonus = (
                1.4 * pos_ratio
                + 0.7 * bio_ratio
                + 1.2 * morph_ratio
                + 0.8 * orig_ratio
                + 1.6 * tl_ratio
                if is_parallel_line
                else 0.0
            )
            total = lm_logprob + parallel_bonus - rep_pen

            scored.append(
                CandidateLineScore(
                    text=" ".join(tach_tieng_giu_hoa(text)),
                    total_score=total,
                    lm_score=lm_logprob,
                    pos_match_ratio=pos_ratio,
                    bio_match_ratio=bio_ratio,
                    morph_match_ratio=morph_ratio,
                    origin_match_ratio=orig_ratio,
                    tu_lay_match_ratio=tl_ratio,
                    repetition_penalty=rep_pen,
                )
            )

        scored.sort(key=lambda x: x.total_score, reverse=True)
        return scored

    def generate_single_line(
        self,
        topic: str,
        rule_engine: DuongLuatRuleEngine,
        line_idx: int,
        mask_level: int = 3,
        num_beams: int = 4,
        num_candidates: int = 4,
        do_sample: bool = False,
        temperature: float = 0.85,
        top_p: float = 0.92,
        max_new_tokens: int = 64,
        use_constrained_decoding: bool = True,
    ) -> dict[str, Any]:
        prompt = rule_engine.build_gpt_masked_prompt(
            topic=topic,
            target_line_idx=line_idx,
            mask_level=mask_level,
            chat_format=self.chat_format,
        )
        constraints = rule_engine.get_line_constraints(line_idx)

        raw_enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        # Loại bỏ `token_type_ids` để tương thích 100% với `vinai/PhoGPT-4B-Chat` (MPTForCausalLM)
        encoded = {k: v.to(self.device) for k, v in raw_enc.items() if k != "token_type_ids"}
        max_ctx = (
            getattr(self.model.config, "max_seq_len", None)
            or getattr(self.model.config, "max_position_embeddings", None)
            or getattr(self.model.config, "n_positions", None)
            or 2048
        )
        if encoded["input_ids"].shape[1] + max_new_tokens > max_ctx:
            keep_len = max(32, int(max_ctx) - max_new_tokens)
            encoded = {k: v[:, -keep_len:] for k, v in encoded.items()}
        prompt_len = encoded["input_ids"].shape[1]

        processors = LogitsProcessorList()
        if use_constrained_decoding:
            processors.append(
                DuongLuatTrieLogitsProcessor(
                    prompt_len=prompt_len,
                    constraints=constraints,
                    trie_bank=self.trie_bank,
                )
            )

        n_ret = min(num_candidates, num_beams) if not do_sample else num_candidates
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "logits_processor": processors,
            "eos_token_id": self.trie_bank.newline_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "num_return_sequences": n_ret,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if do_sample:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p, "num_beams": 1})
        else:
            gen_kwargs.update({"do_sample": False, "num_beams": max(num_beams, n_ret)})

        with torch.no_grad():
            outputs = self.model.generate(**encoded, **gen_kwargs)

        seq_scores = (
            outputs.sequences_scores.cpu().tolist()
            if getattr(outputs, "sequences_scores", None) is not None
            else [0.0] * outputs.sequences.shape[0]
        )

        raw_candidates: list[tuple[str, float]] = []
        seen_texts: set[str] = set()
        for seq_tensor, sc in zip(outputs.sequences, seq_scores):
            gen_ids = seq_tensor[prompt_len:].tolist()
            if self.trie_bank.newline_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(self.trie_bank.newline_token_id)]
            line_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            line_txt = line_txt.splitlines()[0].strip() if line_txt else ""
            if line_txt and line_txt not in seen_texts:
                seen_texts.add(line_txt)
                raw_candidates.append((line_txt, float(sc)))

        ranked = self._rerank_candidates(raw_candidates, rule_engine, line_idx)
        best_line = ranked[0].text if ranked else (raw_candidates[0][0] if raw_candidates else "")

        mlm_repair_info = None
        if self.mlm_filler is not None and best_line and len(tach_tieng(best_line)) == 7:
            val = rule_engine.validate_line(line_idx, best_line, check_parallel_pos=False)
            if not val["is_valid"]:
                mlm_repair_info = self.mlm_filler.repair_line(best_line, rule_engine, line_idx, check_parallel_pos=False)
                best_line = mlm_repair_info["repaired_line"]

        return {
            "line_idx": line_idx,
            "best_line": best_line,
            "mask_used": rule_engine.render_charpoet_mask(constraints, level=mask_level),
            "prompt": prompt,
            "ranked_candidates": ranked,
            "mlm_repair": mlm_repair_info,
        }

    def generate_poem(
        self,
        topic: str,
        luat_ban_dau: str = "B",
        van_ban_dau: Optional[str] = None,
        nhap_van_cau_1: bool = True,
        seed_first_line: Optional[str] = None,
        mask_level: int = 3,
        num_beams: int = 4,
        num_candidates: int = 4,
        do_sample: bool = False,
        temperature: float = 0.85,
        max_new_tokens: int = 64,
        use_constrained_decoding: bool = True,
    ) -> dict[str, Any]:
        engine = DuongLuatRuleEngine(
            extractor=self.extractor,
            luat_ban_dau=luat_ban_dau,
            van_ban_dau=van_ban_dau,
            nhap_van_cau_1=nhap_van_cau_1,
        )

        poem_lines: list[str] = []
        step_logs: list[dict[str, Any]] = []

        for line_idx in range(1, 9):
            if line_idx == 1 and seed_first_line:
                analysis = engine.register_line(1, seed_first_line)
                poem_lines.append(seed_first_line.strip())
                step_logs.append(
                    {
                        "line_idx": 1,
                        "best_line": seed_first_line.strip(),
                        "mask_used": "(Câu 1 khởi đầu từ người dùng)",
                        "analysis": analysis,
                    }
                )
                continue

            res = self.generate_single_line(
                topic=topic,
                rule_engine=engine,
                line_idx=line_idx,
                mask_level=mask_level,
                num_beams=num_beams,
                num_candidates=num_candidates,
                do_sample=do_sample,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                use_constrained_decoding=use_constrained_decoding,
            )
            chosen_line = res["best_line"]
            analysis = engine.register_line(line_idx, chosen_line)
            res["analysis"] = analysis
            poem_lines.append(chosen_line)
            step_logs.append(res)

        return {
            "topic": topic,
            "luat_chinh": "Luật Bằng" if engine.luat_chinh == "B" else "Luật Trắc",
            "target_van": engine.target_van,
            "poem_text": "\n".join(poem_lines),
            "lines": poem_lines,
            "step_logs": step_logs,
            "rule_engine": engine,
        }
