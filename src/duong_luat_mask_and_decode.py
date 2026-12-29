# -*- coding: utf-8 -*-
"""
Module 3, 4 & 5:
- Khối 1 (PhoGPT-Poetry Loader): Tích hợp trực tiếp trọng số QLoRA `M1_qlora/final_adapter`
  từ `01_preprocess_poetry` -> `02_build_instructions` -> `03_train_and_eval_phogpt` trên
  `vinai/PhoGPT-4B-Chat` (kèm bản vá `patch_phogpt_compat` cho `transformers==4.48.3` & Python 3.12/3.13).
- Khối 0 (Prefix-Trie DFSA Constrained Decoding): Khớp chính xác ranh giới token dấu cách đầu dòng
  sau `"### Trả lời:"` của `M1_qlora`, ép cứng 100% số chữ (7 chữ/câu × 8 câu), Bằng/Trắc, Vần & Cấm trùng vần.
- Khối 2 (Beam Reranking & PhoBERT MLM Mask-Filling): Chấm điểm Đối Từ loại (`VnCoreNLP` POS) +
  Đối Cấu tạo/Nguồn gốc từ (12 nhãn `phobert-final`: `DON_HV`, `GHEP_HV`, `LAY_TV`...) ở Câu 4 & 6,
  cùng bộ điền `<mask>` sửa lỗi cục bộ bằng `vinai/phobert-base`.
"""

from __future__ import annotations

import glob
import os
import shutil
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
    ensure_phogpt_lora_adapter,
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
    hoặc `vinai/phobert-base-v2`), kết hợp bộ lọc ràng buộc luật Đường luật.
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
# PHẦN 4: NẠP TRỌNG SỐ KHỐI 1 (`vinai/PhoGPT-4B-Chat` + `M1_qlora/final_adapter`)
#         ĐỒNG BỘ 100% VỚI NOTEBOOK `03_train_and_eval_phogpt.ipynb` CỦA NHÓM
# ==============================================================================

def patch_phogpt_compat(local_dir: str) -> None:
    """
    Vá tương thích PhoGPT (MPT + ALiBi) trên `transformers==4.48.3` và Python 3.12/3.13
    (đồng bộ chính xác từ `training/train_sft.py` & `inference/generate.py` của nhóm).
    """
    import transformers.models.llama.modeling_llama as llama_mod
    from transformers.dynamic_module_utils import HF_MODULES_CACHE

    if not hasattr(llama_mod, "LlamaDynamicNTKScalingRotaryEmbedding"):
        llama_mod.LlamaDynamicNTKScalingRotaryEmbedding = llama_mod.LlamaRotaryEmbedding
    if not hasattr(llama_mod, "LlamaLinearScalingRotaryEmbedding"):
        llama_mod.LlamaLinearScalingRotaryEmbedding = llama_mod.LlamaRotaryEmbedding

    triton_file = os.path.join(local_dir, "flash_attn_triton.py")
    if not os.path.exists(triton_file):
        with open(triton_file, "w", encoding="utf-8"):
            pass

    mod_name = os.path.basename(os.path.abspath(local_dir))
    cache_mod_dir = os.path.join(HF_MODULES_CACHE, "transformers_modules", mod_name)
    os.makedirs(cache_mod_dir, exist_ok=True)
    for py_file in glob.glob(os.path.join(local_dir, "*.py")):
        shutil.copy2(py_file, cache_mod_dir)


def load_phogpt_poetry_model(
    model_repo: str = "vinai/PhoGPT-4B-Chat",
    local_model_dir: str = "/content/PhoGPT-4B-Chat",
    lora_adapter_dir: Optional[str] = None,
    auto_download_adapter: bool = True,
    load_in_4bit: bool = True,
) -> tuple[Any, Any, Optional[str]]:
    """
    Nạp mô hình Khối 1 (`vinai/PhoGPT-4B-Chat`) kèm trọng số QLoRA `M1_qlora/final_adapter`
    đã fine-tune trong `PhoGPT-Poetry`:
    - Tự động tải `vinai/PhoGPT-4B-Chat` về `local_model_dir` bằng `snapshot_download` và áp bản vá
      `patch_phogpt_compat` để chạy ổn định trên Google Colab Python 3.13 + `transformers==4.48.3`.
    - Tự động tìm hoặc tải `M1_qlora/final_adapter` từ Google Drive của nhóm.
    - Mặc định lượng tử hóa 4-bit NF4 (~3.2 GB VRAM) để chạy song song cùng `phobert-final` và `VnCoreNLP`
      trên một GPU T4 15GB duy nhất.
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not os.path.exists(os.path.join(local_model_dir, "config.json")):
        print(f">>> Đang tải base model '{model_repo}' về '{local_model_dir}'...")
        snapshot_download(repo_id=model_repo, local_dir=local_model_dir, token=hf_token)

    patch_phogpt_compat(local_model_dir)

    resolved_adapter = lora_adapter_dir
    if resolved_adapter is None or not os.path.exists(os.path.join(resolved_adapter, "adapter_config.json")):
        resolved_adapter = ensure_phogpt_lora_adapter(auto_download_from_drive=auto_download_adapter)

    tokenizer = AutoTokenizer.from_pretrained(local_model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(local_model_dir, trust_remote_code=True)
    if hasattr(config, "attn_config") and isinstance(config.attn_config, dict):
        config.attn_config["attn_impl"] = "torch"

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if has_cuda and load_in_4bit:
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            local_model_dir,
            config=config,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        config.init_device = "cuda" if has_cuda else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            local_model_dir,
            config=config,
            torch_dtype=(compute_dtype if has_cuda else torch.float32),
            trust_remote_code=True,
        )

    if resolved_adapter and os.path.exists(os.path.join(resolved_adapter, "adapter_config.json")):
        from peft import PeftModel

        print(f">>> Đang ghép trọng số QLoRA `M1_qlora` đã fine-tune từ: {resolved_adapter}")
        model = PeftModel.from_pretrained(model, resolved_adapter)
    else:
        print("[Cảnh báo] Chưa tìm thấy LoRA adapter; đang chạy base `vinai/PhoGPT-4B-Chat` (M0).")

    model.eval()
    return model, tokenizer, resolved_adapter


# ==============================================================================
# PHẦN 5: PREFIX-TRIE (DFSA) CONSTRAINED DECODING (KHỐI 0)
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
    Ngân hàng Prefix-Trie tiền xử lý theo chính Tokenizer của `PhoGPT-4B-Chat`:
    - `bos=True` (`"a\\n" + syl`): dùng khi prompt kết thúc bằng ký tự xuống dòng `\\n`.
    - `bos=False` (`"a " + syl` -> bắt đầu bằng dấu cách `" "` + âm tiết chữ thường):
      dùng cho các tiếng giữa câu (2..7) VÀ dùng cho cả tiếng thứ 1 khi prompt kết thúc bằng
      `"### Trả lời:"` (khớp chính xác 100% với `tokenizer.encode(" " + output)` của `M1_qlora`!).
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
    `LogitsProcessor` thực thi Hard Constraints của Khối 0 ngay trên Semantic Logits của `PhoGPT-4B-Chat + M1_qlora`:
    - Khi `first_syllable_has_leading_space=True` (prompt kết thúc bằng `"### Trả lời:"`), tiếng thứ 1
      dùng `bos=False` (`" " + âm_tiết_chữ_thường`) khớp chính xác với cách `M1_qlora` được huấn luyện!
    - Mở khóa cả `newline_token_id` lẫn `eos_token_id` ngay khi kết thúc âm tiết thứ 7.
    """

    def __init__(
        self,
        prompt_len: int,
        constraints: list[SlotConstraint],
        trie_bank: SyllableTrieBank,
        first_syllable_has_leading_space: bool = True,
    ):
        if len(constraints) != 7:
            raise ValueError("Thất ngôn bát cú cần đúng 7 SlotConstraint cho mỗi câu.")
        self.prompt_len = prompt_len
        self.trie_bank = trie_bank
        self.newline_id = trie_bank.newline_token_id
        self.eos_id = trie_bank.eos_token_id
        self.stop_ids = {self.newline_id, self.eos_id}
        self.slot_tries: list[SyllableTrie] = [
            trie_bank.get_slot_trie(
                c,
                bos=(False if first_syllable_has_leading_space else (idx == 0)),
            )
            for idx, c in enumerate(constraints)
        ]

    def _allowed_next_tokens(self, generated_ids: list[int]) -> list[int]:
        syl_idx = 0
        node = self.slot_tries[0].root

        for tid in generated_ids:
            if tid in self.stop_ids:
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
# PHẦN 6: BỘ SINH THƠ TÍCH HỢP 3 KHỐI (KHỐI 1 PHOGPT M1 + KHỐI 2 PHOBERT + KHỐI 0 TRIE)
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
    Hệ thống tích hợp hoàn chỉnh theo đúng kiến trúc 3 khối của nhóm (Mục 12 `plan.md`):
    - **Khối 1 (`PhoGPT-4B-Chat + M1_qlora/final_adapter`):** Sinh phân phối ngữ nghĩa giàu hình ảnh
      theo prompt Dạng B (Câu 1) và Dạng C (`Ngữ cảnh:` chữ thường ở Câu 2..8).
    - **Khối 0 (`DuongLuatRuleEngine + DuongLuatTrieLogitsProcessor`):** Áp ràng buộc cứng DFSA
      đúng 7 tiếng/câu × 8 câu, đúng luật Bằng/Trắc, chống Hạ tam bình, đúng Vần & không trùng chữ vần.
    - **Khối 2 (`PoetryFeatureExtractor`: `phobert-final` 12 nhãn BIO + `VnCoreNLP` POS):**
      Reranking chọn câu đối chuẩn nhất ở Câu 4 (đối Câu 3) và Câu 6 (đối Câu 5).
    """

    def __init__(
        self,
        gpt_model: Any,
        gpt_tokenizer: Any,
        extractor: Optional[PoetryFeatureExtractor] = None,
        trie_bank: Optional[SyllableTrieBank] = None,
        mlm_filler: Optional[MaskedLMConstraintFiller] = None,
        device: Optional[str] = None,
        chat_format: str = "phogpt_m1",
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
                    text=" ".join(s.tieng for s in analysis.syllables),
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
        temperature: float = 0.75,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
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
        leading_space_first = not prompt.endswith(("\n", " "))

        raw_enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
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
                    first_syllable_has_leading_space=leading_space_first,
                )
            )

        n_ret = min(num_candidates, num_beams) if not do_sample else num_candidates
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "logits_processor": processors,
            "repetition_penalty": repetition_penalty,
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

        # Fallback `use_cache=False` khi `MPTForCausalLM` gặp xung đột DynamicCache trên transformers==4.48.3
        with torch.no_grad():
            try:
                outputs = self.model.generate(**encoded, **gen_kwargs, use_cache=True)
            except (AttributeError, TypeError, ValueError):
                outputs = self.model.generate(**encoded, **gen_kwargs, use_cache=False)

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
        temperature: float = 0.75,
        max_new_tokens: int = 64,
        use_constrained_decoding: bool = True,
        capitalize_display: bool = True,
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
                disp = seed_first_line.strip()
                if capitalize_display and disp:
                    disp = disp[0].upper() + disp[1:]
                poem_lines.append(disp)
                step_logs.append(
                    {
                        "line_idx": 1,
                        "best_line": disp,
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
            disp_line = chosen_line[0].upper() + chosen_line[1:] if (capitalize_display and chosen_line) else chosen_line
            res["best_line"] = disp_line
            res["analysis"] = analysis
            poem_lines.append(disp_line)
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
