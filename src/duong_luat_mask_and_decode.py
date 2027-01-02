# -*- coding: utf-8 -*-
"""
Module 3, 4 & 5:
- Khối 1 (PhoGPT-Poetry Loader): Tích hợp trọng số QLoRA `M1_qlora/final_adapter` trên `vinai/PhoGPT-4B-Chat`
  (kèm bản vá `patch_phogpt_compat` cho `transformers==4.48.3` & Python 3.12/3.13).
- Khối 0 (Prefix-Trie DFSA Constrained Decoding + Real-Time POS/Tone/Anti-Repetition Logit Fusion):
  * Ép cứng 100%: 7 chữ/câu × 8 câu, Bằng/Trắc (2, 4, 5, 6, 7; chống Hạ tam bình & Hạ tam trắc),
    Độc vận Bằng, cấm trùng chữ vần, cấm lạc vận và cấm Đồng tự đối ở Câu 3-4, 5-6.
  * Dẫn hướng mềm O(1) ngay trên từng subword của Trie: thưởng logit khớp Từ loại (`N` Danh từ /
    `V` Động từ / `A` Tính từ / `O` Khác từ `SyllablePOSLexicon`), thưởng đảo thanh `B <-> T` ở vị trí 1 & 3,
    thưởng ghép Từ láy đối xứng, cứu Cô bình tự động và chống lặp cụm từ liên câu.
- Khối 2 (Multi-Task PhoBERT Reranking & PhoBERT MLM Mask-Filling):
  * Dùng `phobert-multitask-final` (`BIO` + `POS N/V/A/O` + `Vector ngữ nghĩa 768 chiều`) xếp hạng các ứng viên
    ở Câu 4 (đối Câu 3) và Câu 6 (đối Câu 5) theo đủ 3 tiêu chí: **Đối Thanh + Đối Từ loại + Đối Ý nghĩa**.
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
    POS_BIT_MAP,
    DuongLuatRuleEngine,
    LineAnalysis,
    PoetryFeatureExtractor,
    SlotConstraint,
    SyllablePOSLexicon,
    build_standard_vietnamese_syllables,
    compute_couplet_semantic_similarity,
    detect_tu_lay_pair,
    ensure_phogpt_lora_adapter,
    is_attested_vietnamese_syllable,
    is_valid_vietnamese_syllable,
    phan_tich_tieng,
    tach_tieng,
    tach_tieng_giu_hoa,
)


TONE_BIT_MAP: dict[str, int] = {"B": 1, "T": 2}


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
    Điền lại các vị trí `<mask>` / `[MASK]` bằng mô hình Masked LM (`vinai/phobert-base`),
    kết hợp bộ lọc ràng buộc luật Đường luật (Bằng/Trắc, Vần, Không trùng vần, khớp POS N/V/A/O & Từ láy).
    """

    def __init__(
        self,
        model_name_or_path: str = "vinai/phobert-base",
        extractor: Optional[PoetryFeatureExtractor] = None,
        device: Optional[str] = None,
        top_k_candidates: int = 300,
    ):
        from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

        resolved_model = model_name_or_path
        try:
            cfg = AutoConfig.from_pretrained(resolved_model)
            archs = getattr(cfg, "architectures", None) or []
            if any("TokenClassification" in a for a in archs) and not any("MaskedLM" in a for a in archs):
                print(
                    f"[Cảnh báo] '{resolved_model}' là checkpoint TokenClassification (không có trọng số lm_head cho MLM). "
                    "Tự động chuyển sang 'vinai/phobert-base' để dùng đúng lm_head pretrained!"
                )
                resolved_model = "vinai/phobert-base"
        except Exception:
            pass

        self.model_name = resolved_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fast = "phobert" not in resolved_model.lower() and not os.path.exists(
            os.path.join(resolved_model, "bpe.codes")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_model, use_fast=use_fast)
        self.model = AutoModelForMaskedLM.from_pretrained(resolved_model).to(self.device)
        self.model.eval()
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.top_k = top_k_candidates

        if self.tokenizer.mask_token is None:
            raise ValueError(f"Tokenizer '{resolved_model}' không hỗ trợ mask_token cho MLM.")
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
        if not is_valid_vietnamese_syllable(syl) or not is_attested_vietnamese_syllable(syl):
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
                checked_pos_count = 0
                for p_val, tid in zip(top_probs.cpu().tolist(), top_ids.cpu().tolist()):
                    cand_syl = self._clean_candidate_token(tid)
                    if cand_syl is None or rule.check_syllable(cand_syl):
                        continue

                    score = float(p_val)
                    if rule.preferred_bang_trac and phan_tich_tieng(cand_syl)["bang_trac"] == rule.preferred_bang_trac:
                        score *= 1.4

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

                    if rule.pos in POS_BIT_MAP and checked_pos_count < 25:
                        checked_pos_count += 1
                        trial_words = list(current_words)
                        trial_words[slot_1based - 1] = cand_syl
                        trial_feat = self.extractor.extract(
                            " ".join(trial_words),
                            require_7_syllables=True,
                            return_embeddings=False,
                        )
                        cand_pos = trial_feat.syllables[slot_1based - 1].pos
                        if cand_pos != rule.pos:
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
# ==============================================================================

def patch_phogpt_compat(local_dir: str) -> None:
    """Vá tương thích PhoGPT (MPT + ALiBi) trên `transformers==4.48.3` và Python 3.12/3.13."""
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
# PHẦN 5: PREFIX-TRIE (DFSA) CONSTRAINED DECODING + REAL-TIME POS/TONE LOGIT FUSION
# ==============================================================================

class TrieNode:
    """
    Nút trạng thái trong cây tiền tố DFSA trên không gian `token_id`, tích hợp sẵn bitmask O(1)
    cho Từ loại (`N=1, V=2, A=4, O=8`) và Thanh điệu (`B=1, T=2`) của toàn bộ cây con bên dưới.
    """
    __slots__ = ("children", "is_end", "syllable", "subtree_pos_bits", "subtree_dom_pos_bits", "subtree_tone_bits")

    def __init__(self) -> None:
        self.children: dict[int, TrieNode] = {}
        self.is_end: bool = False
        self.syllable: Optional[str] = None
        self.subtree_pos_bits: int = 0
        self.subtree_dom_pos_bits: int = 0
        self.subtree_tone_bits: int = 0


class SyllableTrie:
    """Cây tiền tố lưu các chuỗi subword `token_id` tạo thành âm tiết tiếng Việt hợp lệ."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.num_sequences: int = 0
        self.has_single_token_word: bool = False

    def insert(
        self,
        token_ids: list[int],
        syllable: Optional[str] = None,
        pos_bits: int = 0,
        dom_pos_bit: int = 0,
        tone_bit: int = 0,
    ) -> None:
        if not token_ids:
            return
        if len(token_ids) == 1:
            self.has_single_token_word = True
        node = self.root
        node.subtree_pos_bits |= pos_bits
        node.subtree_dom_pos_bits |= dom_pos_bit
        node.subtree_tone_bits |= tone_bit
        for tid in token_ids:
            nxt = node.children.get(tid)
            if nxt is None:
                nxt = TrieNode()
                node.children[tid] = nxt
            node = nxt
            node.subtree_pos_bits |= pos_bits
            node.subtree_dom_pos_bits |= dom_pos_bit
            node.subtree_tone_bits |= tone_bit
        node.is_end = True
        if syllable is not None:
            node.syllable = syllable
        self.num_sequences += 1


class SyllableTrieBank:
    """
    Ngân hàng Prefix-Trie tiền xử lý theo chính Tokenizer của `PhoGPT-4B-Chat`, tích hợp
    `SyllablePOSLexicon` (học từ `poems_clean_bio_pos_vncorenlp.jsonl`) để gán nhãn bitmask
    Danh từ (`N`) / Động từ (`V`) / Tính từ (`A`) / Khác (`O`) lên từng nhánh subword.
    """

    def __init__(
        self,
        tokenizer: Any,
        syllables: Optional[list[str]] = None,
        pos_lexicon: Optional[SyllablePOSLexicon] = None,
        bio_pos_jsonl_path: Optional[str] = None,
        harvest_from_tokenizer: bool = False,
        max_tokens_per_syllable: Optional[int] = None,
        allow_capitalized_bos: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_tokens_per_syllable = max_tokens_per_syllable
        self.allow_capitalized_bos = allow_capitalized_bos
        self.pos_lexicon = pos_lexicon or SyllablePOSLexicon(bio_pos_jsonl_path=bio_pos_jsonl_path)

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
        self._syl_meta: dict[str, tuple[int, int, int]] = {}  # syl -> (pos_bits, dom_pos_bit, tone_bit)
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

            p_bits, dom_bit = self.pos_lexicon.get_pos_bits(syl)
            t_bit = TONE_BIT_MAP.get(bt, 0)
            self._syl_meta[syl] = (p_bits, dom_bit, t_bit)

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
        """Chỉ thu nhận thêm các token nguyên từ ĐÃ ĐƯỢC CHỨNG THỰC trong từ điển tiếng Việt (chặn mảnh BPE & từ ma)."""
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
                if is_valid_vietnamese_syllable(low) and is_attested_vietnamese_syllable(low):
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
            p_bits, dom_bit, t_bit = self._syl_meta.get(syl, (0, 0, 0))
            for seq in seq_map.get(syl, ()):
                trie.insert(
                    seq,
                    syllable=syl,
                    pos_bits=p_bits,
                    dom_pos_bit=dom_bit,
                    tone_bit=t_bit,
                )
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
    `LogitsProcessor` kết hợp **Hard Prosodic Masking (`-inf`)** và **Real-Time Logit Fusion (`+bonus / -penalty`)**:
    1. Hard Constraints (`-inf`): Đúng 7 chữ + `\\n`, đúng B/T ở 2-4-5-6-7 (chống Hạ tam bình & Hạ tam trắc),
       đúng Vần Bằng, không trùng chữ vần, không lạc vận và cấm Đồng tự đối tại cùng vị trí ở Câu 3-4, 5-6.
    2. Soft Logit Fusion O(1):
       - **Đối Từ loại (`N` / `V` / `A` / `O`)** ở Câu 4 & Câu 6 ngay từ subword đầu tiên dựa trên `subtree_pos_bits`.
       - **Đối Thanh (`B <-> T`)** ở vị trí 1 & 3 của Câu 4 & Câu 6 dựa trên `subtree_tone_bits`.
       - **Đối Từ láy** khi ghép với âm tiết liền trước tạo thành cặp từ láy hợp lệ.
       - **Cứu Cô bình tự động** ở vị trí 5 khi câu dạng `2=T, 4=B, 6=T, 7=B` có chữ thứ 3 là `T`.
       - **Chống lặp ngữ cảnh** (bigram, đầu câu, cùng cột và nội câu).
    """

    SOFT_FUNCTION_WORDS: frozenset[str] = frozenset(
        {
            "một", "trong", "trên", "dưới", "bên", "qua", "về", "với", "như", "mà",
            "còn", "đã", "vẫn", "không", "chẳng", "của", "từ", "nơi", "theo", "giữa",
        }
    )

    def __init__(
        self,
        prompt_len: int,
        constraints: list[SlotConstraint],
        trie_bank: SyllableTrieBank,
        first_syllable_has_leading_space: bool = True,
        prev_lines_syllables: Optional[list[list[str]]] = None,
        enable_anti_repetition: bool = True,
        enable_parallel_guidance: bool = True,
        pos_dom_bonus: float = 2.0,
        pos_sec_bonus: float = 0.9,
        pos_mismatch_penalty: float = 1.4,
        unattested_in_corpus_penalty: float = 0.75,
        multi_token_prefix_penalty: float = 1.4,
        rhyme_multi_token_prefix_penalty: float = 2.6,
        preferred_tone_bonus: float = 1.6,
        redup_pair_bonus: float = 2.6,
        co_binh_rescue_bonus: float = 1.8,
        bigram_repeat_penalty: float = 12.0,
        first_word_repeat_penalty: float = 4.5,
        same_slot_repeat_penalty: float = 3.2,
        intra_line_repeat_penalty: float = 5.5,
        context_word_penalty: float = 1.6,
    ):
        if len(constraints) != 7:
            raise ValueError("Thất ngôn bát cú cần đúng 7 SlotConstraint cho mỗi câu.")
        self.prompt_len = prompt_len
        self.constraints = constraints
        self.trie_bank = trie_bank
        self.newline_id = trie_bank.newline_token_id
        self.eos_id = trie_bank.eos_token_id
        self.stop_ids = {self.newline_id, self.eos_id}

        self.enable_anti_repetition = enable_anti_repetition
        self.enable_parallel_guidance = enable_parallel_guidance
        self.pos_dom_bonus = pos_dom_bonus
        self.pos_sec_bonus = pos_sec_bonus
        self.pos_mismatch_penalty = pos_mismatch_penalty
        self.unattested_in_corpus_penalty = unattested_in_corpus_penalty
        self.multi_token_prefix_penalty = multi_token_prefix_penalty
        self.rhyme_multi_token_prefix_penalty = rhyme_multi_token_prefix_penalty
        self.preferred_tone_bonus = preferred_tone_bonus
        self.redup_pair_bonus = redup_pair_bonus
        self.co_binh_rescue_bonus = co_binh_rescue_bonus

        self.bigram_repeat_penalty = bigram_repeat_penalty
        self.first_word_repeat_penalty = first_word_repeat_penalty
        self.same_slot_repeat_penalty = same_slot_repeat_penalty
        self.intra_line_repeat_penalty = intra_line_repeat_penalty
        self.context_word_penalty = context_word_penalty

        # Kiểm tra mẫu câu có nguy cơ phạm Cô bình (2=T, 4=B, 6=T, 7=B)
        self._is_co_binh_pattern = (
            constraints[1].bang_trac == "T"
            and constraints[3].bang_trac == "B"
            and constraints[5].bang_trac == "T"
            and constraints[6].bang_trac == "B"
        )

        self.prev_first_words: set[str] = set()
        self.prev_bigrams: set[tuple[str, str]] = set()
        self.prev_word_counts: dict[str, int] = {}
        self.prev_slot_words: dict[int, set[str]] = {i: set() for i in range(7)}

        for line_syls in prev_lines_syllables or []:
            low_syls = [w.lower() for w in line_syls]
            if low_syls:
                self.prev_first_words.add(low_syls[0])
            for pos_i, w in enumerate(low_syls[:7]):
                self.prev_word_counts[w] = self.prev_word_counts.get(w, 0) + 1
                self.prev_slot_words[pos_i].add(w)
            for a, b in zip(low_syls, low_syls[1:]):
                self.prev_bigrams.add((a, b))

        self.slot_tries: list[SyllableTrie] = [
            trie_bank.get_slot_trie(
                c,
                bos=(False if first_syllable_has_leading_space else (idx == 0)),
            )
            for idx, c in enumerate(constraints)
        ]

    def _compute_node_logit_delta(
        self,
        target_slot: int,
        child: TrieNode,
        completed_syls: list[str],
        at_slot_start: bool,
    ) -> float:
        """Tính tổng điểm thưởng/phạt logit (dương = thưởng Đối, âm = phạt lặp) cho nhánh `child`."""
        delta = 0.0
        rule = self.constraints[target_slot]

        # 0. Chặn bẫy nhánh tiền tố đa token (multi-token prefix trap):
        # Khi slot hiện tại đã có các âm tiết 1-token chuẩn trong vocab BPE của PhoGPT, một subword tiền tố
        # chưa hoàn chỉnh (`not child.is_end`, vd `" ng"` gom tổng xác suất của `ngang, ngoài, người...`)
        # không được lấn át các từ 1-token đúng vần/luật để rồi ép mô hình rơi vào nhánh từ hiếm tách nhiều mảnh.
        if at_slot_start and self.slot_tries[target_slot].has_single_token_word and not child.is_end:
            delta -= (
                self.rhyme_multi_token_prefix_penalty
                if rule.van is not None
                else self.multi_token_prefix_penalty
            )

        # Ưu tiên từ vựng thực sự xuất hiện trong kho 79.407 bài thơ khi đã nạp corpus thống kê
        if at_slot_start and self.trie_bank.pos_lexicon.has_corpus_stats and child.subtree_pos_bits == 0:
            delta -= self.unattested_in_corpus_penalty

        # 1. Dẫn hướng Đối Từ loại (N/V/A/O) & Đối Thanh (vị trí 1, 3) & Cứu Cô bình ngay từ đầu âm tiết
        if self.enable_parallel_guidance and at_slot_start:
            req_pos_bit = POS_BIT_MAP.get(rule.pos, 0)
            if req_pos_bit:
                if child.subtree_dom_pos_bits & req_pos_bit:
                    delta += self.pos_dom_bonus
                elif child.subtree_pos_bits & req_pos_bit:
                    delta += self.pos_sec_bonus
                elif rule.pos in ("N", "V", "A"):
                    # Phạt cả nhánh lệch từ loại lẫn nhánh nằm ngoài từ điển thơ (`subtree_pos_bits == 0`)
                    delta -= self.pos_mismatch_penalty

            if rule.preferred_bang_trac in ("B", "T"):
                pref_bit = TONE_BIT_MAP[rule.preferred_bang_trac]
                if child.subtree_tone_bits == pref_bit:
                    delta += self.preferred_tone_bonus

            # Cứu Cô bình ở vị trí thứ 5 (target_slot == 4) nếu chữ thứ 3 (completed_syls[2]) là Trắc
            if (
                self._is_co_binh_pattern
                and target_slot == 4
                and rule.bang_trac == "ANY"
                and len(completed_syls) >= 3
                and phan_tich_tieng(completed_syls[2])["bang_trac"] == "T"
            ):
                if child.subtree_tone_bits == TONE_BIT_MAP["B"]:
                    delta += self.co_binh_rescue_bonus

        # 2. Thưởng Từ láy & Phạt chống lặp khi nhánh `child` kết thúc một âm tiết cụ thể
        if child.is_end and child.syllable and not child.children:
            word = child.syllable
            prev_in_line = completed_syls[-1] if completed_syls else None

            if (
                self.enable_parallel_guidance
                and rule.require_tu_lay
                and target_slot > 0
                and self.constraints[target_slot - 1].require_tu_lay
                and prev_in_line is not None
            ):
                if detect_tu_lay_pair(prev_in_line, word, is_segmented_word=True):
                    delta += self.redup_pair_bonus

            if self.enable_anti_repetition:
                pen = 0.0
                if target_slot == 0 and word in self.prev_first_words:
                    pen += self.first_word_repeat_penalty

                if prev_in_line is not None:
                    pair = (prev_in_line, word)
                    if pair in self.prev_bigrams:
                        pen += self.bigram_repeat_penalty
                    elif any(
                        completed_syls[k] == prev_in_line and completed_syls[k + 1] == word
                        for k in range(len(completed_syls) - 1)
                    ):
                        pen += self.bigram_repeat_penalty

                if word in completed_syls:
                    if prev_in_line == word and completed_syls.count(word) == 1:
                        pen += 0.6
                    else:
                        pen += self.intra_line_repeat_penalty

                if word in self.prev_slot_words.get(target_slot, ()):
                    pen += self.same_slot_repeat_penalty

                prev_cnt = self.prev_word_counts.get(word, 0)
                if prev_cnt > 0:
                    unit = 0.35 if word in self.SOFT_FUNCTION_WORDS else self.context_word_penalty
                    pen += unit * min(prev_cnt, 4)

                delta -= pen

        return delta

    def _allowed_next_tokens_and_deltas(self, generated_ids: list[int]) -> tuple[list[int], dict[int, float]]:
        syl_idx = 0
        cur_root = self.slot_tries[0].root
        node = cur_root
        completed_syls: list[str] = []

        for tid in generated_ids:
            if tid in self.stop_ids:
                return [self.newline_id], {}

            nxt_in_word = node.children.get(tid)
            if nxt_in_word is not None:
                node = nxt_in_word
            elif node.is_end and syl_idx < 6:
                if node.syllable is not None:
                    completed_syls.append(node.syllable)
                syl_idx += 1
                cur_root = self.slot_tries[syl_idx].root
                nxt_node = cur_root.children.get(tid)
                if nxt_node is None:
                    return [self.newline_id], {}
                node = nxt_node
            else:
                return [self.newline_id], {}

        allowed: set[int] = set()
        deltas: dict[int, float] = {}
        at_cur_root = (node is cur_root)

        # 1. Các token tiếp nối trong âm tiết hiện tại `syl_idx`
        for tid, child in node.children.items():
            allowed.add(tid)
            d = self._compute_node_logit_delta(syl_idx, child, completed_syls, at_slot_start=at_cur_root)
            if d != 0.0:
                deltas[tid] = d

        # 2. Nếu âm tiết hiện tại đã hoàn tất, mở khóa sang âm tiết kế tiếp `syl_idx + 1` (hoặc `\n` ở chữ thứ 7)
        if node.is_end:
            if syl_idx < 6:
                next_completed = completed_syls + ([node.syllable] if node.syllable is not None else [])
                next_root = self.slot_tries[syl_idx + 1].root
                for tid, child in next_root.children.items():
                    allowed.add(tid)
                    d = self._compute_node_logit_delta(syl_idx + 1, child, next_completed, at_slot_start=True)
                    if d != 0.0:
                        deltas[tid] = max(deltas[tid], d) if tid in deltas else d
            else:
                allowed.add(self.newline_id)

        if not allowed:
            return [self.newline_id], {}
        return list(allowed), deltas

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        masked_scores = torch.full_like(scores, float("-inf"))
        for batch_i in range(input_ids.shape[0]):
            gen_ids = input_ids[batch_i, self.prompt_len :].tolist()
            allowed_ids, deltas = self._allowed_next_tokens_and_deltas(gen_ids)
            masked_scores[batch_i, allowed_ids] = scores[batch_i, allowed_ids]
            if deltas:
                adj_ids = list(deltas.keys())
                adj_vals = torch.tensor(
                    [deltas[tid] for tid in adj_ids],
                    dtype=masked_scores.dtype,
                    device=masked_scores.device,
                )
                masked_scores[batch_i, adj_ids] = masked_scores[batch_i, adj_ids] + adj_vals
        return masked_scores


# ==============================================================================
# PHẦN 6: BỘ SINH THƠ TÍCH HỢP 3 KHỐI (PHOGPT M1 + MULTI-TASK PHOBERT + PREFIX-TRIE)
# ==============================================================================

@dataclass
class CandidateLineScore:
    text: str
    total_score: float
    lm_score: float
    tone_opposition_ratio: float
    pos_match_ratio: float
    content_nva_ratio: float
    semantic_parallel_score: float
    bio_match_ratio: float
    morph_match_ratio: float
    origin_match_ratio: float
    tu_lay_match_ratio: float
    repetition_penalty: float


class DuongLuatGPTGenerator:
    """
    Hệ thống sinh thơ Thất ngôn bát cú Đường luật kết hợp trọn vẹn 3 Khối:
    - **Khối 1 (`PhoGPT-4B-Chat + M1_qlora/final_adapter`):** Sinh ngữ nghĩa theo mạch Đề - Thực - Luận - Kết.
    - **Khối 0 (`DuongLuatRuleEngine + DuongLuatTrieLogitsProcessor`):** Ép cứng niêm luật & dẫn hướng
      từ loại `N/V/A/O` + đảo thanh `B <-> T` ngay trên từng bước giải mã.
    - **Khối 2 (`MultiTaskPhoBERTForTokenClassification`: `BIO` + `POS N/V/A/O` + `768d Embeddings`):**
      Chấm điểm Reranking trên 3 trụ cột Đối ở Câu 3-4 và 5-6 (**Đối Thanh + Đối Từ loại + Đối Ý nghĩa**).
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
        self.trie_bank = trie_bank or SyllableTrieBank(
            gpt_tokenizer,
            pos_lexicon=self.extractor.pos_lexicon,
        )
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
        prev_first_words: set[str] = set()
        prev_bigrams: set[tuple[str, str]] = set()
        for prev_analysis in rule_engine.lines.values():
            p_syls = [s.tieng for s in prev_analysis.syllables]
            prev_words.update(p_syls)
            if p_syls:
                prev_first_words.add(p_syls[0])
            for a, b in zip(p_syls, p_syls[1:]):
                prev_bigrams.add((a, b))

        soft_fn_words = DuongLuatTrieLogitsProcessor.SOFT_FUNCTION_WORDS
        is_parallel_line = line_idx in (4, 6) and (line_idx - 1) in rule_engine.lines
        prev_couplet_line = rule_engine.lines.get(line_idx - 1) if is_parallel_line else None
        scored: list[CandidateLineScore] = []

        for text, lm_logprob in candidates:
            try:
                analysis = self.extractor.extract(
                    text,
                    require_7_syllables=True,
                    return_embeddings=is_parallel_line,
                )
            except ValueError:
                continue

            hard_valid = all(
                not rule.check_syllable(feat.tieng)
                for feat, rule in zip(analysis.syllables, constraints)
            )

            tone_opp_hits = 0
            pos_hits = pos_total = 0
            nva_hits = nva_total = 0
            bio_hits = bio_total = 0
            morph_hits = morph_total = 0
            orig_hits = orig_total = 0
            tl_hits = tl_total = 0
            sem_score = 0.0
            same_slot_repeats = 0

            if is_parallel_line and prev_couplet_line is not None:
                for idx_0, (feat, rule) in enumerate(zip(analysis.syllables, constraints)):
                    prev_feat = prev_couplet_line.syllables[idx_0]
                    if feat.bang_trac != prev_feat.bang_trac:
                        tone_opp_hits += 1
                    if rule.pos in POS_BIT_MAP:
                        pos_total += 1
                        if feat.pos == rule.pos:
                            pos_hits += 1
                        if rule.pos in ("N", "V", "A"):
                            nva_total += 1
                            if feat.pos == rule.pos:
                                nva_hits += 1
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

                sem_info = compute_couplet_semantic_similarity(prev_couplet_line, analysis)
                sem_score = sem_info["semantic_score"]
                same_slot_repeats = int(sem_info["same_slot_repeats"])

            tone_opp_ratio = (tone_opp_hits / 7.0) if is_parallel_line else 1.0
            pos_ratio = (pos_hits / pos_total) if pos_total else 1.0
            nva_ratio = (nva_hits / nva_total) if nva_total else pos_ratio
            bio_ratio = (bio_hits / bio_total) if bio_total else 1.0
            morph_ratio = (morph_hits / morph_total) if morph_total else 1.0
            orig_ratio = (orig_hits / orig_total) if orig_total else 1.0
            tl_ratio = (tl_hits / tl_total) if tl_total else 1.0

            cur_syls = [s.tieng for s in analysis.syllables]
            adj_same = sum(1 for a, b in zip(cur_syls, cur_syls[1:]) if a == b)
            intra_repeats = max(0, (7 - len(set(cur_syls))) - min(adj_same, 1))
            inter_content_repeats = sum(
                1 for w in cur_syls if w in prev_words and w not in soft_fn_words
            )
            inter_fn_repeats = sum(
                1 for w in cur_syls if w in prev_words and w in soft_fn_words
            )
            bigram_overlaps = sum(
                1 for a, b in zip(cur_syls, cur_syls[1:]) if (a, b) in prev_bigrams
            )
            first_word_overlap = 1.0 if (cur_syls and cur_syls[0] in prev_first_words) else 0.0

            rep_pen = (
                1.6 * intra_repeats
                + 0.65 * inter_content_repeats
                + 0.15 * inter_fn_repeats
                + 3.0 * bigram_overlaps
                + 1.5 * first_word_overlap
                + 4.0 * same_slot_repeats
            )

            # Thưởng mạnh đủ 3 chiều ở Câu 4 (đối Câu 3) & Câu 6 (đối Câu 5):
            # 1. Đối Thanh (tone_opp_ratio) + 2. Đối Từ loại (N/V/A/O + BIO Đơn/Ghép/Láy × HV/TV) + 3. Đối Ý nghĩa (sem_score)
            parallel_bonus = (
                1.4 * tone_opp_ratio
                + 1.8 * pos_ratio
                + 1.6 * nva_ratio
                + 2.2 * sem_score
                + 0.8 * bio_ratio
                + 1.0 * morph_ratio
                + 0.7 * orig_ratio
                + 1.6 * tl_ratio
                if is_parallel_line
                else 0.0
            )
            validity_pen = 0.0 if hard_valid else 10.0
            total = lm_logprob + parallel_bonus - rep_pen - validity_pen

            scored.append(
                CandidateLineScore(
                    text=" ".join(s.tieng for s in analysis.syllables),
                    total_score=total,
                    lm_score=lm_logprob,
                    tone_opposition_ratio=tone_opp_ratio,
                    pos_match_ratio=pos_ratio,
                    content_nva_ratio=nva_ratio,
                    semantic_parallel_score=sem_score,
                    bio_match_ratio=bio_ratio,
                    morph_match_ratio=morph_ratio,
                    origin_match_ratio=orig_ratio,
                    tu_lay_match_ratio=tl_ratio,
                    repetition_penalty=rep_pen,
                )
            )

        scored.sort(key=lambda x: x.total_score, reverse=True)
        return scored

    def _compute_sequence_lm_scores(
        self,
        outputs: Any,
        prompt_len: int,
    ) -> list[float]:
        if getattr(outputs, "sequences_scores", None) is not None:
            return [float(x) for x in outputs.sequences_scores.cpu().tolist()]

        step_scores = getattr(outputs, "scores", None)
        n_seqs = outputs.sequences.shape[0]
        if not step_scores:
            return [0.0] * n_seqs

        stop_ids = {self.trie_bank.newline_token_id, self.trie_bank.eos_token_id}
        pad_id = self.tokenizer.pad_token_id
        results: list[float] = []

        for i in range(n_seqs):
            gen_ids = outputs.sequences[i, prompt_len:].tolist()
            total_lp = 0.0
            n_tok = 0
            for t, tid in enumerate(gen_ids):
                if t >= len(step_scores):
                    break
                if pad_id is not None and tid == pad_id and tid not in stop_ids:
                    break
                logits_row = step_scores[t][i].float()
                finite_mask = torch.isfinite(logits_row)
                if finite_mask.any():
                    log_probs = torch.log_softmax(logits_row, dim=-1)
                    val = log_probs[tid].item()
                    if val == val and val != float("-inf"):
                        total_lp += val
                        n_tok += 1
                if tid in stop_ids:
                    break
            # Chuẩn hóa theo đúng 7 âm tiết cố định của câu Thất ngôn (KHÔNG chia cho n_tok để tránh
            # các từ hiếm tách làm 2-3 subword được pha loãng mẫu số và đẩy điểm giả lên cao!)
            results.append(total_lp / 7.0 if n_tok > 0 else 0.0)
        return results

    def _score_candidates_unmasked_lm(
        self,
        prompt_ids_1d: torch.Tensor,
        cand_gen_ids_list: list[list[int]],
    ) -> Optional[list[float]]:
        """
        Chấm điểm độ trôi chảy ngữ nghĩa THẬT của `PhoGPT` trên phân phối logits GỐC CHƯA MASK `-inf`
        (chuẩn hóa theo đúng 7 âm tiết/câu) chỉ với 1 lượt forward gom batch.
        Nhờ không dùng `outputs.scores` sau mask `-inf`, bất kỳ nhánh đa token gượng ép nào (như `" ng" + "oa"`
        sau `"đứng hiên"`) sẽ lộ rõ log-prob âm rất sâu ở subword thứ 2 và bị loại ngay khi Reranking!
        """
        if not cand_gen_ids_list:
            return []
        prompt_list = prompt_ids_1d.tolist()
        p_len = len(prompt_list)
        if p_len == 0:
            return None

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        full_seqs = [prompt_list + g_ids for g_ids in cand_gen_ids_list]
        max_len = max(len(s) for s in full_seqs)

        batch_ids = torch.full(
            (len(full_seqs), max_len),
            fill_value=pad_id,
            dtype=torch.long,
            device=self.device,
        )
        batch_attn = torch.zeros_like(batch_ids)
        for i, seq in enumerate(full_seqs):
            batch_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
            batch_attn[i, : len(seq)] = 1

        try:
            with torch.no_grad():
                try:
                    fwd_out = self.model(input_ids=batch_ids, attention_mask=batch_attn, use_cache=False)
                except TypeError:
                    fwd_out = self.model(input_ids=batch_ids, attention_mask=batch_attn)
                logits = fwd_out.logits
        except Exception:
            return None

        scores: list[float] = []
        for i, g_ids in enumerate(cand_gen_ids_list):
            g_len = len(g_ids)
            if g_len == 0:
                scores.append(-100.0)
                continue
            step_logits = logits[i, p_len - 1 : p_len - 1 + g_len, :].float()
            step_lp = torch.log_softmax(step_logits, dim=-1)
            target_tensor = torch.tensor(g_ids, dtype=torch.long, device=logits.device)
            sum_lp = step_lp.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1).sum().item()
            scores.append(float(sum_lp) / 7.0)
        return scores

    def generate_single_line(
        self,
        topic: str,
        rule_engine: DuongLuatRuleEngine,
        line_idx: int,
        mask_level: int = 3,
        num_beams: int = 4,
        num_candidates: int = 8,
        couplet_num_candidates: int = 12,
        do_sample: bool = True,
        temperature: float = 0.82,
        top_p: float = 0.92,
        repetition_penalty: float = 1.22,
        max_new_tokens: int = 64,
        use_constrained_decoding: bool = True,
        enable_anti_repetition: bool = True,
        enable_parallel_guidance: bool = True,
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

        prev_lines_syllables = [
            [s.tieng for s in rule_engine.lines[idx].syllables]
            for idx in sorted(rule_engine.lines)
            if idx < line_idx
        ]

        processors = LogitsProcessorList()
        if use_constrained_decoding:
            processors.append(
                DuongLuatTrieLogitsProcessor(
                    prompt_len=prompt_len,
                    constraints=constraints,
                    trie_bank=self.trie_bank,
                    first_syllable_has_leading_space=leading_space_first,
                    prev_lines_syllables=prev_lines_syllables,
                    enable_anti_repetition=enable_anti_repetition,
                    enable_parallel_guidance=enable_parallel_guidance,
                )
            )

        # Ở Câu 4 (đối Câu 3) và Câu 6 (đối Câu 5), mở rộng tập ứng viên để chọn cặp Đối xuất sắc nhất
        effective_candidates = (
            max(num_candidates, couplet_num_candidates)
            if line_idx in (4, 6)
            else num_candidates
        )
        n_ret = min(effective_candidates, max(num_beams, effective_candidates)) if not do_sample else effective_candidates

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

        with torch.no_grad():
            try:
                outputs = self.model.generate(**encoded, **gen_kwargs, use_cache=True)
            except (AttributeError, TypeError, ValueError):
                outputs = self.model.generate(**encoded, **gen_kwargs, use_cache=False)

        fallback_seq_scores = self._compute_sequence_lm_scores(outputs, prompt_len)

        unique_texts: list[str] = []
        unique_gen_ids: list[list[int]] = []
        unique_fallback_scores: list[float] = []
        seen_texts: set[str] = set()
        for seq_tensor, sc in zip(outputs.sequences, fallback_seq_scores):
            gen_ids = seq_tensor[prompt_len:].tolist()
            if self.trie_bank.newline_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(self.trie_bank.newline_token_id)]
            line_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            line_txt = line_txt.splitlines()[0].strip() if line_txt else ""
            if line_txt and line_txt not in seen_texts:
                seen_texts.add(line_txt)
                unique_texts.append(line_txt)
                unique_gen_ids.append(gen_ids)
                unique_fallback_scores.append(float(sc))

        unmasked_scores = self._score_candidates_unmasked_lm(encoded["input_ids"][0], unique_gen_ids)
        final_lm_scores = unmasked_scores if unmasked_scores is not None else unique_fallback_scores
        raw_candidates: list[tuple[str, float]] = list(zip(unique_texts, final_lm_scores))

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
        strict_couplet_tone_7slots: bool = False,
        seed_first_line: Optional[str] = None,
        mask_level: int = 3,
        num_beams: int = 4,
        num_candidates: int = 8,
        couplet_num_candidates: int = 12,
        do_sample: bool = True,
        temperature: float = 0.82,
        top_p: float = 0.92,
        repetition_penalty: float = 1.22,
        max_new_tokens: int = 64,
        use_constrained_decoding: bool = True,
        enable_anti_repetition: bool = True,
        enable_parallel_guidance: bool = True,
        capitalize_display: bool = True,
    ) -> dict[str, Any]:
        engine = DuongLuatRuleEngine(
            extractor=self.extractor,
            luat_ban_dau=luat_ban_dau,
            van_ban_dau=van_ban_dau,
            nhap_van_cau_1=nhap_van_cau_1,
            strict_couplet_tone_7slots=strict_couplet_tone_7slots,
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
                couplet_num_candidates=couplet_num_candidates,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
                use_constrained_decoding=use_constrained_decoding,
                enable_anti_repetition=enable_anti_repetition,
                enable_parallel_guidance=enable_parallel_guidance,
            )
            chosen_line = res["best_line"]
            analysis = engine.register_line(line_idx, chosen_line)
            disp_line = chosen_line[0].upper() + chosen_line[1:] if (capitalize_display and chosen_line) else chosen_line
            res["best_line"] = disp_line
            res["analysis"] = analysis
            poem_lines.append(disp_line)
            step_logs.append(res)

        poem_validation = engine.validate_full_poem()
        return {
            "topic": topic,
            "luat_chinh": "Luật Bằng" if engine.luat_chinh == "B" else "Luật Trắc",
            "target_van": engine.target_van,
            "poem_text": "\n".join(poem_lines),
            "lines": poem_lines,
            "step_logs": step_logs,
            "validation": poem_validation,
            "rule_engine": engine,
        }
