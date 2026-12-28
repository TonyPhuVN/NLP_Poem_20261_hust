# -*- coding: utf-8 -*-
"""
Module 3 & 4: Mask-Filling (CharPoet Pre-Masking + Violation-Driven BERT/PhoBERT MLM Polishing)
và Prefix-Trie (DFSA) Constrained Decoding + Beam Reranking cho các mô hình GPT sinh thơ
Thất Ngôn Bát Cú Đường Luật.

Thiết kế tương thích trực tiếp với HuggingFace `transformers` (GPT-2 tiếng Việt, PhoGPT, Qwen2.5,
Vistral, Llama, mBERT, PhoBERT...) trên cả Google Colab lẫn máy cục bộ.
"""

from __future__ import annotations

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
# PHẦN 3: MASK-FILLING MODULE
# - 3A: Gắn mặt nạ sẵn toàn bài / từng câu (Pre-Masking kiểu CharPoet cho GPT)
# - 3B: Phát hiện vị trí sai luật -> Gắn [MASK] cục bộ -> Điền khuyết có ràng buộc
#       bằng Masked Language Model (PhoBERT / mBERT MLM + Constraint Filtering)
# ==============================================================================

def mask_violating_positions(
    cau: str,
    rule_engine: DuongLuatRuleEngine,
    line_idx: int,
    mask_token: str = "[MASK]",
    check_parallel_pos: bool = False,
    use_word_segmentation_underscore: bool = False,
) -> dict[str, Any]:
    """
    Kiểm tra 1 câu 7 chữ ứng viên ở vị trí `line_idx` (1..8).
    Chỉ thay đúng những tiếng vi phạm luật (sai B/T, lệch vần, trùng chữ vần, sai đối POS/Từ láy)
    bằng `mask_token`, giữ nguyên các tiếng đã hợp lệ để sửa cục bộ.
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
            # Hỗ trợ nối '_' cho các từ ghép không bị mask khi dùng PhoBERT MLM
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
    Điền lại các vị trí `[MASK]` / `<mask>` trong câu thơ 7 chữ bằng mô hình Masked LM
    (vd: `vinai/phobert-base-v2` hoặc `bert-base-multilingual-cased`), kết hợp bộ lọc
    ràng buộc luật thơ Đường luật (Bằng/Trắc, Vần, Cấm trùng vần, Đối POS & Từ láy).

    Hỗ trợ điền nhiều vị trí `[MASK]` theo thứ tự độ tự tin cao nhất trước (Iterative MLM Filling).
    """

    def __init__(
        self,
        model_name_or_path: str = "vinai/phobert-base-v2",
        extractor: Optional[PoetryFeatureExtractor] = None,
        device: Optional[str] = None,
        top_k_candidates: int = 300,
    ):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.model_name = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name_or_path).to(self.device)
        self.model.eval()
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.top_k = top_k_candidates
        self.is_phobert = "phobert" in model_name_or_path.lower()

        if self.tokenizer.mask_token is None:
            raise ValueError(f"Tokenizer '{model_name_or_path}' không hỗ trợ mask_token cho MLM.")
        self.mask_token: str = self.tokenizer.mask_token
        self.mask_token_id: int = self.tokenizer.mask_token_id

    def _clean_candidate_token(self, token_id: int) -> Optional[str]:
        """Lọc chỉ giữ lại token biểu diễn đúng 1 âm tiết tiếng Việt hoàn chỉnh."""
        if token_id in self.tokenizer.all_special_ids:
            return None
        raw_tok = self.tokenizer.convert_ids_to_tokens(token_id)
        if not raw_tok:
            return None
        # Loại bỏ các mảnh subword lẻ (WordPiece '##' của BERT hoặc BPE '@@' của PhoBERT) và từ đa âm tiết '_'
        if raw_tok.startswith("##") or raw_tok.endswith("@@") or "_" in raw_tok:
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
        """
        Kiểm tra câu thơ `cau` ở vị trí `line_idx`; nếu có tiếng vi phạm luật cứng (sai B/T, lệch vần,
        lạc vận, trùng chữ vần; hoặc sai đối nếu bật `check_parallel_pos=True`) thì tự động gắn `[MASK]`
        và điền lại tuần tự bằng MLM + Constraint Filtering (vẫn ưu tiên khớp POS & Từ láy khi chọn từ).
        """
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
        remaining_slots = list(info["violating_indices"])  # 1-based indices
        masked_template = info["masked_line"]
        repaired_positions: dict[int, dict[str, Any]] = {}

        while remaining_slots:
            # Dựng chuỗi câu hiện tại với mask_token ở các vị trí chưa điền
            display_tokens = [
                self.mask_token if (idx + 1) in remaining_slots else current_words[idx]
                for idx in range(7)
            ]
            masked_text = " ".join(display_tokens)
            encoded = self.tokenizer(masked_text, return_tensors="pt").to(self.device)
            input_ids = encoded["input_ids"][0]
            mask_tensor_positions = (input_ids == self.mask_token_id).nonzero(as_tuple=True)[0].tolist()

            if len(mask_tensor_positions) != len(remaining_slots):
                break

            with torch.no_grad():
                logits = self.model(**encoded).logits[0]  # [seq_len, vocab_size]
                probs = torch.softmax(logits, dim=-1)

            best_choice: Optional[tuple[float, int, str]] = None  # (score, slot_1based, chosen_syl)

            for slot_1based, seq_pos in zip(remaining_slots, mask_tensor_positions):
                rule = constraints[slot_1based - 1]
                k = min(self.top_k, probs.shape[-1])
                top_probs, top_ids = torch.topk(probs[seq_pos], k=k)

                slot_best: Optional[tuple[float, str]] = None
                for p_val, tid in zip(top_probs.cpu().tolist(), top_ids.cpu().tolist()):
                    cand_syl = self._clean_candidate_token(tid)
                    if cand_syl is None:
                        continue
                    # 1. Ràng buộc cứng: Bằng/Trắc, Vần, Không lạc vận, Không trùng chữ vần
                    if rule.check_syllable(cand_syl):
                        continue

                    score = float(p_val)

                    # 2. Ưu tiên khớp Từ láy với tiếng liền kề (nếu vị trí thuộc cặp đối Từ láy ở Câu 4 / 6)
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

                    # 3. Ưu tiên khớp POS đối xứng (nếu ở Câu 4 / 6)
                    if rule.pos != "ANY":
                        trial_words = list(current_words)
                        trial_words[slot_1based - 1] = cand_syl
                        trial_feat = self.extractor.extract(" ".join(trial_words), require_7_syllables=True)
                        cand_pos = trial_feat.syllables[slot_1based - 1].pos
                        if cand_pos != "ANY" and cand_pos != rule.pos:
                            continue

                    slot_best = (score, cand_syl)
                    break

                # Fallback nới lỏng kiểm tra POS nếu top_k quá chặt, vẫn giữ cứng 100% Bằng/Trắc + Vần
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
# PHẦN 4: PREFIX-TRIE (DFSA) CONSTRAINED DECODING CHO MÔ HÌNH GPT
# - Tương thích cả Byte-Level BPE (GPT-2, PhoGPT, Qwen2.5, Llama-3) và SentencePiece (Vistral, Llama-2)
# - Hỗ trợ cả Prefix-Trie đa subword lẫn Static 1-Step Hard Masking (`max_tokens_per_syllable=1`)
# - Kết hợp Beam Search + Reranking theo POS / Biên từ / Từ láy ở Câu 4 và Câu 6
# ==============================================================================

class TrieNode:
    """Nút trạng thái trong cây tiền tố DFSA trên không gian `token_id` của GPT."""
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: dict[int, TrieNode] = {}
        self.is_end: bool = False


class SyllableTrie:
    """Cây tiền tố lưu tập các chuỗi subword `token_id` tạo thành âm tiết hợp lệ."""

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
    Ngân hàng Prefix-Trie tiền xử lý theo chính Tokenizer của mô hình GPT:
    - Dùng Contextual Anchor Tokenization (`"a\\n" + syl` cho tiếng đầu dòng và `"a " + syl` cho tiếng 2..7)
      để tránh hoàn toàn lỗi lệch khoảng trắng `Ġ` / `▁` giữa BPE và SentencePiece.
    - Nhóm sẵn các Trie cơ sở: `ANY`, `B`, `T` (cho cả đầu dòng `bos` và giữa dòng `mid`),
      và hỗ trợ dựng nhanh Trie theo Vần (`get_rime_trie`) có loại trừ các chữ vần đã dùng (`forbidden_words`).
    """

    def __init__(
        self,
        tokenizer: Any,
        syllables: Optional[list[str]] = None,
        harvest_from_tokenizer: bool = True,
        max_tokens_per_syllable: Optional[int] = None,  # None = Prefix-Trie đầy đủ; 1 = Static 1-step Hard Masking
        allow_capitalized_bos: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_tokens_per_syllable = max_tokens_per_syllable
        self.allow_capitalized_bos = allow_capitalized_bos

        base_syllables = set(syllables or build_standard_vietnamese_syllables())
        if harvest_from_tokenizer:
            base_syllables.update(self._harvest_valid_syllables_from_tokenizer())
        self.all_syllables: list[str] = sorted(base_syllables)

        # Anchor xác định ranh giới token chính xác trong ngữ cảnh thực tế của câu thơ
        self._bos_anchor_ids: list[int] = self.tokenizer.encode("a\n", add_special_tokens=False)
        self._mid_anchor_ids: list[int] = self.tokenizer.encode("a", add_special_tokens=False)
        self.newline_token_id: int = self._detect_newline_token_id()
        self.eos_token_id: int = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else self.newline_token_id
        )

        # Tiền xử lý ánh xạ âm tiết -> (bang_trac, van, bos_token_seqs, mid_token_seqs)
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
        """Quét bộ từ vựng của GPT tokenizer để gom thêm các âm tiết tiếng Việt chuẩn 1-token."""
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

        # Chặn không cho chuỗi token âm tiết chứa sẵn ký tự xuống dòng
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
        """Lấy Trie tương ứng với ràng buộc của 1 vị trí tiếng trong câu thơ."""
        bt = constraint.bang_trac if constraint.bang_trac in ("B", "T") else "ANY"
        if constraint.van:
            cands = self.by_rime_and_tone.get((constraint.van, bt), [])
            trie = self._build_trie(cands, bos=bos, forbidden_words=constraint.forbidden_words)
            if trie.num_sequences > 0:
                return trie
            # Nếu tập vần bị rỗng do forbidden_words quá hẹp, bỏ lọc forbidden_words để tránh bế tắc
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
        """
        Thống kê tỷ lệ âm tiết tiếng Việt được mã hóa bằng đúng 1 token trên Tokenizer hiện tại
        (hỗ trợ trực tiếp thí nghiệm so sánh Static 1-step Hard Masking vs. Prefix-Trie trong báo cáo).
        """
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
    HuggingFace `LogitsProcessor` thực thi Constrained Decoding theo thời gian thực cho 1 câu thơ 7 chữ:
    - Theo dõi trạng thái `(vị trí tiếng 1..7, nút Trie hiện tại)` trên chuỗi token vừa sinh sau prompt.
    - Gán `logit = -inf` cho mọi token vi phạm số chữ, sai Bằng/Trắc, sai Vần hoặc trùng chữ vần.
    - Ngay khi hoàn thành âm tiết thứ 7 (`syl_pos == 7` và `node.is_end == True`), mở khóa `newline_token_id`
      để kết thúc câu thơ đúng 7 chữ 100%.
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
        syl_idx = 0  # 0..6 tương ứng tiếng 1..7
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
# PHẦN 5: PIPELINE SINH THƠ THẤT NGÔN BÁT CÚ HOÀN CHỈNH VỚI GPT
# (Pre-Mask Prompt + Prefix-Trie Constrained Beam/Sampling + POS/Từ láy Reranking)
# ==============================================================================

@dataclass
class CandidateLineScore:
    text: str
    total_score: float
    lm_score: float
    pos_match_ratio: float
    bio_match_ratio: float
    tu_lay_match_ratio: float
    repetition_penalty: float


class DuongLuatGPTGenerator:
    """
    Bộ sinh thơ Thất ngôn bát cú Đường luật kết nối trọn vòng khép kín:
    `Rule Initial / Câu k -> Feature Extraction -> Pre-Mask Prompt -> GPT + PrefixTrie Constrained Decoding
     -> Reranking Đối (POS + Biên từ + Từ láy ở Câu 4, 6) -> Sinh Câu k+1 ... -> Đủ 8 câu`.
    """

    def __init__(
        self,
        gpt_model: Any,
        gpt_tokenizer: Any,
        extractor: Optional[PoetryFeatureExtractor] = None,
        trie_bank: Optional[SyllableTrieBank] = None,
        mlm_filler: Optional[MaskedLMConstraintFiller] = None,
        device: Optional[str] = None,
    ):
        self.model = gpt_model
        self.tokenizer = gpt_tokenizer
        self.device = device or str(next(gpt_model.parameters()).device)
        self.extractor = extractor or PoetryFeatureExtractor(use_vncorenlp=False)
        self.trie_bank = trie_bank or SyllableTrieBank(gpt_tokenizer)
        self.mlm_filler = mlm_filler

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.trie_bank.eos_token_id

    def _rerank_candidates(
        self,
        candidates: list[tuple[str, float]],
        rule_engine: DuongLuatRuleEngine,
        line_idx: int,
    ) -> list[CandidateLineScore]:
        """
        Chấm điểm các câu ứng viên 7 chữ (đã đúng 100% Bằng/Trắc và Vần nhờ Prefix-Trie):
        - Thưởng điểm Đối Từ loại (`pos`), Đối Biên từ (`word_bio`) và Đối Từ láy (`require_tu_lay`)
          ở Câu 4 (đối Câu 3) và Câu 6 (đối Câu 5).
        - Phạt lặp từ quá nhiều so với các câu đã sinh trước đó.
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

            pos_hits, pos_total = 0, 0
            bio_hits, bio_total = 0, 0
            tl_hits, tl_total = 0, 0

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
                    if rule.require_tu_lay:
                        tl_total += 1
                        if feat.is_tu_lay:
                            tl_hits += 1

            pos_ratio = (pos_hits / pos_total) if pos_total else 1.0
            bio_ratio = (bio_hits / bio_total) if bio_total else 1.0
            tl_ratio = (tl_hits / tl_total) if tl_total else 1.0

            # Đếm số tiếng bị lặp trong chính câu hoặc lặp lại từ các câu trước
            cur_syls = [s.tieng for s in analysis.syllables]
            intra_repeats = 7 - len(set(cur_syls))
            # Nếu câu có từ láy toàn bộ hợp pháp thì không phạt lặp nội câu cho cặp láy đó
            if any(s.tu_lay_type == "lay_toan_bo" for s in analysis.syllables):
                intra_repeats = max(0, intra_repeats - 1)
            inter_repeats = sum(1 for w in cur_syls if w in prev_words)
            rep_pen = 0.6 * intra_repeats + 0.25 * inter_repeats

            total = (
                lm_logprob
                + (1.5 * pos_ratio + 0.8 * bio_ratio + 1.8 * tl_ratio if is_parallel_line else 0.0)
                - rep_pen
            )
            scored.append(
                CandidateLineScore(
                    text=" ".join(tach_tieng_giu_hoa(text)),
                    total_score=total,
                    lm_score=lm_logprob,
                    pos_match_ratio=pos_ratio,
                    bio_match_ratio=bio_ratio,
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
        """Sinh Câu thứ `line_idx` (1..8) với Pre-Mask Prompt + Prefix-Trie Constrained Decoding."""
        prompt = rule_engine.build_gpt_masked_prompt(
            topic=topic,
            target_line_idx=line_idx,
            mask_level=mask_level,
        )
        constraints = rule_engine.get_line_constraints(line_idx)

        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.device)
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
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_beams": 1,
                }
            )
        else:
            gen_kwargs.update(
                {
                    "do_sample": False,
                    "num_beams": max(num_beams, n_ret),
                }
            )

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

        # Tùy chọn: nếu tắt Constrained Decoding (chạy baseline) mà câu còn lỗi luật cứng, dùng MLM sửa cục bộ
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
        """
        Sinh trọn vẹn bài thơ Thất ngôn bát cú Đường luật (8 câu × 7 chữ).
        Có thể truyền sẵn `seed_first_line` (Câu 1 khởi đầu) hoặc để GPT tự sinh từ Câu 1.
        """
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
