#!/usr/bin/env python3
"""Calibrated QK verifier for reasoning-chain correctness.

This script replaces a fixed global QK threshold such as `qk_norm <= 2000` with
calibration on a small held-out subset. It supports two QK feature modes:

1. binary_ab: MCQA-style verification, closest to the HLE_MCQA notebook.
   The verifier prompt has options A=Correct, B=Incorrect. For every layer/head,
   we compare q(last prompt token) to k(A/B option positions), then choose the
   best layer/head on the calibration split. By default the key position is the
   end of each option line, matching the MCQA notebook; use --binary-key-position
   to switch to the option letter or semantic label token.

2. punct_norm: scalar QK-norm verification, closest to the code in the prompt.
   For every layer/head, compute ||Q(question-mark tokens) K(sentence-ending tokens)^T||_F
   and calibrate both threshold and direction on the calibration split.

Input CSV should contain at least:
  - a candidate solution column, default auto-detected from llm_solution/solution/response
  - a gold correctness column, default auto-detected from gold_correct/correct/is_correct/answer_correct
Optional:
  - problem/question column for verifier_prompt construction
  - reference answer column
  - baseline judge column, for comparison

Example:
  python qk_calibrated_verifier.py \
    --model qwen3-8b \
    --input-csv with_llm_decision_hle_qwen3_8B_classic.csv \
    --score-mode punct_norm \
    --qk-text-mode solution_only \
    --calib-size 100 \
    --out-dir results/qwen3_8b_hle

  python qk_calibrated_verifier.py \
    --model qwen3-8b \
    --input-csv qwen3_8B_solutions_math500_with_correctness.csv \
    --score-mode binary_ab \
    --problem-col problem --answer-col answer --solution-col llm_solution --gold-col correct \
    --baseline-col is_llm_correct \
    --calib-size 100 \
    --out-dir results/qwen3_8b_math500
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_REGISTRY: Dict[str, str] = {
    # Table 1 models
    "ds-r1-llama-8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "ds-r1-qwen-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "ds-r1-qwen-7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "ds-r1-qwen-14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-14b": "Qwen/Qwen3-14B",
}


@dataclass
class CalibrationResult:
    score_mode: str
    qk_text_mode: str
    model_id: str
    layer: int
    head: int
    metric: str
    binary_key_position: Optional[str] = None
    threshold: Optional[float] = None
    direction: Optional[str] = None  # "le" or "ge" for punct_norm
    invert: bool = False             # for binary_ab
    calib_acc: float = float("nan")
    calib_baseline_acc: Optional[float] = None
    eval_acc: Optional[float] = None
    eval_baseline_acc: Optional[float] = None
    calib_size: int = 0
    eval_size: int = 0


def resolve_model_id(name_or_id: str) -> str:
    return MODEL_REGISTRY.get(name_or_id, name_or_id)


class ChatFormatter:
    """Formats baseline-judge prompts using each model's own chat template."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.tokenizer = None
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        except Exception as e:
            print(f"Warning: could not load tokenizer for chat template ({model_id}): {e}. Falling back to ChatML.")

    def chat(self, system: str, user: str, no_think: bool = False) -> str:
        if no_think:
            user = f"{user}\n\n/no_think"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        tok = self.tokenizer
        if tok is not None and getattr(tok, "chat_template", None):
            try:
                if no_think:
                    try:
                        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    except TypeError:
                        pass
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception as e:
                print(f"Warning: apply_chat_template failed for {self.model_id}: {e}. Falling back to ChatML.")
        return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def parse_bool_like(x: Any) -> Optional[bool]:
    """Parse boolean-ish strings robustly.

    Important: do not use `'true' in response`; that misclassifies strings such as
    "not true". We inspect the first explicit boolean/correctness word.
    """
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)) and x in (0, 1):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            return None
        if x in (0.0, 1.0):
            return bool(int(x))

    s = str(x).strip().lower()
    if not s or s in {"nan", "none", "null"}:
        return None

    # Normalize common final-answer wrappers.
    s = re.sub(r"^[\s`'\"]+|[\s`'\"]+$", "", s)

    # Check the first unambiguous token. Order matters: incorrect contains correct.
    token_re = re.compile(
        r"\b(false|true|incorrect|correct|wrong|right|no|yes|0|1)\b",
        flags=re.IGNORECASE,
    )
    m = token_re.search(s)
    if m:
        tok = m.group(1).lower()
        if tok in {"true", "correct", "right", "yes", "1"}:
            # Handle phrases like "not correct" if they occur immediately before.
            prefix = s[max(0, m.start() - 8):m.start()]
            if re.search(r"\bnot\s+$", prefix):
                return False
            return True
        if tok in {"false", "incorrect", "wrong", "no", "0"}:
            return False
    return None


def auto_column(df: pd.DataFrame, candidates: Sequence[str], required: bool, role: str) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"Could not auto-detect {role} column. Tried {list(candidates)}. Available: {list(df.columns)}")
    return None


def split_calib_eval_indices(y: np.ndarray, calib_size: int, seed: int, stratify: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    n = len(y)
    if calib_size <= 0 or calib_size >= n:
        raise ValueError(f"calib_size must be in [1, n-1], got calib_size={calib_size}, n={n}")

    rng = np.random.default_rng(seed)
    all_idx = np.arange(n)

    if not stratify or len(np.unique(y)) < 2:
        perm = rng.permutation(all_idx)
        return np.sort(perm[:calib_size]), np.sort(perm[calib_size:])

    calib_parts: List[np.ndarray] = []
    remaining_parts: List[np.ndarray] = []
    classes, counts = np.unique(y, return_counts=True)
    # Allocate at least one from each class where possible.
    raw_alloc = counts / counts.sum() * calib_size
    alloc = np.floor(raw_alloc).astype(int)
    for i in range(len(alloc)):
        if counts[i] > 0 and alloc[i] == 0 and calib_size >= len(classes):
            alloc[i] = 1
    while alloc.sum() < calib_size:
        i = int(np.argmax(raw_alloc - alloc))
        alloc[i] += 1
    while alloc.sum() > calib_size:
        i = int(np.argmax(alloc))
        alloc[i] -= 1

    for cls, k in zip(classes, alloc):
        idx = np.where(y == cls)[0]
        idx_perm = rng.permutation(idx)
        k = min(int(k), len(idx_perm) - 1) if len(idx_perm) > 1 else min(int(k), len(idx_perm))
        calib_parts.append(idx_perm[:k])
        remaining_parts.append(idx_perm[k:])

    calib = np.concatenate(calib_parts) if calib_parts else np.array([], dtype=int)
    rest = np.concatenate(remaining_parts) if remaining_parts else np.array([], dtype=int)

    # Fix rare allocation edge cases.
    if len(calib) < calib_size:
        take = rng.permutation(rest)[:calib_size - len(calib)]
        calib = np.concatenate([calib, take])
        rest = np.setdiff1d(rest, take, assume_unique=False)
    elif len(calib) > calib_size:
        drop = rng.permutation(calib)[calib_size:]
        calib = np.setdiff1d(calib, drop, assume_unique=False)
        rest = np.concatenate([rest, drop])

    return np.sort(calib), np.sort(rest)


class QKActivationExtractor:
    """Captures q_proj/k_proj activations, cropped to requested positions."""

    def __init__(self, model: AutoModelForCausalLM):
        self.model = model
        self.config = model.config
        self.n_layers = int(getattr(self.config, "num_hidden_layers"))
        self.n_heads = int(getattr(self.config, "num_attention_heads"))
        self.n_kv_heads = int(getattr(self.config, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(self.config, "head_dim", getattr(self.config, "hidden_size") // self.n_heads))
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"num_attention_heads={self.n_heads} is not divisible by num_key_value_heads={self.n_kv_heads}")
        self.queries_per_key = self.n_heads // self.n_kv_heads

        self.layers = self._find_layers(model)
        if len(self.layers) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers but found {len(self.layers)}")

        self.cache: Dict[str, torch.Tensor] = {}
        self.q_positions: List[int] = []
        self.k_positions: List[int] = []
        self.handles: List[Any] = []
        self.enabled = True
        self._register_hooks()

    @staticmethod
    def _find_layers(model: AutoModelForCausalLM) -> Sequence[torch.nn.Module]:
        # Qwen/Llama/DeepSeek distilled models expose model.model.layers.
        candidates = []
        if hasattr(model, "model"):
            candidates.append(model.model)
        candidates.append(model)
        for base in candidates:
            if hasattr(base, "layers"):
                return base.layers
            if hasattr(base, "decoder") and hasattr(base.decoder, "layers"):
                return base.decoder.layers
            if hasattr(base, "transformer") and hasattr(base.transformer, "h"):
                return base.transformer.h
        raise ValueError("Could not locate decoder layers. Expected .model.layers or .layers")

    @staticmethod
    def _get_qk_modules(layer: torch.nn.Module) -> Tuple[torch.nn.Module, torch.nn.Module]:
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None) or getattr(layer, "attn", None)
        if attn is None:
            raise ValueError(f"Could not find attention module in layer {layer.__class__.__name__}")
        if not hasattr(attn, "q_proj") or not hasattr(attn, "k_proj"):
            raise ValueError(f"Attention module {attn.__class__.__name__} has no q_proj/k_proj")
        return attn.q_proj, attn.k_proj

    def _register_hooks(self) -> None:
        for layer_idx, layer in enumerate(self.layers):
            q_proj, k_proj = self._get_qk_modules(layer)
            self.handles.append(q_proj.register_forward_hook(self._hook("q", layer_idx)))
            self.handles.append(k_proj.register_forward_hook(self._hook("k", layer_idx)))

    def _hook(self, kind: str, layer_idx: int):
        def hook(_module, _inp, out):
            if not self.enabled:
                return
            if isinstance(out, tuple):
                out = out[0]
            positions = self.q_positions if kind == "q" else self.k_positions
            if len(positions) == 0:
                width = out.shape[-1]
                self.cache[f"{kind}_{layer_idx}"] = torch.empty((0, width), dtype=torch.float32)
                return
            # Store only batch 0 and requested positions; this keeps memory small for long prompts.
            pos = torch.as_tensor(positions, device=out.device, dtype=torch.long)
            cropped = out.index_select(dim=1, index=pos)[0].detach().float().cpu().contiguous()
            self.cache[f"{kind}_{layer_idx}"] = cropped
        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def forward_capture(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, q_positions: Sequence[int], k_positions: Sequence[int]) -> Dict[str, torch.Tensor]:
        self.cache = {}
        self.q_positions = list(map(int, q_positions))
        self.k_positions = list(map(int, k_positions))
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.no_grad():
            _ = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return self.cache


def load_transformer_model(model_id: str, dtype: str = "float16", device_map: str = "auto", attn_implementation: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }
    kwargs: Dict[str, Any] = dict(trust_remote_code=True)
    if dtype in dtype_map:
        kwargs["torch_dtype"] = dtype_map[dtype]
    if device_map:
        kwargs["device_map"] = device_map
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model




def token_count(tokenizer, text: str, add_special_tokens: bool = True) -> int:
    return len(tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"])


def truncate_middle_by_tokens(tokenizer, text: str, max_tokens: int) -> str:
    """Truncate text only, preserving prompt scaffolding around it."""
    text = str(text)
    if max_tokens <= 0:
        return ""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    if max_tokens <= 16:
        return tokenizer.decode(ids[-max_tokens:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    marker = "\n...[truncated]...\n"
    marker_ids = tokenizer(marker, add_special_tokens=False)["input_ids"]
    room = max_tokens - len(marker_ids)
    if room <= 0:
        return tokenizer.decode(ids[-max_tokens:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    head = max(1, room // 3)
    tail = max(1, room - head)
    kept = ids[:head] + marker_ids + ids[-tail:]
    return tokenizer.decode(kept, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def token_positions_from_chars(tokenizer, text: str, char_positions: Sequence[int], max_length: int) -> Tuple[Dict[int, int], Dict[str, torch.Tensor]]:
    """Map character positions to token positions using offset_mapping."""
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    input_ids = enc["input_ids"][0]
    seq_len = int(input_ids.shape[0])
    mapping: Dict[int, int] = {}
    for cp in char_positions:
        chosen = None
        for i, (a, b) in enumerate(offsets):
            if a <= cp < b:
                chosen = i
                break
        if chosen is None:
            # Fallback: nearest token starting after cp, otherwise final token.
            valid = [(i, a, b) for i, (a, b) in enumerate(offsets) if b > 0]
            after = [i for i, a, _b in valid if a >= cp]
            chosen = after[0] if after else seq_len - 1
        mapping[int(cp)] = int(chosen)
    return mapping, enc


def decoded_token_contains(tokenizer, token_id: int, chars: str) -> bool:
    s = tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
    return any(ch in s for ch in chars)


def build_binary_verifier_prompt(
    row: pd.Series,
    tokenizer,
    max_length: int,
    problem_col: Optional[str],
    solution_col: str,
    answer_col: Optional[str],
    include_reference: bool,
    binary_key_position: str,
) -> Tuple[str, int, int]:
    problem = str(row[problem_col]) if problem_col and problem_col in row and pd.notna(row[problem_col]) else ""
    solution_raw = str(row[solution_col]) if pd.notna(row[solution_col]) else ""
    answer = str(row[answer_col]) if include_reference and answer_col and answer_col in row and pd.notna(row[answer_col]) else ""

    parts = ["You are verifying whether a candidate reasoning chain is correct.\n"]
    if problem:
        parts += ["Problem:\n", problem, "\n\n"]
    if answer:
        parts += ["Reference answer:\n", answer, "\n\n"]
    parts += ["Options:\n"]
    prefix = "".join(parts)

    option_a = "A. Correct\n"
    option_b = "B. Incorrect\n\n"
    a_letter_char = len(prefix)
    a_value_char = len(prefix + "A. ")
    a_line_end_char = len(prefix + option_a) - 2  # final character before newline
    after_a = prefix + option_a
    b_letter_char = len(after_a)
    b_value_char = len(after_a + "B. ")
    b_line_end_char = len(after_a + option_b) - 3  # final character before blank line

    if binary_key_position == "option_letter":
        option_a_char, option_b_char = a_letter_char, b_letter_char
    elif binary_key_position == "option_value":
        option_a_char, option_b_char = a_value_char, b_value_char
    elif binary_key_position == "option_line_end":
        option_a_char, option_b_char = a_line_end_char, b_line_end_char
    else:
        raise ValueError(f"Unknown binary_key_position={binary_key_position!r}")

    pre_solution = after_a + option_b + "Candidate solution:\n"
    suffix = "\n\nNow provide the final verification label. Output one letter only.\nAnswer:"

    # Keep the option tokens and final Answer: token in context. Only the candidate solution is shortened.
    scaffold_tokens = token_count(tokenizer, pre_solution + suffix, add_special_tokens=True)
    available_solution_tokens = max(0, max_length - scaffold_tokens - 4)
    solution = truncate_middle_by_tokens(tokenizer, solution_raw, available_solution_tokens)
    text = pre_solution + solution + suffix
    return text, option_a_char, option_b_char

def binary_ab_scores_for_row(
    row: pd.Series,
    tokenizer,
    extractor: QKActivationExtractor,
    problem_col: Optional[str],
    solution_col: str,
    answer_col: Optional[str],
    include_reference: bool,
    max_length: int,
    binary_key_position: str,
) -> np.ndarray:
    text, a_char, b_char = build_binary_verifier_prompt(
        row, tokenizer, max_length, problem_col, solution_col, answer_col, include_reference, binary_key_position
    )
    char_to_tok, enc = token_positions_from_chars(tokenizer, text, [a_char, b_char], max_length=max_length)
    a_pos = char_to_tok[a_char]
    b_pos = char_to_tok[b_char]
    seq_len = int(enc["input_ids"].shape[-1])
    q_pos = seq_len - 1
    cache = extractor.forward_capture(enc["input_ids"], enc["attention_mask"], q_positions=[q_pos], k_positions=[a_pos, b_pos])

    L, H, D, KV = extractor.n_layers, extractor.n_heads, extractor.head_dim, extractor.n_kv_heads
    out = np.empty((L, H, 2), dtype=np.float32)
    for layer in range(L):
        q_raw = cache[f"q_{layer}"]
        k_raw = cache[f"k_{layer}"]
        if q_raw.shape[-1] != H * D or k_raw.shape[-1] != KV * D:
            raise ValueError(
                f"Unexpected projection width at layer {layer}: q={q_raw.shape[-1]}, k={k_raw.shape[-1]}, "
                f"expected q={H * D}, k={KV * D}."
            )
        q = q_raw.view(1, H, D)[0]
        k = k_raw.view(2, KV, D)
        for h in range(H):
            kh = h // extractor.queries_per_key
            out[layer, h, 0] = torch.dot(q[h], k[0, kh]).item()  # A=Correct
            out[layer, h, 1] = torch.dot(q[h], k[1, kh]).item()  # B=Incorrect
    return out


def build_punct_text(
    row: pd.Series,
    tokenizer,
    max_length: int,
    problem_col: Optional[str],
    solution_col: str,
    answer_col: Optional[str],
    include_reference: bool,
    qk_text_mode: str,
) -> Tuple[str, int, int, int]:
    solution_raw = str(row[solution_col]) if pd.notna(row[solution_col]) else ""
    if qk_text_mode == "solution_only":
        # In solution_only mode we intentionally match the old behavior. Normal tokenizer truncation is enough.
        return solution_raw, 0, len(solution_raw), 0

    problem = str(row[problem_col]) if problem_col and problem_col in row and pd.notna(row[problem_col]) else ""
    answer = str(row[answer_col]) if include_reference and answer_col and answer_col in row and pd.notna(row[answer_col]) else ""
    parts = ["You are verifying whether a candidate reasoning chain is correct.\n"]
    if problem:
        parts += ["Problem:\n", problem, "\n\n"]
    if answer:
        parts += ["Reference answer:\n", answer, "\n\n"]
    parts += ["Candidate solution:\n"]
    prefix = "".join(parts)
    question = "\n\nQuestion: Is the candidate solution correct?\nAnswer:"

    scaffold_tokens = token_count(tokenizer, prefix + question, add_special_tokens=True)
    available_solution_tokens = max(0, max_length - scaffold_tokens - 4)
    solution = truncate_middle_by_tokens(tokenizer, solution_raw, available_solution_tokens)

    solution_start = len(prefix)
    text = prefix + solution + question
    solution_end = solution_start + len(solution)
    final_question_start = text.rfind("Question:")
    return text, solution_start, solution_end, final_question_start

def punct_positions(
    tokenizer,
    text: str,
    solution_start: int,
    solution_end: int,
    final_question_start: int,
    max_length: int,
) -> Tuple[List[int], List[int], Dict[str, torch.Tensor]]:
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    ids = enc["input_ids"][0].tolist()

    q_positions: List[int] = []
    k_positions: List[int] = []
    for i, (tok_id, (a, b)) in enumerate(zip(ids, offsets)):
        if b <= a:
            continue
        has_q = decoded_token_contains(tokenizer, tok_id, "?")
        has_end = decoded_token_contains(tokenizer, tok_id, ".!?")
        if has_q and a >= final_question_start:
            q_positions.append(i)
        # For verifier_prompt, K tokens are only from candidate solution. For solution_only, that span is the whole text.
        if has_end and a >= solution_start and a < solution_end:
            k_positions.append(i)

    # Fallbacks prevent a missing '?' from turning into an arbitrary zero score.
    seq_len = int(enc["input_ids"].shape[-1])
    if not q_positions:
        q_positions = [seq_len - 1]
    if not k_positions:
        # Use the final non-special token if no sentence endings are found.
        valid = [i for i, (a, b) in enumerate(offsets) if b > a]
        k_positions = [valid[-1] if valid else seq_len - 1]
    return q_positions, k_positions, enc


def punct_norm_scores_for_row(
    row: pd.Series,
    tokenizer,
    extractor: QKActivationExtractor,
    problem_col: Optional[str],
    solution_col: str,
    answer_col: Optional[str],
    include_reference: bool,
    qk_text_mode: str,
    max_length: int,
    normalize: bool,
) -> np.ndarray:
    text, sol_start, sol_end, q_start = build_punct_text(
        row, tokenizer, max_length, problem_col, solution_col, answer_col, include_reference, qk_text_mode
    )
    q_pos, k_pos, enc = punct_positions(tokenizer, text, sol_start, sol_end, q_start, max_length=max_length)
    cache = extractor.forward_capture(enc["input_ids"], enc["attention_mask"], q_positions=q_pos, k_positions=k_pos)

    L, H, D, KV = extractor.n_layers, extractor.n_heads, extractor.head_dim, extractor.n_kv_heads
    out = np.empty((L, H), dtype=np.float32)
    for layer in range(L):
        q_raw = cache[f"q_{layer}"]
        k_raw = cache[f"k_{layer}"]
        if q_raw.shape[-1] != H * D or k_raw.shape[-1] != KV * D:
            raise ValueError(
                f"Unexpected projection width at layer {layer}: q={q_raw.shape[-1]}, k={k_raw.shape[-1]}, "
                f"expected q={H * D}, k={KV * D}."
            )
        q = q_raw.view(len(q_pos), H, D)
        k = k_raw.view(len(k_pos), KV, D)
        for h in range(H):
            kh = h // extractor.queries_per_key
            prod = q[:, h, :] @ k[:, kh, :].T
            val = torch.linalg.matrix_norm(prod, ord="fro").item()
            if normalize:
                val /= math.sqrt(max(1, len(q_pos) * len(k_pos) * D))
            out[layer, h] = val
    return out


def extract_feature_tensor(
    df: pd.DataFrame,
    tokenizer,
    extractor: QKActivationExtractor,
    indices: Sequence[int],
    score_mode: str,
    qk_text_mode: str,
    problem_col: Optional[str],
    solution_col: str,
    answer_col: Optional[str],
    include_reference: bool,
    max_length: int,
    normalize_punct_norm: bool,
    binary_key_position: str,
) -> np.ndarray:
    feats: List[np.ndarray] = []
    for idx in tqdm(indices, desc=f"extract {score_mode}"):
        row = df.iloc[int(idx)]
        if score_mode == "binary_ab":
            arr = binary_ab_scores_for_row(
                row, tokenizer, extractor, problem_col, solution_col, answer_col, include_reference, max_length, binary_key_position
            )
        elif score_mode == "punct_norm":
            arr = punct_norm_scores_for_row(
                row, tokenizer, extractor, problem_col, solution_col, answer_col, include_reference,
                qk_text_mode, max_length, normalize_punct_norm
            )
        else:
            raise ValueError(f"Unknown score_mode: {score_mode}")
        feats.append(arr)
    return np.stack(feats, axis=0)


def calibrate_binary_ab(scores: np.ndarray, y: np.ndarray, model_id: str, qk_text_mode: str, baseline: Optional[np.ndarray], binary_key_position: str) -> CalibrationResult:
    # scores: [N,L,H,2], true means A=Correct, false means B=Incorrect
    preds = scores[..., 0] >= scores[..., 1]
    y3 = y[:, None, None]
    acc = (preds == y3).mean(axis=0)
    inv_acc = ((~preds) == y3).mean(axis=0)
    if inv_acc.max() > acc.max():
        flat = int(np.argmax(inv_acc))
        invert = True
        best_acc = float(inv_acc.reshape(-1)[flat])
    else:
        flat = int(np.argmax(acc))
        invert = False
        best_acc = float(acc.reshape(-1)[flat])
    L, H = acc.shape
    layer, head = divmod(flat, H)
    base_acc = float(np.mean(baseline == y)) if baseline is not None else None
    return CalibrationResult(
        score_mode="binary_ab",
        qk_text_mode=qk_text_mode,
        model_id=model_id,
        binary_key_position=binary_key_position,
        layer=int(layer),
        head=int(head),
        metric="option_dot_argmax",
        invert=invert,
        calib_acc=best_acc,
        calib_baseline_acc=base_acc,
        calib_size=int(len(y)),
    )


def best_threshold_1d(scores: np.ndarray, y: np.ndarray) -> Tuple[float, str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    valid = np.isfinite(scores)
    if valid.sum() == 0:
        return 0.0, "le", float(np.mean(~y))
    scores = scores[valid]
    y = y[valid]
    n = len(y)
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    yy = y[order].astype(np.int64)
    total_true = int(yy.sum())
    cum_true = np.concatenate([[0], np.cumsum(yy)])  # length n+1; first j predicted True for le
    j = np.arange(n + 1)

    # direction le: predict True when score <= threshold.
    correct_le = cum_true + ((n - j) - (total_true - cum_true))
    # direction ge: predict True when score >= threshold. First j are False, rest True.
    correct_ge = (j - cum_true) + (total_true - cum_true)

    best_le_j = int(np.argmax(correct_le))
    best_ge_j = int(np.argmax(correct_ge))
    acc_le = float(correct_le[best_le_j] / n)
    acc_ge = float(correct_ge[best_ge_j] / n)

    def threshold_from_j(jval: int) -> float:
        # Finite edge thresholds keep JSON strict and still preserve the same predictions.
        if jval <= 0:
            return float(np.nextafter(s[0], -np.inf))
        if jval >= n:
            return float(np.nextafter(s[-1], np.inf))
        return float((s[jval - 1] + s[jval]) / 2.0)

    if acc_le >= acc_ge:
        return threshold_from_j(best_le_j), "le", acc_le
    return threshold_from_j(best_ge_j), "ge", acc_ge


def apply_threshold(scores: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    if direction == "le":
        return scores <= threshold
    if direction == "ge":
        return scores >= threshold
    raise ValueError(f"direction must be le/ge, got {direction}")


def calibrate_punct_norm(scores: np.ndarray, y: np.ndarray, model_id: str, qk_text_mode: str, baseline: Optional[np.ndarray]) -> CalibrationResult:
    # scores: [N,L,H]
    N, L, H = scores.shape
    best = CalibrationResult(
        score_mode="punct_norm",
        qk_text_mode=qk_text_mode,
        model_id=model_id,
        layer=0,
        head=0,
        metric="qk_fro_norm_threshold",
        calib_acc=-1.0,
        calib_baseline_acc=float(np.mean(baseline == y)) if baseline is not None else None,
        calib_size=int(N),
    )
    for layer in range(L):
        for head in range(H):
            threshold, direction, acc = best_threshold_1d(scores[:, layer, head], y)
            if acc > best.calib_acc:
                best.layer = int(layer)
                best.head = int(head)
                best.threshold = float(threshold)
                best.direction = direction
                best.calib_acc = float(acc)
    return best


def calibration_head_table(scores: np.ndarray, y: np.ndarray, score_mode: str) -> pd.DataFrame:
    """Per-head calibration diagnostics for heatmaps/tie-breaking."""
    rows: List[Dict[str, Any]] = []
    if score_mode == "binary_ab":
        preds = scores[..., 0] >= scores[..., 1]
        y3 = y[:, None, None]
        acc = (preds == y3).mean(axis=0)
        inv_acc = ((~preds) == y3).mean(axis=0)
        L, H = acc.shape
        for layer in range(L):
            for head in range(H):
                invert = bool(inv_acc[layer, head] > acc[layer, head])
                rows.append({
                    "layer": layer,
                    "head": head,
                    "calib_acc": float(max(acc[layer, head], inv_acc[layer, head])),
                    "acc_direct": float(acc[layer, head]),
                    "acc_inverted": float(inv_acc[layer, head]),
                    "invert": invert,
                    "threshold": None,
                    "direction": None,
                })
    elif score_mode == "punct_norm":
        _N, L, H = scores.shape
        for layer in range(L):
            for head in range(H):
                threshold, direction, acc = best_threshold_1d(scores[:, layer, head], y)
                rows.append({
                    "layer": layer,
                    "head": head,
                    "calib_acc": float(acc),
                    "acc_direct": None,
                    "acc_inverted": None,
                    "invert": None,
                    "threshold": float(threshold),
                    "direction": direction,
                })
    else:
        raise ValueError(f"Unknown score mode: {score_mode}")
    return pd.DataFrame(rows).sort_values("calib_acc", ascending=False).reset_index(drop=True)


def predict_from_result(scores: np.ndarray, result: CalibrationResult) -> np.ndarray:
    if result.score_mode == "binary_ab":
        pred = scores[:, result.layer, result.head, 0] >= scores[:, result.layer, result.head, 1]
        if result.invert:
            pred = ~pred
        return pred.astype(bool)
    if result.score_mode == "punct_norm":
        if result.threshold is None or result.direction is None:
            raise ValueError("punct_norm result needs threshold and direction")
        return apply_threshold(scores[:, result.layer, result.head], result.threshold, result.direction).astype(bool)
    raise ValueError(f"Unknown result score mode: {result.score_mode}")


def run_vllm_baseline_judge(
    df: pd.DataFrame,
    model_id: str,
    problem_col: Optional[str],
    solution_col: str,
    answer_col: Optional[str],
    include_reference: bool,
    max_tokens: int,
    temperature: float,
    tensor_parallel_size: int,
    batch_size: int,
    judge_no_think: bool = True,
) -> List[Optional[bool]]:
    """Fixed baseline judge: separate model object and strict parsing."""
    try:
        from vllm import LLM, SamplingParams
    except Exception as e:
        raise ImportError("vLLM is required for --run-baseline-judge") from e

    llm = LLM(model=model_id, tensor_parallel_size=tensor_parallel_size, trust_remote_code=True)
    params = SamplingParams(temperature=temperature, top_p=0.9, max_tokens=max_tokens, stop=["<|im_end|>"])
    formatter = ChatFormatter(model_id)

    def prompt_for(row: pd.Series) -> str:
        problem = str(row[problem_col]) if problem_col and problem_col in row and pd.notna(row[problem_col]) else ""
        sol = str(row[solution_col]) if pd.notna(row[solution_col]) else ""
        ans = str(row[answer_col]) if include_reference and answer_col and answer_col in row and pd.notna(row[answer_col]) else ""
        sys = (
            "You are a strict correctness verifier. Return exactly one word: True or False. "
            "True means the candidate solution is correct and complete. False means any reasoning, calculation, or final-answer error."
        )
        user_parts = []
        if problem:
            user_parts.append(f"Problem:\n{problem}")
        if ans:
            user_parts.append(f"Reference answer:\n{ans}")
        user_parts.append(f"Candidate solution:\n{sol}")
        user_parts.append("Is the candidate solution correct? Return only True or False.")
        user = "\n\n".join(user_parts)
        return formatter.chat(sys, user, no_think=judge_no_think)

    prompts = [prompt_for(row) for _, row in df.iterrows()]
    preds: List[Optional[bool]] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="baseline judge"):
        outs = llm.generate(prompts[start:start + batch_size], params)
        for out in outs:
            txt = out.outputs[0].text.strip()
            preds.append(parse_bool_like(txt))

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(pred.astype(bool) == y.astype(bool)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF model id or registry key, e.g. qwen3-8b")
    parser.add_argument("--input-csv", required=True, help="CSV with generated candidate solutions and gold correctness labels")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--score-mode", choices=["binary_ab", "punct_norm"], default="binary_ab")
    parser.add_argument("--qk-text-mode", choices=["solution_only", "verifier_prompt"], default="verifier_prompt")
    parser.add_argument("--binary-key-position", choices=["option_line_end", "option_letter", "option_value"], default="option_line_end", help="For binary_ab, choose which A/B token supplies the K vector. option_line_end is closest to the MCQA notebook.")
    parser.add_argument("--include-reference", action="store_true", help="Include reference answer in verifier prompt/QK text if answer column exists")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--calib-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="float16", choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32", "auto"])
    parser.add_argument("--device-map", default="auto", help="Transformers device_map. Use empty string for default single-device loading.")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--no-stratify", action="store_true")
    parser.add_argument("--raw-punct-norm", action="store_true", help="Do not length/head-dim normalize punct_norm scores")

    parser.add_argument("--problem-col", default=None)
    parser.add_argument("--solution-col", default=None)
    parser.add_argument("--answer-col", default=None)
    parser.add_argument("--gold-col", default=None)
    parser.add_argument("--baseline-col", default=None)

    parser.add_argument("--run-baseline-judge", action="store_true")
    parser.add_argument("--baseline-model", default=None, help="HF/vLLM model id or registry key. Defaults to --model")
    parser.add_argument("--baseline-max-tokens", type=int, default=16)
    parser.add_argument("--baseline-temperature", type=float, default=0.0)
    parser.add_argument("--baseline-tp", type=int, default=1)
    parser.add_argument("--baseline-batch-size", type=int, default=16)
    parser.add_argument("--judge-no-think", action=argparse.BooleanOptionalAction, default=True, help="Append /no_think to vLLM baseline judge prompts when --run-baseline-judge is used")
    parser.add_argument("--baseline-unparseable-as-false", action=argparse.BooleanOptionalAction, default=True, help="Count non-boolean baseline outputs as False instead of omitting baseline accuracy")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    problem_col = args.problem_col or auto_column(df, ["problem", "question", "prompt"], required=False, role="problem/question")
    solution_col = args.solution_col or auto_column(df, ["llm_solution", "solution", "response", "completion"], required=True, role="solution")
    answer_col = args.answer_col or auto_column(df, ["answer", "expected_answer", "gold_answer", "reference_answer", "target"], required=False, role="answer")
    gold_col = args.gold_col or auto_column(df, ["gold_correct", "correct", "is_correct", "answer_correct", "target_correct"], required=True, role="gold correctness")
    baseline_col = args.baseline_col or auto_column(df, ["baseline_pred", "is_llm_correct", "llm_decision", "judge_correct", "baseline_correct"], required=False, role="baseline")

    # Drop rows that cannot be used.
    y_parsed = df[gold_col].map(parse_bool_like)
    keep = y_parsed.notna() & df[solution_col].notna()
    if keep.sum() < len(df):
        print(f"Dropping {len(df) - int(keep.sum())} rows with missing/unparseable labels or solutions")
    df = df.loc[keep].reset_index(drop=True)
    y = y_parsed.loc[keep].astype(bool).to_numpy()

    baseline: Optional[np.ndarray] = None
    if args.run_baseline_judge:
        baseline_model = resolve_model_id(args.baseline_model or args.model)
        preds = run_vllm_baseline_judge(
            df=df,
            model_id=baseline_model,
            problem_col=problem_col,
            solution_col=solution_col,
            answer_col=answer_col,
            include_reference=args.include_reference,
            max_tokens=args.baseline_max_tokens,
            temperature=args.baseline_temperature,
            tensor_parallel_size=args.baseline_tp,
            batch_size=args.baseline_batch_size,
            judge_no_think=args.judge_no_think,
        )
        if args.baseline_unparseable_as_false:
            df["baseline_pred_fixed"] = [False if x is None else bool(x) for x in preds]
            df["baseline_parse_failed"] = [x is None for x in preds]
        else:
            df["baseline_pred_fixed"] = preds
        baseline_col = "baseline_pred_fixed"
        df.to_csv(out_dir / "input_with_fixed_baseline.csv", index=False)

    if baseline_col is not None and baseline_col in df.columns:
        b = df[baseline_col].map(parse_bool_like).to_numpy()
        valid_b = np.array([x is not None for x in b], dtype=bool)
        if valid_b.all():
            baseline = np.array([bool(x) for x in b], dtype=bool)
        elif args.baseline_unparseable_as_false:
            print(f"Baseline column {baseline_col!r} has {np.sum(~valid_b)} unparseable rows; counting them as False.")
            baseline = np.array([False if x is None else bool(x) for x in b], dtype=bool)
        else:
            print(f"Baseline column {baseline_col!r} has {np.sum(~valid_b)} unparseable rows; baseline accuracy will be omitted.")

    calib_idx, eval_idx = split_calib_eval_indices(y, args.calib_size, args.seed, stratify=not args.no_stratify)
    print(f"Rows: {len(df)} | calibration: {len(calib_idx)} | eval: {len(eval_idx)}")
    if baseline is not None:
        print(f"Baseline calibration accuracy: {accuracy(baseline[calib_idx], y[calib_idx]):.4f}")
        print(f"Baseline eval accuracy:        {accuracy(baseline[eval_idx], y[eval_idx]):.4f}")

    model_id = resolve_model_id(args.model)
    print(f"Loading transformer model for QK extraction: {model_id}")
    tokenizer, model = load_transformer_model(
        model_id,
        dtype=args.dtype,
        device_map=args.device_map if args.device_map else None,
        attn_implementation=args.attn_implementation,
    )
    extractor = QKActivationExtractor(model)
    print(
        f"Model heads: layers={extractor.n_layers}, q_heads={extractor.n_heads}, "
        f"kv_heads={extractor.n_kv_heads}, head_dim={extractor.head_dim}, q_per_k={extractor.queries_per_key}"
    )

    normalize = not args.raw_punct_norm
    calib_scores = extract_feature_tensor(
        df, tokenizer, extractor, calib_idx, args.score_mode, args.qk_text_mode,
        problem_col, solution_col, answer_col, args.include_reference, args.max_length, normalize, args.binary_key_position
    )
    if args.score_mode == "binary_ab":
        result = calibrate_binary_ab(calib_scores, y[calib_idx], model_id, args.qk_text_mode, baseline[calib_idx] if baseline is not None else None, args.binary_key_position)
    else:
        result = calibrate_punct_norm(calib_scores, y[calib_idx], model_id, args.qk_text_mode, baseline[calib_idx] if baseline is not None else None)

    print("Selected QK judge:")
    print(json.dumps(asdict(result), indent=2))

    head_table = calibration_head_table(calib_scores, y[calib_idx], args.score_mode)
    head_table.to_csv(out_dir / "calib_head_scores.csv", index=False)
    print("Top calibrated heads:")
    print(head_table.head(10).to_string(index=False))

    eval_scores = extract_feature_tensor(
        df, tokenizer, extractor, eval_idx, args.score_mode, args.qk_text_mode,
        problem_col, solution_col, answer_col, args.include_reference, args.max_length, normalize, args.binary_key_position
    )
    eval_pred = predict_from_result(eval_scores, result)
    result.eval_acc = accuracy(eval_pred, y[eval_idx])
    result.eval_size = int(len(eval_idx))
    if baseline is not None:
        result.eval_baseline_acc = accuracy(baseline[eval_idx], y[eval_idx])

    # Also write per-row predictions for the eval split.
    pred_col = f"qk_pred_{args.score_mode}"
    split_col = "qk_split"
    df[pred_col] = np.nan
    df.loc[eval_idx, pred_col] = eval_pred.astype(bool)
    df.loc[calib_idx, split_col] = "calib"
    df.loc[eval_idx, split_col] = "eval"

    # For calibration split, store in-sample predictions too for diagnostics.
    calib_pred = predict_from_result(calib_scores, result)
    df.loc[calib_idx, pred_col] = calib_pred.astype(bool)

    # Save arrays and metadata.
    with open(out_dir / "qk_calibration_result.json", "w") as f:
        json.dump(asdict(result), f, indent=2)
    df.to_csv(out_dir / "qk_predictions.csv", index=False)
    np.save(out_dir / "calib_indices.npy", calib_idx)
    np.save(out_dir / "eval_indices.npy", eval_idx)
    np.save(out_dir / "calib_scores.npy", calib_scores)
    np.save(out_dir / "eval_scores.npy", eval_scores)

    print("Final:")
    print(f"  QK calibration acc: {result.calib_acc:.4f}")
    print(f"  QK eval acc:        {result.eval_acc:.4f}")
    if result.eval_baseline_acc is not None:
        delta = result.eval_acc - result.eval_baseline_acc
        print(f"  Baseline eval acc:  {result.eval_baseline_acc:.4f}")
        print(f"  QK - baseline:      {delta:+.4f}")
    print(f"Saved to: {out_dir}")

    extractor.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
