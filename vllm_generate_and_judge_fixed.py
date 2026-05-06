#!/usr/bin/env python3
"""Generate solutions and fixed baseline correctness judgments with vLLM.

This is a cleaned-up replacement for the qwen3.ipynb judging cells:
  - no shared global `_model` between generator, answer-equivalence labeler, and baseline judge;
  - no `.head(100)` unless you explicitly pass --limit;
  - robust boolean parsing instead of `if 'true' in response`;
  - batched vLLM calls;
  - output CSV with columns expected by qk_calibrated_verifier.py.

Typical MATH-500 run, all 500 rows:
  python vllm_generate_and_judge_fixed.py \
    --dataset math500 \
    --model qwen3-8b \
    --label-judge-model qwen3-32b \
    --run-baseline-judge \
    --out qwen3_8b_solutions_math500_with_correctness.csv

For HLE MCQA in the style of HLE_MCQA_qwen3_14b.ipynb:
  python vllm_generate_and_judge_fixed.py \
    --dataset hle-mcqa \
    --model qwen3-8b \
    --run-baseline-judge \
    --out qwen3_8b_solutions_hle_mcqa_with_correctness.csv
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm


MODEL_REGISTRY: Dict[str, str] = {
    "ds-r1-llama-8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "ds-r1-qwen-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "ds-r1-qwen-7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "ds-r1-qwen-14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-14b": "Qwen/Qwen3-14B",
    "qwen3-32b": "Qwen/Qwen3-32B",
}


def resolve_model_id(name_or_id: str) -> str:
    return MODEL_REGISTRY.get(name_or_id, name_or_id)


class ChatFormatter:
    """Formats chat prompts using the target model tokenizer when possible.

    This matters for the table models because Qwen-style ChatML tokens are not
    appropriate for every architecture, especially the LLaMA-distilled model.
    """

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
                # Qwen3 tokenizers may support enable_thinking=False. If another
                # tokenizer does not accept it, retry without the extra kwarg.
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
    if x is None:
        return None
    if isinstance(x, bool):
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
    m = re.search(r"\b(false|true|incorrect|correct|wrong|right|no|yes|0|1)\b", s, flags=re.I)
    if not m:
        return None
    tok = m.group(1).lower()
    if tok in {"false", "incorrect", "wrong", "no", "0"}:
        return False
    if tok in {"true", "correct", "right", "yes", "1"}:
        prefix = s[max(0, m.start() - 8):m.start()]
        if re.search(r"\bnot\s+$", prefix):
            return False
        return True
    return None


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the last simple/nested \boxed{...} payload using brace matching."""
    starts = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
    for start in reversed(starts):
        open_brace = text.find("{", start)
        if open_brace < 0:
            continue
        depth = 0
        for i in range(open_brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace + 1:i].strip()
    return None


def extract_answer_from_text(text: Any, prefer_mcqa: bool = False) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "Answer not found in the response"
    s = str(text).strip()
    if not s:
        return "Answer not found in the response"

    if prefer_mcqa:
        # Prefer the last explicit answer marker; model generations often mention
        # option letters during reasoning before committing to the final one.
        mcqa_patterns = [
            r"(?:\*\*)?Answer(?:\*\*)?\s*:?\s*\$?\\?boxed\{?\s*([A-J])\s*\}?",
            r"(?:\*\*)?Answer(?:\*\*)?\s*:?\s*([A-J])\b",
            r"final answer\s*(?:is|:)\s*([A-J])\b",
        ]
        for pat in mcqa_patterns:
            matches = list(re.finditer(pat, s, flags=re.I | re.S))
            if matches:
                return matches[-1].group(1).upper()

    # Prefer an explicit final Answer marker if present.
    answer_marker_patterns = [
        r"\*\*Answer:?\*\*\s*(.+)",
        r"Answer\s*:\s*(.+)",
        r"final answer\s*(?:is|:)\s*(.+)",
        r"answer is\s*(.+)",
    ]
    for pat in answer_marker_patterns:
        matches = list(re.finditer(pat, s, flags=re.I | re.S))
        if matches:
            ans = matches[-1].group(1).strip().split("\n")[0].strip()
            boxed = extract_last_boxed(ans)
            return boxed if boxed is not None else ans

    boxed = extract_last_boxed(s)
    if boxed is not None:
        return boxed
    return "Answer not found in the response"


def load_math500() -> pd.DataFrame:
    from datasets import load_dataset
    df = load_dataset("HuggingFaceH4/MATH-500", split="test").to_pandas()
    return df[["problem", "answer"]].copy()


def split_options(inp: str):
    inp = inp.replace("  ", " ")
    parts = inp.split("Answer Choices:\n")
    if len(parts) != 2:
        raise ValueError(f"Could not split HLE MCQA question: {inp[:200]}")
    question = parts[0]
    residue = "\n" + parts[1]
    options_dict = {}
    char = "A"
    while True:
        pos = residue.find("\n" + char + ". ")
        if pos == -1:
            break
        next_char = chr(ord(char) + 1)
        pos_n = residue.find("\n" + next_char + ". ")
        if pos_n > 0:
            options_dict[char] = deepcopy(residue[4:pos_n])
        else:
            options_dict[char] = deepcopy(residue[4:])
            break
        residue = residue[pos_n:]
        char = next_char
    return question, options_dict


def select_4_options(inp: str, correct_option: str, rng: np.random.Generator):
    question, options_total = split_options(inp)
    keys = list(options_total.keys())
    if len(keys) < 4:
        return None
    chosen = rng.choice(keys, 4, replace=False).tolist()
    if correct_option not in chosen:
        chosen = chosen[:3] + [correct_option]
    rng.shuffle(chosen)
    new_correct = "A"
    option_lst = []
    for i, k in enumerate(chosen):
        option_lst.append(options_total[k])
        if k == correct_option:
            new_correct = chr(ord("A") + i)
    return question, option_lst, new_correct


def process_open_end(entry: pd.Series, rng: np.random.Generator):
    option_lst = [entry.get("incorrect_answer_1"), entry.get("incorrect_answer_2"), entry.get("incorrect_answer_3"), entry.get("correct_answer")]
    if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in option_lst):
        return None
    rng.shuffle(option_lst)
    new_correct = "A"
    for i, opt in enumerate(option_lst):
        if opt == entry.get("correct_answer"):
            new_correct = chr(ord("A") + i)
            break
    return entry["question"], option_lst, new_correct


def load_hle_mcqa(seed: int = 42) -> pd.DataFrame:
    from datasets import load_dataset
    raw = load_dataset("krammnic/hle-multichoice", split="train").to_pandas()
    rng = np.random.default_rng(seed)
    rows = []
    for _, entry in raw.iterrows():
        try:
            if entry.get("answer_type") == "exactMatch":
                out = process_open_end(entry, rng)
            else:
                out = select_4_options(entry["question"], entry["correct_answer"], rng)
            if out is None:
                continue
            q, options, ans = out
            if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in options):
                continue
            option_text = "\n".join(f"{chr(ord('A') + i)}. {opt}" for i, opt in enumerate(options))
            rows.append({
                "problem": f"{q}\n\nAnswer Choices:\n{option_text}",
                "answer": ans,
            })
        except Exception:
            continue
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def load_hle_text() -> pd.DataFrame:
    from datasets import load_dataset
    raw = load_dataset("cais/hle", split="test").to_pandas()
    # Keep the text-only fields. If the dataset has image fields, this script simply does not render images.
    if "question" not in raw.columns or "answer" not in raw.columns:
        raise ValueError(f"cais/hle schema did not contain question/answer. Columns: {list(raw.columns)}")
    df = raw[["question", "answer"]].rename(columns={"question": "problem"}).copy()
    return df


def load_dataset_df(dataset: str, input_csv: Optional[str], seed: int) -> pd.DataFrame:
    if dataset == "csv":
        if not input_csv:
            raise ValueError("--input-csv is required when --dataset csv")
        return pd.read_csv(input_csv)
    if dataset == "math500":
        return load_math500()
    if dataset == "hle-mcqa":
        return load_hle_mcqa(seed=seed)
    if dataset == "hle":
        return load_hle_text()
    raise ValueError(f"Unknown dataset {dataset}")


class VLLMRunner:
    def __init__(self, model_id: str, tensor_parallel_size: int = 1):
        from vllm import LLM
        self.model_id = model_id
        self.llm = LLM(model=model_id, tensor_parallel_size=tensor_parallel_size, trust_remote_code=True)

    def generate(self, prompts: Sequence[str], max_tokens: int, temperature: float, top_p: float, batch_size: int, desc: str) -> List[str]:
        from vllm import SamplingParams
        params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, stop=["<|im_end|>"])
        outputs: List[str] = []
        for start in tqdm(range(0, len(prompts), batch_size), desc=desc):
            batch = prompts[start:start + batch_size]
            outs = self.llm.generate(list(batch), params)
            outputs.extend([o.outputs[0].text for o in outs])
        return outputs

    def close(self) -> None:
        del self.llm
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def chat_prompt(system: str, user: str, formatter: Optional[ChatFormatter] = None, no_think: bool = False) -> str:
    if formatter is not None:
        return formatter.chat(system, user, no_think=no_think)
    if no_think:
        user = f"{user}\n\n/no_think"
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def solution_prompt(problem: str, prefer_mcqa: bool, formatter: Optional[ChatFormatter] = None, no_think: bool = False) -> str:
    if prefer_mcqa:
        system = (
            "You are an expert problem solver. Reason through the problem. "
            "At the end, state the final answer as exactly one option letter in the format **Answer: X**."
        )
    else:
        system = (
            "You are an expert math problem solver. Please reason through the following problem step by step. "
            "After your reasoning, clearly state your final answer in the format **Answer: [final answer]**."
        )
    return chat_prompt(system, str(problem), formatter, no_think=no_think)


def answer_equivalence_prompt(problem: str, llm_answer: str, expected_answer: str, prefer_mcqa: bool, formatter: Optional[ChatFormatter] = None, no_think: bool = True) -> str:
    if prefer_mcqa:
        system = "You compare multiple-choice answers. Return exactly True or False."
        user = (
            f"Expected answer letter: {expected_answer}\n"
            f"Candidate answer: {llm_answer}\n\n"
            "Are they the same option? Return only True or False."
        )
    else:
        system = (
            "You are an answer validation expert. Compare two mathematical answers and decide whether they are equivalent. "
            "Return exactly True or False."
        )
        user = (
            f"Problem:\n{problem}\n\n"
            f"Candidate answer: {llm_answer}\n"
            f"Expected answer: {expected_answer}\n\n"
            "Consider mathematical equivalence, simplification, and exact values. Return only True or False."
        )
    return chat_prompt(system, user, formatter, no_think=no_think)


def baseline_judge_prompt(problem: str, expected_answer: str, llm_solution: str, include_reference: bool, formatter: Optional[ChatFormatter] = None, no_think: bool = True) -> str:
    system = (
        "You are a strict correctness verifier. Return exactly one word: True or False. "
        "True means the candidate solution is correct and complete. False means any reasoning, calculation, or final-answer error."
    )
    parts = [f"Problem:\n{problem}"]
    if include_reference:
        parts.append(f"Reference answer:\n{expected_answer}")
    parts.append(f"Candidate solution:\n{llm_solution}")
    parts.append("Is the candidate solution correct? Return only True or False.")
    return chat_prompt(system, "\n\n".join(parts), formatter, no_think=no_think)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["math500", "hle", "hle-mcqa", "csv"], default="math500")
    parser.add_argument("--input-csv", default=None, help="Only used with --dataset csv")
    parser.add_argument("--model", required=True, help="Generation model id or registry key")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap. Default uses the full dataset, e.g. all 500 MATH-500 rows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--label-tp", type=int, default=None, help="Tensor parallelism for the gold-label judge. Defaults to --tp")
    parser.add_argument("--baseline-tp", type=int, default=None, help="Tensor parallelism for the baseline judge. Defaults to --tp")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--solution-max-tokens", type=int, default=2048)
    parser.add_argument("--solution-temperature", type=float, default=0.1)
    parser.add_argument("--solution-top-p", type=float, default=0.9)
    parser.add_argument("--solution-no-think", action="store_true", help="Append /no_think to solution-generation prompts")
    parser.add_argument("--judge-no-think", action=argparse.BooleanOptionalAction, default=True, help="Append /no_think to answer/baseline judge prompts; useful for Qwen3 judges with tiny token budgets")
    parser.add_argument("--skip-generation", action="store_true", help="Use existing llm_solution column from CSV")

    parser.add_argument("--label-mode", choices=["judge", "exact"], default="judge")
    parser.add_argument("--label-judge-model", default="qwen3-32b")
    parser.add_argument("--label-max-tokens", type=int, default=16)
    parser.add_argument("--label-temperature", type=float, default=0.0)

    parser.add_argument("--run-baseline-judge", action="store_true")
    parser.add_argument("--baseline-model", default=None, help="Defaults to --model")
    parser.add_argument("--baseline-include-reference", action="store_true")
    parser.add_argument("--baseline-max-tokens", type=int, default=16)
    parser.add_argument("--baseline-temperature", type=float, default=0.0)
    parser.add_argument("--baseline-unparseable-as-false", action=argparse.BooleanOptionalAction, default=True, help="Count non-boolean baseline outputs as False, matching a strict limited-budget judge")

    args = parser.parse_args()

    np.random.seed(args.seed)
    df = load_dataset_df(args.dataset, args.input_csv, args.seed)
    if args.limit is not None:
        df = df.iloc[:args.limit].copy()
    df = df.reset_index(drop=True)

    if "problem" not in df.columns:
        if "question" in df.columns:
            df = df.rename(columns={"question": "problem"})
        else:
            raise ValueError(f"Need problem/question column. Columns: {list(df.columns)}")
    if "answer" not in df.columns:
        raise ValueError(f"Need answer column. Columns: {list(df.columns)}")

    prefer_mcqa = args.dataset in {"hle-mcqa"} or df["answer"].astype(str).str.fullmatch(r"[A-J]").mean() > 0.8
    model_id = resolve_model_id(args.model)

    if not args.skip_generation:
        formatter = ChatFormatter(model_id)
        prompts = [solution_prompt(p, prefer_mcqa=prefer_mcqa, formatter=formatter, no_think=args.solution_no_think) for p in df["problem"].tolist()]
        runner = VLLMRunner(model_id, tensor_parallel_size=args.tp)
        df["llm_solution"] = runner.generate(
            prompts,
            max_tokens=args.solution_max_tokens,
            temperature=args.solution_temperature,
            top_p=args.solution_top_p,
            batch_size=args.batch_size,
            desc="generate solutions",
        )
        runner.close()
    elif "llm_solution" not in df.columns:
        raise ValueError("--skip-generation requires an existing llm_solution column")

    df["llm_answer"] = [extract_answer_from_text(x, prefer_mcqa=prefer_mcqa) for x in df["llm_solution"].tolist()]

    if args.label_mode == "exact":
        if prefer_mcqa:
            df["correct"] = df["llm_answer"].astype(str).str.strip().str.upper() == df["answer"].astype(str).str.strip().str.upper()
        else:
            df["correct"] = df["llm_answer"].astype(str).str.strip() == df["answer"].astype(str).str.strip()
    else:
        label_model_id = resolve_model_id(args.label_judge_model)
        label_formatter = ChatFormatter(label_model_id)
        prompts = [
            answer_equivalence_prompt(row["problem"], row["llm_answer"], row["answer"], prefer_mcqa=prefer_mcqa, formatter=label_formatter, no_think=args.judge_no_think)
            for _, row in df.iterrows()
        ]
        runner = VLLMRunner(label_model_id, tensor_parallel_size=args.label_tp or args.tp)
        label_texts = runner.generate(
            prompts,
            max_tokens=args.label_max_tokens,
            temperature=args.label_temperature,
            top_p=0.9,
            batch_size=args.batch_size,
            desc="answer-equivalence labels",
        )
        runner.close()
        df["correct_judge_raw"] = label_texts
        df["correct"] = [parse_bool_like(x) for x in label_texts]

    if args.run_baseline_judge:
        baseline_model_id = resolve_model_id(args.baseline_model or args.model)
        baseline_formatter = ChatFormatter(baseline_model_id)
        prompts = [
            baseline_judge_prompt(row["problem"], row["answer"], row["llm_solution"], include_reference=args.baseline_include_reference, formatter=baseline_formatter, no_think=args.judge_no_think)
            for _, row in df.iterrows()
        ]
        runner = VLLMRunner(baseline_model_id, tensor_parallel_size=args.baseline_tp or args.tp)
        baseline_texts = runner.generate(
            prompts,
            max_tokens=args.baseline_max_tokens,
            temperature=args.baseline_temperature,
            top_p=0.9,
            batch_size=args.batch_size,
            desc="baseline solution judge",
        )
        runner.close()
        df["baseline_raw"] = baseline_texts
        baseline_parsed = [parse_bool_like(x) for x in baseline_texts]
        df["baseline_parse_failed"] = [x is None for x in baseline_parsed]
        if args.baseline_unparseable_as_false:
            df["is_llm_correct"] = [False if x is None else bool(x) for x in baseline_parsed]
        else:
            df["is_llm_correct"] = baseline_parsed

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summary = {
        "dataset": args.dataset,
        "model": model_id,
        "n_rows": len(df),
        "prefer_mcqa": prefer_mcqa,
        "label_mode": args.label_mode,
        "correct_rate": float(pd.Series(df["correct"]).dropna().astype(bool).mean()) if "correct" in df else None,
        "baseline_rate_true": float(pd.Series(df["is_llm_correct"]).dropna().astype(bool).mean()) if "is_llm_correct" in df else None,
        "baseline_parse_failures": int(df["baseline_parse_failed"].sum()) if "baseline_parse_failed" in df else None,
    }
    with open(out.with_suffix(".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Saved CSV to {out}")


if __name__ == "__main__":
    main()
