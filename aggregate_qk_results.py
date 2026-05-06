#!/usr/bin/env python3
"""Aggregate calibrated-QK experiment outputs into CSV and LaTeX tables.

Example:
  python aggregate_qk_results.py \
    --results-root results/qk_verification \
    --out-csv results/qk_verification/summary.csv \
    --out-tex results/qk_verification/summary.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

KNOWN_DATASETS = ["math500", "hle-mcqa", "hle"]

DISPLAY_MODEL = {
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Distill-LLaMA-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": "DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": "DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "DeepSeek-R1-Distill-Qwen-14B",
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "Qwen/Qwen3-14B": "Qwen3-14B",
}


def infer_dataset(path: Path) -> Optional[str]:
    name = path.parent.name.lower()
    for ds in KNOWN_DATASETS:
        if ds in name:
            return ds
    return None


def load_rows(results_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for jf in sorted(results_root.rglob("qk_calibration_result.json")):
        with open(jf) as f:
            r = json.load(f)
        model_id = r.get("model_id", "")
        qk_eval = r.get("eval_acc")
        base_eval = r.get("eval_baseline_acc")
        delta = None if qk_eval is None or base_eval is None else qk_eval - base_eval
        rows.append({
            "run_dir": str(jf.parent),
            "dataset": infer_dataset(jf) or "unknown",
            "model_id": model_id,
            "model": DISPLAY_MODEL.get(model_id, model_id),
            "score_mode": r.get("score_mode"),
            "binary_key_position": r.get("binary_key_position"),
            "layer": r.get("layer"),
            "head": r.get("head"),
            "invert": r.get("invert"),
            "threshold": r.get("threshold"),
            "direction": r.get("direction"),
            "calib_acc": r.get("calib_acc"),
            "baseline_calib_acc": r.get("calib_baseline_acc"),
            "qk_eval_acc": qk_eval,
            "baseline_eval_acc": base_eval,
            "delta": delta,
            "calib_size": r.get("calib_size"),
            "eval_size": r.get("eval_size"),
        })
    return rows


def pct(x: Any) -> str:
    if x is None or pd.isna(x):
        return "--"
    return f"{100 * float(x):.1f}\\%"


def make_latex(df: pd.DataFrame) -> str:
    if df.empty:
        return "% No results found."
    ordered = df.sort_values(["dataset", "model"])
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Dataset & Model & Baseline & QK & $\Delta$ & Layer & Head & Calib \\",
        r"\midrule",
    ]
    for _, row in ordered.iterrows():
        delta = row["delta"]
        delta_s = "--" if pd.isna(delta) else f"{100 * float(delta):+.1f}\\%"
        lines.append(
            f"{row['dataset']} & {row['model']} & {pct(row['baseline_eval_acc'])} & "
            f"{pct(row['qk_eval_acc'])} & {delta_s} & {int(row['layer'])} & {int(row['head'])} & {pct(row['calib_acc'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-tex", default=None)
    args = parser.parse_args()

    root = Path(args.results_root)
    df = pd.DataFrame(load_rows(root))
    if df.empty:
        print(f"No qk_calibration_result.json files found under {root}")
        return

    print(df[["dataset", "model", "score_mode", "layer", "head", "calib_acc", "qk_eval_acc", "baseline_eval_acc", "delta"]].to_string(index=False))

    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Saved CSV: {out}")
    if args.out_tex:
        out = Path(args.out_tex)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(make_latex(df))
        print(f"Saved LaTeX: {out}")


if __name__ == "__main__":
    main()
