"""Zero-shot eval on EleutherAI LM Evaluation Harness tasks.

Runs BoolQ, RTE, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA.
Reports per-task accuracy and mean.
"""
import argparse
import json
import os
import sys
import time

import torch
import lm_eval
from lm_eval.models.huggingface import HFLM

TASKS = ["boolq", "rte", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True,
                   help="Path to saved HF model dir (pruned or otherwise)")
    p.add_argument("--base_model", type=str, default="NousResearch/Llama-2-7b-hf",
                   help="Base model name (for tokenizer if needed)")
    p.add_argument("--label", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None,
                   help="Limit examples per task (for smoke testing)")
    args = p.parse_args()

    label = args.label or os.path.basename(args.model_path.rstrip("/"))
    t0 = time.time()

    print(f"[lm_harness:{label}] Loading model from {args.model_path}")
    lm = HFLM(pretrained=args.model_path, tokenizer=args.base_model,
              batch_size=args.batch_size, dtype="float16")

    print(f"[lm_harness:{label}] Running {len(TASKS)} tasks: {', '.join(TASKS)}")
    results = lm_eval.simple_evaluate(model=lm, tasks=TASKS)

    # Extract primary metric per task (acc for most, acc_norm where applicable)
    metrics = {}
    primary_map = {
        "boolq": "acc,none",
        "rte": "acc,none",
        "hellaswag": "acc_norm,none",
        "winogrande": "acc,none",
        "arc_easy": "acc_norm,none",
        "arc_challenge": "acc_norm,none",
        "openbookqa": "acc_norm,none",
    }
    rows = []
    for t in TASKS:
        task_res = results["results"].get(t, {})
        key = primary_map[t]
        val = task_res.get(key)
        if val is None:
            # Fallback to any acc-like metric
            for k in task_res:
                if k.startswith("acc"):
                    val = task_res[k]
                    break
        metrics[t] = val
        rows.append(f"  {t:16s} = {val:.4f}" if val is not None else f"  {t:16s} = N/A")

    vals = [v for v in metrics.values() if v is not None]
    mean_acc = sum(vals) / len(vals) if vals else None

    elapsed = time.time() - t0
    print(f"[lm_harness:{label}] RESULTS (elapsed {elapsed:.0f}s)")
    for r in rows:
        print(r)
    print(f"  {'MEAN':16s} = {mean_acc:.4f}")

    # Save JSON
    out = {
        "label": label,
        "model_path": args.model_path,
        "tasks": TASKS,
        "metrics": metrics,
        "mean": mean_acc,
        "elapsed_s": elapsed,
    }
    out_dir = os.path.dirname(args.model_path.rstrip("/")) if os.path.isdir(args.model_path) else "."
    out_path = os.path.join(args.model_path if os.path.isdir(args.model_path) else out_dir,
                              "lm_harness.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
