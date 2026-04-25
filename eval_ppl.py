"""
Evaluate WikiText-2 perplexity on a saved (pruned) model or the dense base
model.  Uses layer-wise GPU offload so even 70B fits on a single 24-40 GB
card during evaluation.

Usage:
    python eval_ppl.py --model_path outputs/llama2_7b_pruned --label hp_7b
    python eval_ppl.py --dense  # evaluate the dense base model from --base_model
"""
import os, sys, argparse, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.calibration import get_loaders
from utils.layer_wrapper import check_sparsity, eval_ppl_layerwise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default=None,
                   help="Path to saved HF model dir (pruned or otherwise)")
    p.add_argument("--dense", action="store_true",
                   help="Evaluate the dense base model instead")
    p.add_argument("--base_model", type=str, default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--label", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda")
    label = args.label or (args.model_path or "dense")

    t0 = time.time()
    if args.dense or args.model_path is None:
        print(f"[eval_ppl:{label}] Loading dense base model: {args.base_model}")
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.float16, low_cpu_mem_usage=True)
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    else:
        print(f"[eval_ppl:{label}] Loading saved model: {args.model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.float16, low_cpu_mem_usage=True)
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    model.seqlen = model.config.max_position_embeddings
    model.eval()

    # Sparsity check (skip if dense)
    if not args.dense and args.model_path is not None:
        print(f"[eval_ppl:{label}] Sparsity check:")
        check_sparsity(model)

    # Load WikiText-2 test
    _, testenc = get_loaders("wikitext2", nsamples=0, seed=0,
                              seqlen=args.seqlen, tokenizer=tokenizer)

    print(f"[eval_ppl:{label}] Running layer-wise PPL evaluation")
    torch.cuda.reset_peak_memory_stats()
    ppl_t0 = time.time()
    ppl = eval_ppl_layerwise(model, testenc, args.seqlen, device)
    ppl_time = time.time() - ppl_t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    print(f"\n[eval_ppl:{label}] RESULT")
    print(f"  WikiText-2 PPL : {ppl:.4f}")
    print(f"  Eval time      : {ppl_time:.1f} s")
    print(f"  Peak GPU mem   : {peak_gb:.2f} GB")
    print(f"  Total wall time: {(time.time()-t0):.1f} s")

    # Write result next to model for aggregation
    if args.model_path:
        with open(os.path.join(args.model_path, "ppl_result.json"), "w") as f:
            json.dump({"label": label, "ppl": ppl, "eval_time_s": ppl_time,
                       "peak_gpu_gb": peak_gb}, f, indent=2)


if __name__ == "__main__":
    main()
