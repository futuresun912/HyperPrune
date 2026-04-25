# Reproducibility table

All numbers below are with c4 calibration (128 samples × 2048 tokens,
seed 42), evaluated on WikiText-2 (PPL) and the seven-task LM
Evaluation Harness suite (mean accuracy: BoolQ, RTE, HellaSwag,
WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA).

## Headline numbers

| Model | Config | Sparsity | PPL | Mean acc | Train (min) | Peak GPU |
|---|---|---|---|---|---|---|
| LLaMA-2-7B  | `configs/llama2_7b.yaml`  | 40.66 % | **8.77** | 0.5537 | 17.2 | 8.77 GB |
| LLaMA-2-13B | `configs/llama2_13b.yaml` | 45.00 % | **7.57** | 0.5987 | 30.8 | 12.04 GB |
| LLaMA-2-70B | `configs/llama2_70b.yaml` | 48.75 % | **5.28** |   —    | 359.2 | 39.41 GB |
| LLaMA-3-8B  | `configs/llama3_8b.yaml`  | 50.00 % | **16.28** | 0.5552 | 22.8 | 10.83 GB |

LLaMA-2-70B harness is omitted because the dense 70B model does not
fit on a single 80 GB GPU for inference.  Multi-GPU harness evaluation
is straightforward but is not wired up in this release; PPL evaluation
uses layer-wise CPU↔GPU offload and works on a single ≥ 16 GB card.

## Per-model baselines

For context, here are the standard one-shot baselines under the same
calibration (c4, 128 samples).

### LLaMA-2-7B

| Method | PPL | Mean acc |
|---|---|---|
| Dense                  |  5.47 | — |
| Magnitude              | 17.29 | — |
| Wanda 2:4              | 12.00 | 0.525 |
| SparseGPT 2:4          |  9.83 | 0.552 |
| **HyperPrune (this)**  |  **8.77** | **0.554** |

### LLaMA-2-13B

| Method | PPL | Mean acc |
|---|---|---|
| Dense                  |  4.88 | — |
| Wanda 2:4              |  9.03 | 0.580 |
| SparseGPT 2:4          |  8.01 | 0.580 |
| **HyperPrune (this)**  |  **7.57** | **0.599** |

### LLaMA-2-70B

| Method | PPL |
|---|---|
| Dense (paper estimate) |  3.32 |
| Wanda 2:4 (paper)      |  6.40 |
| SparseGPT 2:4 (paper)  |  5.50 |
| **HyperPrune (this)**  |  **5.28** |

### LLaMA-3-8B

| Method | PPL | Mean acc |
|---|---|---|
| Dense                  |  6.13 | — |
| Wanda 2:4              | 24.10 | 0.494 |
| SparseGPT 2:4          | 18.82 | 0.528 |
| **HyperPrune (this)**  | **16.28** | **0.555** |

## Hardware used in the paper

* Single NVIDIA RTX 5090 (32 GB) for 7B / 13B / 8B runs.
* Single NVIDIA RTX PRO 6000 Blackwell Max-Q (97 GB) for the 70B run.
* 502 GB host RAM (required for 70B; smaller models fit in 64 GB).
* PyTorch 2.11 + CUDA 13.0 + Python 3.13.

## Reproduction commands

```bash
# 7B headline run (≈ 17 min training + ≈ 12 min PPL eval).
python prune.py --config configs/llama2_7b.yaml
python eval_ppl.py --model_path outputs/llama2_7b \
                   --base_model NousResearch/Llama-2-7b-hf \
                   --label hp_llama2_7b
python eval_lm_harness.py --model_path outputs/llama2_7b \
                          --base_model NousResearch/Llama-2-7b-hf

# 13B headline run (≈ 31 min training + ≈ 22 min PPL eval).
python prune.py --config configs/llama2_13b.yaml
# … evals same as above.

# 70B headline run (≈ 6 h training; needs ≥ 320 GB host RAM and
# ~150 GB free in /tmp for the model download cache).
HF_HUB_CACHE=/tmp/hf_cache python prune.py --config configs/llama2_70b.yaml
python eval_ppl.py --model_path outputs/llama2_70b \
                   --base_model NousResearch/Llama-2-7b-hf \
                   --label hp_llama2_70b
```
