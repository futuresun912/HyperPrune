# HyperPrune

Reference implementation of

> **Learning Semi-Structured Sparsity for LLMs via Shared and Context-Aware Hypernetwork**
> Lu Sun, Jun Sakuma. *ICLR 2026.*
> [OpenReview](https://openreview.net/forum?id=lqjQs2lVNm)

HyperPrune trains a small shared hypernetwork that learns the **2:4
semi-structured sparsity pattern** for every linear projection in a
LLaMA-family transformer. The hypernetwork sees one group of four
weights at a time, conditions on layer / component context, and outputs
a probability distribution over the C(4, 2) = 6 valid 2:4 masks. A
sparse-prior bias (Wanda or SparseGPT) anchors the early stages of
training; a layer-wise reconstruction objective then refines the masks
end-to-end with cascaded inputs from the partially-pruned upstream
layers.

> **Note.** This repository ships a *demo* of the training and
> evaluation pipeline. The provided configs illustrate how to run the
> method end-to-end on LLaMA-2-7B/13B/70B and LLaMA-3-8B, but they are
> not pinned to the exact hyperparameters, calibration seeds, or
> hardware used in the paper, and so will not reproduce the paper's
> tables verbatim.

## Quick start

```bash
# 1. Set up the environment.
conda env create -f environment.yml
conda activate hyperprune
# Or:  pip install -r requirements.txt

# 2. Run the 7B recipe.  Trains the hypernet, applies the final 2:4
#    masks, and saves the pruned model under outputs/llama2_7b.
python prune.py --config configs/llama2_7b.yaml

# 3. Evaluate WikiText-2 perplexity (layer-wise, fits any single GPU).
python eval_ppl.py --model_path outputs/llama2_7b \
                   --base_model NousResearch/Llama-2-7b-hf \
                   --label hp_llama2_7b

# 4. (Optional) Zero-shot LM-evaluation-harness benchmarks.
python eval_lm_harness.py --model_path outputs/llama2_7b \
                          --base_model NousResearch/Llama-2-7b-hf \
                          --batch_size 8
```

## Repository layout

```
hyperprune/
├── prune.py                 # main pruning entry point
├── eval_ppl.py              # WikiText-2 PPL evaluation
├── eval_lm_harness.py       # LM-evaluation-harness wrapper
├── configs/
│   ├── llama2_7b.yaml       # ┐
│   ├── llama2_13b.yaml      # │ per-model recipes
│   ├── llama2_70b.yaml      # │
│   ├── llama3_8b.yaml       # ┘
│   └── variants/            # one-axis-at-a-time examples (see below)
├── models/
│   ├── hypernet.py          # MLP / 1-D CNN / 2-D CNN hypernet variants
│   ├── sparse_layers.py     # 2:4 group reshape + mask helpers
│   └── sparse_prior.py      # Wanda / SparseGPT prior logit bias
├── data/
│   └── calibration.py       # WikiText-2 / C4 calibration loaders
├── utils/
│   └── layer_wrapper.py     # per-layer offload + capture utilities
├── vendor/
│   └── sparsegpt.py         # vendored SparseGPT (Apache 2.0)
├── environment.yml
├── requirements.txt
├── LICENSE
├── CITATION.bib
└── README.md
```

## Design summary

HyperPrune has three stages, mapped to the paper sections in parentheses.

* **Phase A — sparse-prior propagation (§ 3).** Per layer, compute a
  one-shot 2:4 mask using either Wanda (`prior_source: wanda`) or
  SparseGPT (`prior_source: sparsegpt`). The mask is applied to that
  layer and inputs are propagated forward to the next layer so all
  later phases see realistic *cascaded* inputs. When
  `use_weight_compensation: true`, OBS-style compensation is also
  computed and used during the cascade.

* **Phase B — supervised hypernet pretrain (§ 4.2).** The hypernet is
  trained for `sup_steps` updates to imitate the prior mask via
  cross-entropy over the 6 mask patterns. This warm-starts the
  hypernet so Phase C's reconstruction loss has a good initial point.

* **Phase C — cascade reconstruction fine-tune (§ 4.3).** For each
  layer in turn the hypernet's masks are applied via Gumbel-Softmax;
  the reconstruction MSE between the pruned and dense projections is
  back-propagated through the hypernet. A `wanda_residual_alpha`
  one-hot logit bias keeps the masks anchored to the prior.

The final hard masks are applied in place; the resulting model is
saved as a regular `safetensors` checkpoint that can be loaded with
plain `transformers.AutoModelForCausalLM.from_pretrained(...)`.

## Variants

The per-model configs fix every knob to a single setting. The
`configs/variants/` directory contains minimal examples that isolate
each individual axis:

| Axis | Files |
|---|---|
| Hypernet architecture | `hypernet_mlp.yaml`, `hypernet_cnn1d.yaml`, `hypernet_cnn2d.yaml` |
| Sparse prior          | `prior_wanda.yaml`, `prior_sparsegpt_with_comp.yaml`, `prior_sparsegpt_no_comp.yaml` |
| Row selection         | `rows_first.yaml`, `rows_random.yaml` |
| Dense-layer skipping  | `dense_skip.yaml` |

Axes can be composed freely; a typical experimental config picks one
option from each row above and inherits the rest from the 7B recipe.

### Hypernet architectures (`hypernet.type`)

* `mlp` — small MLP applied to each weight group independently.
* `cnn` — 1-D CNN over the `groups_per_row` axis; captures intra-row
  correlations.
* `cnn2d` — 2-D CNN over the `[num_rows, groups_per_row]` grid;
  captures both intra-row and intra-head correlations.

### Sparse prior (`prior_source`)

* `wanda` — Wanda's `|w| · ||x||` magnitude criterion. Cheapest.
* `sparsegpt` — SparseGPT's OBS-style mask selection.

When `prior_source: sparsegpt`, several independent compensation flags
are available:

* `compensated_propagation` — propagate cascade inputs through the
  layer's *compensated* weights instead of the raw pruned weights.
* `use_weight_compensation` — write OBS-compensated weights to the
  saved model (Phase A pre-computed compensation).
* `train_on_compensated` — use the compensated dense output as the FT
  reconstruction target.
* `fresh_obs_compensation` — re-run OBS compensation with the
  hypernet's *final* hard masks after Phase C, so the saved weights
  reflect the hypernet's choices rather than the prior's.

The `prior_sparsegpt_with_comp.yaml` and
`prior_sparsegpt_no_comp.yaml` examples cover the two productive
settings.

### Row selection (`fixed_rows_count`, `fixed_rows_pos`)

The hypernet only needs to operate on a subset of each component's
output rows; the remaining rows reuse the prior mask.

* `first` / `last` — contiguous slice; the hypernet's training and
  deployment regions match exactly.
* `random` — fresh random slice each step; the hypernet must
  generalize to all rows at deployment time.

### Dense-layer skipping (`dense_layers_list`)

Listed layer indices stay dense (no pruning); HyperPrune only operates
on the rest. Front-loading the dense layers (e.g. the first
transformer block) tends to help the most, since errors in early
layers compound through the cascade.

## SparseGPT bundling

`vendor/sparsegpt.py` is a verbatim copy of the SparseGPT pruning
algorithm (Frantar & Alistarh, 2023), distributed under Apache 2.0 via
the [Wanda repository](https://github.com/locuslab/wanda). We bundle
it so HyperPrune can be installed and run with a single `pip install`.

If you already have the Wanda or SparseGPT repository cloned, set the
environment variable `WANDA_PATH` to its root and the import in
`prune.py` will pick up your copy instead:

```bash
export WANDA_PATH=/path/to/wanda
python prune.py --config configs/llama2_7b.yaml
```

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{sun2026learning,
  title     = {Learning Semi-Structured Sparsity for {LLM}s via Shared and Context-Aware Hypernetwork},
  author    = {Sun, Lu and Sakuma, Jun},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=lqjQs2lVNm}
}
```

## License

MIT, see [`LICENSE`](LICENSE). The vendored `vendor/sparsegpt.py`
remains under its original Apache 2.0 license.

## Acknowledgements

* The [Wanda](https://github.com/locuslab/wanda) and
  [SparseGPT](https://github.com/IST-DASLab/sparsegpt) authors for
  their open-source pruning baselines.
* The HuggingFace `transformers` team for the LLaMA model loading
  infrastructure used by `eval_ppl.py`.
* The [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
  for the zero-shot evaluation suite used by `eval_lm_harness.py`.
