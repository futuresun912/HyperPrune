import torch
import torch.nn as nn
from typing import Dict, Optional


def get_llama_linears(layer: nn.Module) -> Dict[str, nn.Linear]:
    """
    Return all linear projections in a LlamaDecoderLayer.
    Maps to paper component set C = {q, k, v, o, gate, up, down}.
    """
    return {
        "q": layer.self_attn.q_proj,
        "k": layer.self_attn.k_proj,
        "v": layer.self_attn.v_proj,
        "o": layer.self_attn.o_proj,
        "gate": layer.mlp.gate_proj,
        "up": layer.mlp.up_proj,
        "down": layer.mlp.down_proj,
    }


COMP_MAP = {"q": 0, "k": 1, "v": 2, "o": 3, "gate": 4, "up": 5, "down": 6}


def prepare_calibration_input(model, dataloader, device, nsamples=128):
    """
    Capture the hidden states entering the first Transformer layer.

    Memory-efficient: only moves embed_tokens and layer[0] to GPU (not
    the full model).  The Catcher at layer[0] stops execution before any
    other layer is touched, so they can stay on CPU.

    Returns (inps, layer_kwargs).
    """
    layers = model.model.layers

    inps = []
    layer_kwargs = {}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps.append(inp.cpu())
            layer_kwargs.update(kwargs)
            raise ValueError("stop")

    layers[0] = Catcher(layers[0])

    # Only move the embedding + first-layer wrapper to GPU.
    # The model.model.embed_tokens produces hidden states that enter
    # layer[0] (our Catcher). No other layers need GPU memory.
    model.model.embed_tokens.to(device)
    if hasattr(model.model, 'rotary_emb'):
        model.model.rotary_emb.to(device)
    layers[0].to(device)

    for batch in dataloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass
        if len(inps) >= nsamples:
            break

    layers[0] = layers[0].module

    # Move everything back to CPU
    model.model.embed_tokens.cpu()
    if hasattr(model.model, 'rotary_emb'):
        model.model.rotary_emb.cpu()
    layers[0].cpu()
    torch.cuda.empty_cache()

    inps = torch.cat(inps, dim=0)[:nsamples]
    return inps, layer_kwargs


def eval_ppl_layerwise(model, testenc, seqlen, device, bs=1):
    """
    Evaluate WikiText-2 perplexity using layer-by-layer GPU offloading.

    Only one decoder layer is on GPU at a time.  This keeps peak GPU
    memory at ~0.4 GB per layer for LLaMA-2-7B, regardless of model size.

    Uses a Catcher on the first sample to capture layer kwargs (including
    position_embeddings), then reuses them for all samples at the same
    sequence length.
    """
    testenc = testenc.input_ids
    nsamples = testenc.numel() // seqlen
    print(f"Evaluating PPL on {nsamples} samples (seqlen={seqlen}), layer-wise")

    layers = model.model.layers
    num_layers = len(layers)

    # Capture the kwargs that the model's own forward pass produces
    # for layers (position_embeddings, etc.) by running one sample through
    # the embedding + first layer (via Catcher).
    layer_kwargs = {}

    class EvalCatcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            layer_kwargs.update(kwargs)
            raise ValueError("stop")

    first_input = testenc[:, :seqlen].to(device).reshape(1, seqlen)
    layers[0] = EvalCatcher(layers[0])
    model.model.embed_tokens.to(device)
    if hasattr(model.model, 'rotary_emb'):
        model.model.rotary_emb.to(device)
    try:
        with torch.no_grad():
            model(first_input)
    except ValueError:
        pass
    layers[0] = layers[0].module
    model.model.embed_tokens.cpu()
    if hasattr(model.model, 'rotary_emb'):
        model.model.rotary_emb.cpu()
    torch.cuda.empty_cache()

    # Clean up kwargs for reuse
    layer_kwargs.pop("past_key_values", None)
    layer_kwargs["use_cache"] = False
    for k, v in layer_kwargs.items():
        if isinstance(v, torch.Tensor):
            layer_kwargs[k] = v.detach()
        elif isinstance(v, tuple):
            layer_kwargs[k] = tuple(
                t.detach() if isinstance(t, torch.Tensor) else t for t in v
            )

    # Move only the small shared modules to GPU for embedding + head
    model.model.embed_tokens.to(device)
    if hasattr(model.model, 'norm'):
        model.model.norm.to(device)
    model.lm_head.to(device)

    nlls = []

    for i in range(0, nsamples, bs):
        j = min(i + bs, nsamples)
        inputs = testenc[:, (i * seqlen):(j * seqlen)].to(device)
        inputs = inputs.reshape(j - i, seqlen)

        with torch.no_grad():
            hidden = model.model.embed_tokens(inputs)

        # Forward through layers one at a time
        for layer_idx in range(num_layers):
            layer = layers[layer_idx].to(device)
            with torch.no_grad():
                hidden = layer(hidden, **layer_kwargs)[0]
                # Some transformers versions drop the batch dim for bs=1
                if hidden.dim() == 2:
                    hidden = hidden.unsqueeze(0)
            layers[layer_idx] = layer.cpu()
            torch.cuda.empty_cache()

        # Final norm + lm_head
        with torch.no_grad():
            hidden = model.model.norm(hidden)
            lm_logits = model.lm_head(hidden)

        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        neg_log_likelihood = loss.float() * seqlen * (j - i)
        nlls.append(neg_log_likelihood)

        if i % 50 == 0:
            print(f"  sample {i}/{nsamples}")

    model.model.embed_tokens.cpu()
    if hasattr(model.model, 'norm'):
        model.model.norm.cpu()
    model.lm_head.cpu()
    torch.cuda.empty_cache()

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))
    return ppl.item()


def find_layers(module, layers=[nn.Linear], name=''):
    """Recursively find all Linear layers in a module."""
    if type(module) in layers:
        return {name: module}
    res = {}
    for n, m in module.named_children():
        res.update(find_layers(m, layers, name=(name + '.' + n if name != '' else n)))
    return res


def check_sparsity(model):
    """Report per-layer and overall sparsity of model weights."""
    layers = model.model.layers
    total_zeros = 0
    total_params = 0
    for i in range(len(layers)):
        subset = find_layers(layers[i])
        layer_zeros = 0
        layer_params = 0
        for name in subset:
            W = subset[name].weight.data
            layer_zeros += (W == 0).sum().item()
            layer_params += W.numel()
        print(f"layer {i} sparsity {layer_zeros/layer_params:.4f}")
        total_zeros += layer_zeros
        total_params += layer_params
    print(f"overall sparsity {total_zeros/total_params:.4f}")
    return total_zeros / total_params


def kwargs_to_device(kwargs, dev):
    """Move every tensor in a layer-kwargs dict to ``dev``.

    Handles plain tensors and tuples of tensors (the latter shows up for
    rotary position embeddings on recent transformers versions).
    """
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(dev)
        elif isinstance(v, tuple):
            out[k] = tuple(t.to(dev) if isinstance(t, torch.Tensor) else t for t in v)
        else:
            out[k] = v
    return out


def collect_component_inputs(layer, inp_sample, layer_kwargs, device):
    """Run one dense forward through a decoder layer and capture the input
    fed into each linear projection (q, k, v, o, gate, up, down).

    Returns ``(comp_inputs, dense_out)`` where ``comp_inputs`` is a dict
    keyed by short component names.  Each projection sees a different
    input distribution (e.g. ``down_proj`` consumes the gated FFN
    intermediate activation, not the layer's hidden state), so the
    cascade reconstruction loss is computed per-component using the
    correct input for each.
    """
    comp_inputs = {}
    handles = []
    linears = get_llama_linears(layer)
    for name, proj in linears.items():
        def make_hook(n):
            def hook(module, args):
                comp_inputs[n] = args[0].detach()
            return hook
        handles.append(proj.register_forward_pre_hook(make_hook(name)))

    with torch.no_grad():
        dense_out = layer(inp_sample, **kwargs_to_device(layer_kwargs, device))[0]

    for h in handles:
        h.remove()
    return comp_inputs, dense_out
