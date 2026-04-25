# Calibration and evaluation data loading.
# Adapted from Wanda (lib/data.py) to match HyperPrune's needs.

import random
import numpy as np
import torch
from datasets import load_dataset


class TokenizerWrapper:
    """Wraps input_ids so eval code can access testenc.input_ids."""
    def __init__(self, input_ids):
        self.input_ids = input_ids


def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        trainloader.append((inp, inp.clone()))
    return trainloader, TokenizerWrapper(testenc.input_ids)


def get_c4(nsamples, seed, seqlen, tokenizer):
    traindata = load_dataset(
        'allenai/c4', 'en',
        split='train', streaming=True,
    )
    # Materialize enough samples for calibration (streaming avoids downloading all)
    traindata = list(traindata.take(max(nsamples * 10, 5000)))

    valdata = load_dataset(
        'allenai/c4', 'en',
        split='validation', streaming=True,
    )
    valdata = list(valdata.take(1100))

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        trainloader.append((inp, inp.clone()))

    valenc = tokenizer(' '.join(d['text'] for d in valdata), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    return trainloader, TokenizerWrapper(valenc)


def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    if 'c4' in name:
        return get_c4(nsamples, seed, seqlen, tokenizer)
    raise ValueError(f"Unknown dataset: {name}")
