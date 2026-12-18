"""Disk-backed token pairs and deterministic length-bucketed batches."""
import json
import math
from functools import lru_cache

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tokenizers import Tokenizer

from config import DATA, MAX_LEN, POSITIONS, VOCAB, SPECIAL


def load_data(root=DATA):
    manifest = root/"manifest.json"
    if not manifest.exists():
        raise SystemExit("Run python preprocess.py first.")
    meta = json.loads(manifest.read_text())
    if meta["max_len"] != MAX_LEN or meta["vocab"] != VOCAB:
        raise ValueError("Cache settings changed. Rebuild with preprocess.py --rebuild")
    toks = tuple(Tokenizer.from_file(str(root/f"{lang}.json")) for lang in ("en", "hi"))
    return meta, toks


class BilingualDataset(Dataset):
    def __init__(self, root=DATA):
        self.root = root
        self.index = self.ids = None
        self.open()

    def open(self):
        self.index = np.memmap(self.root/"index.bin", dtype="<u8", mode="r").reshape(-1, 3)
        self.ids = np.memmap(self.root/"ids.bin", dtype="<u2", mode="r")

    def __getstate__(self):
        return dict(root=self.root, index=None, ids=None)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        if self.ids is None:
            self.open()
        start, a, b = map(int, self.index[idx])
        return self.ids[start:start+a].tolist(), self.ids[start+a:start+a+b].tolist()


class Buckets:
    def __init__(self, dataset, cfg, epoch, skip=0):
        n = len(dataset)
        limit = cfg["max_train_samples"]
        seed = cfg["seed"]
        indices = np.arange(n, dtype=np.int32)
        if limit and limit < n:
            indices = np.random.default_rng(seed).choice(indices, limit, replace=False)
        rng = np.random.default_rng(seed + epoch + 1)
        rng.shuffle(indices)
        self.size = cfg["batch_size"]
        window = 64 * self.size
        lengths = dataset.index[:, 1:].max(axis=1)
        for start in range(0, len(indices), window):
            group = indices[start:start+window]
            group[:] = group[np.argsort(lengths[group])]
        self.indices = indices
        self.order = rng.permutation(math.ceil(len(indices)/self.size))[skip:]

    def __len__(self):
        return len(self.order)

    def __iter__(self):
        for i in self.order:
            yield self.indices[i*self.size:(i+1)*self.size].tolist()


@lru_cache(maxsize=32)
def causal_mask(size):
    return torch.ones(size, size, dtype=torch.bool).tril()


def specials(tok):
    return tuple(tok.token_to_id(s) for s in SPECIAL[1:])


class Collate:
    def __init__(self, toks):
        self.src, self.tgt = map(specials, toks)

    def __call__(self, pairs):
        sp, ss, se = self.src
        tp, ts, te = self.tgt
        src = pad_sequence([torch.tensor([ss, *x, se]) for x, _ in pairs], True, sp)
        tgt = pad_sequence([torch.tensor([ts, *y, te]) for _, y in pairs], True, tp)
        dec = tgt[:, :-1]
        labels = tgt[:, 1:]
        mask = (dec != tp)[:, None, None, :] & causal_mask(dec.size(1))
        return src, dec, (src != sp)[:, None, None, :], mask, labels


def heldout(split, toks, root=DATA):
    rows = json.loads((root/f"{split}.json").read_text(encoding="utf8"))
    pairs = [(toks[0].encode(x).ids, toks[1].encode(y).ids) for x, y in rows]
    longest = max(max(len(x)+2, len(y)+1) for x, y in pairs)
    if longest > POSITIONS:
        raise ValueError(f"{split} needs {longest} positions. Increase POSITIONS before training.")
    print(f"{split} coverage: {len(rows)}/{len(rows)} pairs, longest {longest} tokens")
    return rows, pairs
