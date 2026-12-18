"""Prepare a versioned, disk-backed IITB cache. No model is created here."""
import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "2")
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, Regex, models, normalizers, pre_tokenizers, trainers, decoders
from tqdm import tqdm

from config import DATA, DATASET, MAX_LEN, VOCAB, SPECIAL, REVISION


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def pair(row):
    t = row["translation"]
    return clean(t["en"]), clean(t["hi"])


def digest(text):
    return hashlib.blake2b(text.encode(), digest_size=16).digest()


def reason(src, tgt):
    if not src or not tgt:
        return "empty"
    if src == tgt or "\ufffd" in src + tgt or any(t in src+tgt for t in SPECIAL):
        return "malformed"
    if not any("a" <= c <= "z" for c in src.lower()) or not any("\u0900" <= c <= "\u097f" for c in tgt):
        return "script"
    a, b = len(src.split()), len(tgt.split())
    if max(a, b) > 5 * min(a, b) + 5:
        return "length_ratio"
    if max(len(src), len(tgt)) > 2048:
        return "oversize"
    return None


def filter_pairs(rows, held_out, path):
    counts = Counter()
    seen = set()
    with path.open("w", encoding="utf8") as out:
        for row in tqdm(rows, desc="Cleaning"):
            src, tgt = pair(row)
            why = reason(src, tgt)
            if why:
                counts[why] += 1
                continue
            if src.casefold() in held_out:
                counts["overlap"] += 1
                continue
            line = src + "\t" + tgt + "\n"
            key = digest(line)
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            out.write(line)
    return counts


def make_tokenizer(sentences):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFC()
    # Keep Devanagari vowel signs attached to their base during pre-tokenization.
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r" ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+"), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, min_frequency=2, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(sentences, trainer)
    return tok


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield line.rstrip("\n").split("\t")


def encode_cache(path, root, toks, counts):
    from itertools import islice
    it = lines(path)
    offset = 0
    with (root/"ids.bin").open("wb") as data, (root/"index.bin").open("wb") as index:
        while batch := list(islice(it, 1024)):
            src, tgt = (tok.encode_batch(list(texts)) for tok, texts in zip(toks, zip(*batch)))
            records, ids = [], []
            for a, b in zip(src, tgt):
                x, y = a.ids, b.ids
                if len(x)+2 > MAX_LEN or len(y)+1 > MAX_LEN:
                    counts["too_long"] += 1
                    continue
                records.append((offset, len(x), len(y)))
                ids.extend(x)
                ids.extend(y)
                offset += len(x)+len(y)
            np.asarray(records, dtype="<u8").tofile(index)
            np.asarray(ids, dtype="<u2").tofile(data)
            counts["kept"] += len(records)
    if not counts["kept"]:
        raise ValueError("No training pairs survived preprocessing")


def prepare(ds, root):
    held_out = set()
    meta = dict(dataset=DATASET, max_len=MAX_LEN, vocab=VOCAB)
    for split in ("validation", "test"):
        pairs = [pair(row) for row in ds[split]]
        held_out.update(src.casefold() for src, _ in pairs)
        (root/f"{split}.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf8")
        meta[split] = len(pairs)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)/"clean.tsv"
        counts = filter_pairs(ds["train"], held_out, path)
        # Bound BPE trainer memory with a deterministic sample across domains.
        toks = []
        for i, lang in enumerate(("en", "hi")):
            print("Building BPE", lang)
            tok = make_tokenizer(row[i] for row in lines(path) if digest(row[0])[0] < 48)
            tok.save(str(root/f"{lang}.json"))
            toks.append(tok)
        encode_cache(path, root, toks, counts)
    meta["counts"] = dict(counts)
    sha = hashlib.sha256()
    for name in ("en.json", "hi.json", "validation.json", "test.json", "ids.bin", "index.bin"):
        with (root/name).open("rb") as stream:
            while block := stream.read(1024**2):
                sha.update(block)
    meta["fingerprint"] = sha.hexdigest()
    (root/"manifest.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--evaluation-only", action="store_true",
                        help="Prepare held-out text only, without fitting tokenizers")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = DATA/"manifest.json"
    if args.evaluation_only:
        for split in ("validation", "test"):
            target = DATA/f"{split}.json"
            if not target.exists():
                rows = load_dataset(DATASET, revision=REVISION, split=split)
                target.write_text(json.dumps([pair(r) for r in rows], ensure_ascii=False), encoding="utf8")
            print(target)
    elif manifest.exists() and not args.rebuild:
        print(manifest.read_text())
    else:
        ds = load_dataset(DATASET, revision=REVISION)
        manifest.unlink(missing_ok=True)
        prepare(ds, DATA)
