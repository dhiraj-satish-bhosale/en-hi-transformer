import os
from pathlib import Path
import sys

import torch
from torch import nn
from model import build_transformer, MultiHeadAttentionBlock
from config import POSITIONS
from dataset import specials

DEFAULT_MODEL = Path(__file__).resolve().parent/"weights"/"iitb-en-hi.pt"


def open_model(path, device):
    from tokenizers import Tokenizer
    from dataset import load_data
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "tokenizers" in state:
        toks = tuple(Tokenizer.from_str(s) for s in state["tokenizers"])
    else:
        meta, toks = load_data()
        if state["fingerprint"] != meta["fingerprint"]:
            raise ValueError("Checkpoint and prepared dataset/tokenizers differ.")
    model = make_model(state["config"], toks, device)
    model.load_state_dict(state["model"])
    return model.eval(), toks


def device_for_run():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf8")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device), torch.cuda.get_device_properties(device).total_memory/2**30, "GiB")
    else:
        print("Using CPU. CUDA unavailable.")
    return device


def make_model(cfg, toks, device):
    model = build_transformer(*(t.get_vocab_size() for t in toks), POSITIONS, POSITIONS,
                              **{k: cfg[k] for k in ("d_model", "N", "h", "d_ff", "dropout")})
    for layer in model.modules():
        if isinstance(layer, MultiHeadAttentionBlock):
            layer.manual_attention = cfg["manual_attention"]
    return model.to(device)


def atomic_save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def read_state(path, meta):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["fingerprint"] != meta["fingerprint"]:
        raise ValueError("Checkpoint and prepared dataset/tokenizers differ.")
    return state


def load_model(path, meta, toks, device):
    state = read_state(path, meta)
    model = make_model(state["config"], toks, device)
    model.load_state_dict(state["model"])
    return model.eval()


def batch_loss(model, batch, device, pad, smoothing, amp):
    src, dec, src_mask, mask, labels = (t.to(device, non_blocking=True) for t in batch)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        memory = model.encode(src, src_mask)
        hidden = model.decode(memory, src_mask, dec, mask)
        logits = model.project(hidden)
        return nn.functional.cross_entropy(logits.flatten(0, 1), labels.reshape(-1),
                                           ignore_index=pad, label_smoothing=smoothing, reduction="sum")


@torch.inference_mode()
def generate(model, sources, toks, device, beam=1, alpha=0.6):
    if beam < 1:
        raise ValueError("Beam size must be positive")
    sp, ss, se = specials(toks[0])
    tp, ts, te = specials(toks[1])
    src = nn.utils.rnn.pad_sequence([torch.tensor([ss, *x, se]) for x in sources], True, sp).to(device)
    if src.size(1) > POSITIONS:
        raise ValueError("Input too long. Split into shorter sentences.")
    mask = (src != sp)[:, None, None, :]
    memory = model.encode(src, mask).repeat_interleave(beam, dim=0)
    mask = mask.repeat_interleave(beam, dim=0)
    n = len(sources)
    ids = torch.full((n*beam, 1), ts, device=device, dtype=torch.long)
    scores = torch.full((n, beam), -torch.inf, device=device)
    scores[:, 0] = 0
    done = torch.zeros_like(scores, dtype=torch.bool)
    lengths = torch.zeros_like(scores)
    limit = min(POSITIONS, max(64, 3*src.size(1)+16))
    causal = torch.ones(limit, limit, dtype=torch.bool, device=device).tril()
    offset = torch.arange(n, device=device)[:, None]*beam
    for step in range(1, limit+1):
        hidden = model.decode(memory, mask, ids, causal[:step, :step])
        logits = model.project(hidden[:, -1]).float()
        logits[:, [tp, ts, toks[1].token_to_id("[UNK]")]] = -torch.inf
        probs = logits.log_softmax(-1).view(n, beam, -1)
        probs.masked_fill_(done.unsqueeze(-1), -torch.inf)
        probs[:, :, te].masked_fill_(done, 0)
        raw = scores[:, :, None] + probs
        next_lengths = lengths + (~done).float()
        ranked = raw / ((5+next_lengths[:, :, None])/6).pow(alpha)
        chosen = ranked.flatten(1).topk(beam, dim=1).indices
        scores = raw.flatten(1).gather(1, chosen)
        parent, token = chosen // probs.size(-1), chosen % probs.size(-1)
        lengths = next_lengths.gather(1, parent)
        done = done.gather(1, parent) | (token == te)
        ids = torch.cat((ids[(offset+parent).flatten()], token.reshape(-1, 1)), 1)
        if done.all():
            break
    return [toks[1].decode(seq, skip_special_tokens=True).strip() for seq in ids[::beam].tolist()]
