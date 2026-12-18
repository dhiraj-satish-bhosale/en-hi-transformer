"""Train the custom English-to-Hindi Transformer. No work runs on import."""
import argparse
from itertools import islice
import math
from pathlib import Path
import re
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import get_config
from dataset import BilingualDataset, Buckets, Collate, heldout, load_data
from evaluate import evaluate
from plot_metrics import report
from utils import atomic_save, batch_loss, device_for_run, make_model, generate, read_state


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    for name, default in get_config().items():
        kwargs = (dict(action=argparse.BooleanOptionalAction) if isinstance(default, bool)
                  else dict(type=type(default) if default is not None else int))
        parser.add_argument("--"+name.replace("_", "-"), **kwargs)
    args = vars(parser.parse_args())
    path = args.pop("resume")
    overrides = {k: v for k, v in args.items() if v is not None}
    return path, overrides


def configure(state, overrides):
    cfg = get_config()
    if state:
        cfg.update(state["config"])
        for k, v in overrides.items():
            if v != cfg[k] and k not in ("epochs", "workers", "patience"):
                raise ValueError(f"Cannot change {k} on resume. Use a fresh run name.")
    cfg.update(overrides)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["run_name"]):
        raise ValueError("Use letters, numbers, hyphens or underscores for the run name")
    for k, v in cfg.items():
        if type(v) is int and v < (0 if k in ("workers", "seed") else 1):
            raise ValueError(f"Invalid {k}")
    if cfg["d_model"] % 2 or cfg["d_model"] % cfg["h"]:
        raise ValueError("Use an even d_model divisible by the head count")
    if not (0 <= cfg["dropout"] < 1 and 0 <= cfg["smoothing"] < 1 and
            cfg["weight_decay"] >= 0 and cfg["clip"] > 0 and cfg["lr"] > 0):
        raise ValueError("Invalid optimizer or regularization settings")
    return cfg


def lr_factor(update, warmup):
    step = update+1
    return min(step/warmup, math.sqrt(warmup/step))


@torch.inference_mode()
def validate(model, pairs, collate, device, cfg):
    model.eval()
    loss = torch.zeros((), device=device)
    count = 0
    pad = collate.tgt[0]
    ordered = sorted(pairs, key=lambda p: max(map(len, p)))
    while ordered:
        size = 1 if max(map(len, ordered[-1])) > 126 else cfg["batch_size"]
        batch = collate(ordered[-size:])
        del ordered[-size:]
        count += (batch[-1] != pad).sum().item()
        loss += batch_loss(model, batch, device, pad, cfg["smoothing"], cfg["amp"])
    value = loss.item()/count
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite validation loss")
    return value


def restore(state, model, optimizer, scheduler, scaler, device):
    if not state:
        return dict(epoch=0, batch=0, step=0, history=[], best=float("inf"), best_bleu=-1.,
                    stale=0, interval_loss=0., interval_tokens=0)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["progress"]


def save(folder, names, model, optimizer, scheduler, scaler, cfg, meta, progress, device):
    state = dict(model=model.state_dict(), config=cfg, fingerprint=meta["fingerprint"],
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 scaler=scaler.state_dict(), progress=progress, rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None)
    for name in names:
        atomic_save(folder/f"{name}.pt", state)


def train(resume, overrides):
    device = device_for_run()
    meta, toks = load_data()
    state = read_state(resume, meta) if resume else None
    cfg = configure(state, overrides)
    cuda = device.type == "cuda"
    if state and cfg["amp"] and not cuda:
        raise RuntimeError("Resume this FP16 run on CUDA.")
    cfg["amp"] = cfg["amp"] and cuda
    run = cfg["run_name"]
    folder = Path("checkpoints")/run
    if not resume and any(folder.glob("*.pt")):
        raise SystemExit("Checkpoint exists. Use --resume or choose a different --run-name.")
    torch.manual_seed(cfg["seed"])
    dataset = BilingualDataset()
    rows, pairs = heldout("validation", toks)
    collate = Collate(toks)
    pad = collate.tgt[0]
    model = make_model(cfg, toks, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(.9, .98),
                                  eps=1e-9, weight_decay=cfg["weight_decay"], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: lr_factor(n, cfg["warmup"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"], init_scale=4096)
    p = restore(state, model, optimizer, scheduler, scaler, device)
    del state
    history = p["history"]
    print(cfg)
    print(f"{sum(t.numel() for t in model.parameters()):,} parameters | "
          f"effective batch {cfg['batch_size']*cfg['grad_accumulation']} | {folder}")
    if p["epoch"] >= cfg["epochs"] or p["stale"] >= cfg["patience"]:
        print("Epoch limit or early stopping reached. Increase --epochs or --patience to extend.")
        return
    if history:
        report(history, run)
    with SummaryWriter(str(Path("runs")/run), purge_step=p["step"]+1 if resume else None) as writer:
        for epoch in range(p["epoch"], cfg["epochs"]):
            sampler = Buckets(dataset, cfg, epoch, p["batch"])
            loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate,
                                pin_memory=cuda, num_workers=cfg["workers"],
                                generator=torch.Generator().manual_seed(cfg["seed"]+epoch))
            batches = iter(loader)
            model.train()
            start = time.perf_counter()
            speed_tokens = 0
            accumulated = torch.tensor(p["interval_loss"], device=device)
            last_val = f"{history[-1]['val_loss']:.4f}" if history else "pending"
            total = p["batch"]+len(sampler)
            with tqdm(total=total, initial=p["batch"], desc=f"Epoch {epoch+1}/{cfg['epochs']}") as bar:
                while group := list(islice(batches, cfg["grad_accumulation"])):
                    tokens = sum((batch[-1] != pad).sum().item() for batch in group)
                    optimizer.zero_grad(set_to_none=True)
                    group_loss = torch.zeros((), device=device)
                    for batch in group:
                        loss = batch_loss(model, batch, device, pad, cfg["smoothing"], cfg["amp"])
                        group_loss += loss.detach()
                        scaler.scale(loss/tokens).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"],
                                                         error_if_nonfinite=not cfg["amp"])
                    lr = optimizer.param_groups[0]["lr"]
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    p["batch"] += len(group)
                    bar.update(len(group))
                    end = p["batch"] == total
                    success = scaler.get_scale() >= scale
                    if success:
                        scheduler.step()
                        p["step"] += 1
                        accumulated += group_loss
                        p["interval_tokens"] += tokens
                        speed_tokens += tokens
                    elif not end:
                        bar.write("AMP skipped a non-finite update and reduced the scale")
                        continue
                    if not p["interval_tokens"]:
                        raise FloatingPointError("No finite update in this interval. Check AMP and data.")
                    step = p["step"]
                    check = end or step % cfg["validate_every"] == 0
                    sample = step % cfg["sample_every"] == 0 and not end
                    peak = torch.cuda.max_memory_allocated()/2**30 if cuda else 0.
                    if check or p["batch"] % 20 < len(group):
                        avg = accumulated.item()/p["interval_tokens"]
                        speed = speed_tokens/max(time.perf_counter()-start, 1e-6)
                        if check:
                            val = validate(model, pairs, collate, device, cfg)
                            last_val = f"{val:.4f}"
                        bar.set_postfix(step=step, train=f"{avg:.4f}", val=last_val,
                                        lr=f"{lr:.2g}", GiB=f"{peak:.2f}", tok_s=int(speed))
                    names = []
                    if check or sample:
                        model.eval()
                        if sample:
                            for (src, ref), pred in zip(rows, generate(model, [x for x, _ in pairs[:2]], toks, device)):
                                bar.write(f"EN {src}\nHI {ref}\nMT {pred}")
                    if check:
                        stopping = val >= p["best"] and p["stale"]+1 >= cfg["patience"]
                        scores = (evaluate(model, rows, pairs, toks, device, batch_size=cfg["batch_size"])
                                  if end or stopping else {})
                        row = dict(epoch=epoch+1, step=step, train_loss=avg, val_loss=val,
                                   lr=lr, grad_norm=norm.item() if success else None, gpu_gib=peak,
                                   tokens_per_second=speed, bleu=scores.get("bleu"), chrf=scores.get("chrf"))
                        history.append(row)
                        quality = f" | BLEU {scores['bleu']:.4f} | chrF {scores['chrf']:.2f}" if scores else ""
                        bar.write(f"Step {step} | train {avg:.4f} | val {val:.4f}{quality}")
                        if val < p["best"]:
                            p.update(best=val, stale=0)
                            names.append("best")
                        else:
                            p["stale"] += 1
                        if scores and scores["bleu"] > p["best_bleu"]:
                            p["best_bleu"] = scores["bleu"]
                            names.append("best_bleu")
                        accumulated.zero_()
                        p["interval_tokens"] = 0
                        for key, value in row.items():
                            if value is not None:
                                tag = "loss/"+key if key.endswith("_loss") else "metrics/"+key
                                writer.add_scalar(tag, value, step)
                        writer.flush()
                    if end:
                        p.update(epoch=epoch+1, batch=0)
                    stop = p["stale"] >= cfg["patience"]
                    if end or stop or step % cfg["save_every"] == 0 or names:
                        names.append("latest")
                        p["interval_loss"] = accumulated.item()
                        save(folder, names, model, optimizer, scheduler, scaler, cfg, meta, p, device)
                    if check:
                        report(history, run)
                    if stop:
                        bar.write("Early stopping. Use best.pt for the lowest validation loss.")
                        return
                    if check or sample:
                        model.train()
                        speed_tokens = 0
                        start = time.perf_counter()


if __name__ == "__main__":
    train(*arguments())
