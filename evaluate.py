import argparse
import sacrebleu
import torch
from tqdm import tqdm
from dataset import heldout
from utils import device_for_run, open_model, DEFAULT_MODEL, generate


def metrics(predictions, refs):
    return dict(bleu=sacrebleu.corpus_bleu(predictions, [refs]).score,
                chrf=sacrebleu.corpus_chrf(predictions, [refs]).score)


@torch.inference_mode()
def evaluate(model, rows, pairs, toks, device, beam=1, batch_size=8, output=None):
    model.eval()
    predictions = [""]*len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(pairs[i][0]))
    # Limit simultaneous beams and long decoder prefixes on a 4 GB GPU.
    with tqdm(total=len(rows), desc="Translating") as progress:
        while order:
            size = 1 if len(pairs[order[-1]][0]) > 126 else min(batch_size, max(1, 8//beam))
            group = order[-size:]
            del order[-size:]
            texts = generate(model, [pairs[i][0] for i in group], toks, device, beam)
            for i, text in zip(group, texts):
                predictions[i] = text
            progress.update(len(group))
    for (src, ref), pred in zip(rows[:3], predictions):
        print(f"EN {src}\nHI {ref}\nMT {pred}")
    if output:
        import json
        from pathlib import Path
        Path(output).write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf8")
    return metrics(predictions, [row[1] for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_MODEL)
    parser.add_argument("--output", help="Save hypotheses in split order as JSON")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--beam-size", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    device = device_for_run()
    model, toks = open_model(args.checkpoint, device)
    print(evaluate(model, *heldout(args.split, toks), toks, device, args.beam_size, output=args.output))
