"""Score saved greedy hypotheses and report English source-length slices."""
import argparse
import json
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF


def score(rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError("Expected one translation per test sentence")
    bleu, chrf = BLEU(), CHRF()
    result = {}
    for key, low, high in [("all", 0, float("inf")), ("1-10", 1, 10),
                           ("11-20", 11, 20), ("21-30", 21, 30), ("31+", 31, float("inf"))]:
        hyp, refs = zip(*[(pred, ref) for (src, ref), pred in zip(rows, predictions)
                          if low <= len(src.split()) <= high])
        result[key] = dict(count=len(hyp), bleu=bleu.corpus_score(hyp, [refs]).score,
                           chrf=chrf.corpus_score(hyp, [refs]).score)
    result["signatures"] = dict(bleu=str(bleu.get_signature()), chrf=str(chrf.get_signature()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--test", type=Path, default=Path("data/iitb_en_hi/test.json"))
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.test.read_text(encoding="utf8")),
                           json.loads(args.predictions.read_text(encoding="utf8"))), indent=2))
