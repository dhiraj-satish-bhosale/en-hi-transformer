"""Paired sentence bootstrap for two ordered validation hypothesis files."""
import argparse
import json
from pathlib import Path

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(rows, earlier, later, seed=42, n=2000):
    if len(rows) != len(earlier) or len(rows) != len(later) or not rows:
        raise ValueError("Provide two nonempty prediction lists in validation split order")
    refs = [row[1] for row in rows]
    result = dict(sentences=len(rows), changed=sum(a != b for a, b in zip(earlier, later)),
                  seed=seed, resamples=n, sacrebleu=sacrebleu.__version__)
    # Each row selects the same sentence indices for the two checkpoints.
    draws = np.random.default_rng(seed).integers(0, len(rows), (n, len(rows)))
    for name, metric in (("bleu", BLEU()), ("chrf", CHRF())):
        scores, replicates = [], []
        for outputs in (earlier, later):
            scores.append(metric.corpus_score(outputs, [refs]).score)
            # SacreBLEU 2.6.0 sufficient statistics let us recompute corpus scores
            # for each resample without tokenizing the same sentences 2,000 times.
            stats = np.array(metric._extract_corpus_statistics(outputs, [refs]))
            score = metric._compute_score_from_stats
            if not np.isclose(score(stats.sum(axis=0).tolist()).score, scores[-1]):
                raise RuntimeError("Inconsistent SacreBLEU aggregation")
            replicates.append(np.array([score(stats[i].sum(axis=0).tolist()).score for i in draws]))
        delta = replicates[1] - replicates[0]
        result[name] = dict(earlier=scores[0], later=scores[1], change=scores[1]-scores[0],
                            percentile_95=np.quantile(delta, [0.025, 0.975]).tolist(),
                            signature=str(metric.get_signature()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument("--validation", type=Path, default=Path("data/iitb_en_hi/validation.json"))
    args = parser.parse_args()
    print(json.dumps(compare(*map(read_json, (args.validation, args.earlier, args.later))), indent=2))
