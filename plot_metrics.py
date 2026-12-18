import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = [
    ("loss", "Token loss", ("train_loss", "val_loss")),
    ("bleu", "Validation BLEU", ("bleu",)),
    ("chrf", "Validation chrF", ("chrf",)),
    ("learning_rate", "Learning rate", ("lr",)),
    ("gradient_norm", "Gradient norm before clipping", ("grad_norm",)),
    ("gpu_memory", "Peak allocated GPU memory (GiB)", ("gpu_gib",)),
]


def draw(ax, title, keys, history):
    for key, color in zip(keys, ("#1768ac", "#d05028")):
        xy = [(int(row["step"]), float(row[key])) for row in history if row.get(key) not in ("", None)]
        if xy:
            ax.plot(*zip(*xy), label=key.replace("_", " "), color=color, marker=".", markersize=4)
    if len(keys) > 1:
        ax.legend(frameon=False)
    if not ax.lines:
        ax.text(.5, .5, "Available at epoch end", ha="center", transform=ax.transAxes)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Optimizer update")
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)


def plots(history, folder):
    folder.mkdir(parents=True, exist_ok=True)
    dashboard, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for ax, (name, title, keys) in zip(axes.flat, PANELS):
        draw(ax, title, keys, history)
        fig, single = plt.subplots(figsize=(7, 4), layout="constrained")
        draw(single, title, keys, history)
        fig.savefig(folder/f"{name}_curve.png")
        plt.close(fig)
    dashboard.savefig(folder/"training_dashboard.png")
    plt.close(dashboard)


def report(history, run):
    folder = Path("logs")/run
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder/"history.tmp"
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(folder/"training_history.csv")
    plots(history, Path("plots")/run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="iitb_en_hi")
    args = parser.parse_args()
    with (Path("logs")/args.run_name/"training_history.csv").open() as stream:
        plots(list(csv.DictReader(stream)), Path("plots")/args.run_name)
