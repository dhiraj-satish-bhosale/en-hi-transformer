"""Run python results/figures.py to redraw the figures from the archived CSV."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).parent
with (root/"training_history.csv").open() as stream:
    rows = [{k: float(v) for k, v in row.items() if v} for row in csv.DictReader(stream)]
blue, red, ink = "#126486", "#bf4b22", "#142a3d"
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#bdcbd2", "ytick.major.size": 0})


def panel(ax, title):
    ax.set_title(title, loc="left", pad=14, weight="bold")
    ax.grid(axis="y", color="#e1e8ec")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k" if x else "0"))
    ax.set_xlabel("Optimizer updates", labelpad=8)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
for ax, start, title in zip(axes, [0, 150000], ["Token loss across the run", "Last 48,000 updates"]):
    panel(ax, title)
    for key, label, color in [("train_loss", "Training", blue), ("val_loss", "Validation", red)]:
        xy = [(r["step"], r[key]) for r in rows if r["step"] >= start]
        ax.plot(*zip(*xy), lw=1.8, color=color, label=label)
    ax.legend(frameon=False, loc="upper right" if not start else "center left", ncol=2)
    ax.locator_params(axis="x", nbins=5)
best = min(rows, key=lambda r: r["val_loss"])
axes[1].scatter(best["step"], best["val_loss"], color=red, zorder=3)
axes[1].annotate(f'Minimum {best["val_loss"]:.4f}', (best["step"], best["val_loss"]),
                 xytext=(-105, -20), textcoords="offset points", color=red,
                 arrowprops={"arrowstyle": "->", "color": red})
fig.savefig(root/"loss.png", dpi=155)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
for ax, key, title, color in zip(axes, ["bleu", "chrf"], ["Validation BLEU", "Validation chrF"], [blue, red]):
    panel(ax, title)
    xy = [(r["step"], r[key]) for r in rows if key in r]
    ax.plot(*zip(*xy), lw=2, color=color, marker="o", markersize=5)
    ax.locator_params(axis="x", nbins=5)
    ax.margins(y=.18)
    x, y = max(xy, key=lambda pair: pair[1])
    ax.annotate(f"{y:.2f}", (x, y), xytext=(-20, 10), textcoords="offset points", color=color)
fig.savefig(root/"quality.png", dpi=155)
