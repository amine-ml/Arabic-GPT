"""Plot the losses saved in log.csv during training.

    python plot.py runs/<run>             train and validation loss of a run -> runs/<run>/loss.png
    python plot.py runs/<run1> runs/<run2> ...
                                          same for each run, plus their validation losses together
                                          -> runs/comparison.png, and a table of the best ones

train.py also updates loss.png by itself at every evaluation.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                # no display needed, works over SSH
import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"


def read_log(run_dir):
    """Return (steps, train losses, validation losses)"""
    with open(Path(run_dir) / "log.csv", newline="") as f:
        rows = [(int(r["step"]), float(r["train_loss"]), float(r["val_loss"])) for r in csv.DictReader(f)]
    if not rows:
        raise SystemExit(f"{run_dir}/log.csv has no evaluation yet")
    return tuple(zip(*rows))


def new_axes(title):
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=13, pad=12)
    ax.set_xlabel("training step", color=MUTED)
    ax.set_ylabel("cross-entropy loss per character", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_losses(run_dir):
    """Train and validation loss, with the selected checkpoint (lowest validation loss) marked"""
    steps, train, val = read_log(run_dir)
    best = min(range(len(val)), key=val.__getitem__)
    fig, ax = new_axes(f"Selected checkpoint: step {steps[best]}, validation loss {val[best]:.3f}")
    ax.axvline(steps[best], color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.plot(steps, train, color=COLORS[0], linewidth=2, marker="o", markersize=4, label="train")
    ax.plot(steps, val, color=COLORS[1], linewidth=2, marker="o", markersize=4, label="validation")
    ax.plot(steps[best], val[best], "o", color=COLORS[1], markersize=10, markeredgecolor=SURFACE,
            markeredgewidth=2, zorder=5, label="lowest validation loss", linestyle="none")
    ax.legend(frameon=False, labelcolor=INK)
    path = Path(run_dir) / "loss.png"
    save(fig, path)
    return path


def short_names(runs):
    """Keep only the parts of the folder names that differ between the runs"""
    parts = [r.name.split("_") for r in runs]
    if len({len(p) for p in parts}) > 1:
        return [r.name for r in runs]
    keep = [i for i in range(len(parts[0])) if len({p[i] for p in parts}) > 1]
    return [" ".join(p[i] for i in keep) or r.name for p, r in zip(parts, runs)]


def compare(runs, path):
    """Validation loss of several runs, to choose the hyperparameters"""
    results = []
    fig, ax = new_axes("Validation loss of each run (dot: best checkpoint)")
    for run, name, color in zip(runs, short_names(runs), COLORS):
        steps, train, val = read_log(run)
        best = min(range(len(val)), key=val.__getitem__)
        results.append((val[best], train[best], steps[best], name, run))
        ax.plot(steps, val, color=color, linewidth=2, label=name)
        ax.plot(steps[best], val[best], "o", color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    save(fig, path)

    # losses are only comparable on the same validation set
    sets = set()
    for run in runs:
        config = run / "config.json"
        if config.exists():
            c = json.loads(config.read_text(encoding="utf-8"))
            sets.add((Path(c["data"]).name, c["split"], c["val_fraction"]))
    if len(sets) > 1:
        print("warning: these runs do not share the same dataset and split, their losses are not comparable\n")
    print(f"{'best val':>8}  {'train':>6}  {'step':>6}  run")
    for v, t, s, name, _ in sorted(results, key=lambda r: r[0]):
        print(f"{v:8.4f}  {t:6.4f}  {s:6d}  {name}")


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="run folders")
    p.add_argument("--out", type=Path, default=Path("runs/comparison.png"), help="comparison figure")
    args = p.parse_args()
    runs = [r for r in args.runs if (r / "log.csv").exists()]
    if not runs:
        raise SystemExit("no log.csv found in these folders")
    for r in runs:
        print("saved", plot_losses(r))
    if len(runs) > len(COLORS):
        raise SystemExit(f"compare at most {len(COLORS)} runs at a time")
    if len(runs) > 1:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        compare(runs, args.out)
        print("\nsaved", args.out)


if __name__ == "__main__":
    main()
