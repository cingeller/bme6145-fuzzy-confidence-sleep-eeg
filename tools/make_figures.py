"""Build submission figures and animations from the scoring code and evidence."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bme6145_scoring_demo import GRID, OUTPUT, THRESHOLDS, infer, membership, score

BG, FG, TEAL, AMBER, MUTED = "#0b1220", "#f7f9fc", "#2dd4bf", "#f59e0b", "#b5c1cf"
COLORS = [TEAL, AMBER, "#e879a9", MUTED, "#93aaff"]
OUT = ROOT / "docs" / "figures"


def rows(name):
    with (ROOT / "evidence" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def animate(fig, name, update):
    FuncAnimation(fig, update, frames=70, interval=100).save(
        OUT / name, writer=PillowWriter(fps=10), dpi=85
    )
    plt.close(fig)
    if (OUT / name).stat().st_size >= 3_000_000:
        raise RuntimeError(f"{name} exceeds 3 MB")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.edgecolor": MUTED, "font.size": 11,
    })
    x = np.linspace(0, 1, 257)
    curves = np.array([membership(v) for v in x]).T
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
    for ax, data, title in zip(axes, [curves, OUTPUT[::-1]],
                               ["Inputs e and m", "Output confidence"]):
        for y, label, c in zip(data, ["Low", "Medium", "High"], [AMBER, MUTED, TEAL]):
            ax.plot(x, y, label=label, color=c, linewidth=2)
        ax.set(xlabel=title, ylabel="Membership", xlim=(0, 1), ylim=(0, 1.06))
    axes[0].legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
    save(fig, "membership.png")

    levels = np.linspace(0, 1, 101)
    surface = np.array([[infer(float(e), float(m))[1] for e in levels] for m in levels])
    fig, ax = plt.subplots(figsize=(5.7, 4.1))
    image = ax.imshow(surface, origin="lower", extent=(0, 1, 0, 1),
                      vmin=0, vmax=1, cmap="viridis", aspect="auto")
    fig.colorbar(image, ax=ax, label="Confidence")
    ax.set(xlabel="EEG severity e", ylabel="Motion m")
    save(fig, "rule_surface.png")

    counts = rows("counts.csv")
    labels = {int(r["epoch"]): r["injected_label"] for r in rows("injection_labels.csv")}
    quality = rows("quality.csv")
    fig, ax = plt.subplots(figsize=(10, 3.1))
    for c, row in zip(COLORS, counts):
        tag = row["injected_label"]
        matching = [r for r in quality if labels[int(r["epoch"])] == tag]
        ax.scatter([float(r["start_s"])/3600 for r in matching],
                   [float(r["confidence"]) if r["confidence"] else -.055 for r in matching],
                   s=9, color=c, label=tag, marker="x" if tag == "missing_sample" else "o")
    for cut in THRESHOLDS:
        ax.axhline(cut, color=MUTED, alpha=.6, linestyle="--")
    ax.set(xlabel="Hours from start", ylabel="Confidence", ylim=(-.09, 1.03),
           yticks=[-.055, 0, .4, .65, 1], yticklabels=["No score", "0", ".40", ".65", "1"])
    ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.17))
    save(fig, "night_trace.png")

    fig, ax = plt.subplots(figsize=(8, 3))
    ys = np.arange(len(counts))
    left = np.zeros(len(counts))
    for k, c in zip(["USE", "DOWN-WEIGHT", "FLAG"], [TEAL, MUTED, AMBER]):
        values = np.array([int(r[k]) for r in counts])
        ax.barh(ys, values, left=left, label=k, color=c)
        left += values
    ax.set(yticks=ys, yticklabels=[r["injected_label"] for r in counts], xlabel="Epochs")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    save(fig, "decision_counts.png")

    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.axis("off")
    stages = ["EEG + IMU\nCSV", "30 s\nepoch", "Features\ne and m", "9 fuzzy\nrules", "Quality\nreport"]
    boxes = [ax.text(.10+.20*i, .54, name, ha="center", va="center", transform=ax.transAxes,
                     bbox={"boxstyle": "round,pad=.5", "fc": BG, "ec": MUTED}) for i, name in enumerate(stages)]
    for i in range(4):
        ax.annotate("", (.235+.20*i, .54), (.165+.20*i, .54), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": MUTED})
    animate(fig, "pipeline.gif", lambda i: [b.set_color(TEAL if j == min(i//14, 4) else FG)
                                             for j,b in enumerate(boxes)])

    fig, ax = plt.subplots(figsize=(6, 3))
    for y, c, name in zip(curves, [AMBER, MUTED, TEAL], ["Low", "Medium", "High"]):
        ax.plot(x, y, color=c, label=name)
    ax.set(xlabel="Normalized input e or m", ylabel="Membership", ylim=(0, 1.08))
    ax.legend(ncol=3, frameon=False, fontsize=8)
    line = ax.axvline(0, color=FG, linestyle="--")
    animate(fig, "membership_scan.gif", lambda i: line.set_xdata([i/69]*2))

    confidence = score([.275, 3, .01, .115])[2]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.axis("off")
    ax.set(xlim=(-1.18, 1.18), ylim=(-.36, 1.1), aspect="equal")
    for a,b,c in zip([0, *THRESHOLDS], [*THRESHOLDS, 1], [AMBER, MUTED, TEAL]):
        t = np.pi*(1-np.linspace(a,b,80))
        ax.plot(np.cos(t), np.sin(t), c=c, linewidth=9)
    needle, = ax.plot([], [], color=FG, linewidth=3)
    ax.text(0, -.30, f"TARGET   {confidence:.3f}   /   DOWN-WEIGHT", ha="center", color=TEAL)
    def gauge(i):
        theta = np.pi*(1-confidence*min(i/45, 1))
        needle.set_data([0,.88*np.cos(theta)], [0,.88*np.sin(theta)])
    animate(fig, "gauge.gif", gauge)


if __name__ == "__main__":
    main()
