"""Synthetic benchmark shared by the CLI, Colab notebook and slide builder."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from bme6145_scoring_demo import BOUNDS, FS, GRID, OUTPUT, RULE_TABLE, SAMPLES, THRESHOLDS, WEIGHTS, extract, infer, membership, score

ROOT = Path(__file__).resolve().parent
LABELS = ("clean", "emg_motion", "line_noise", "missing_sample", "motion_only")
INTERFERENCE = ("emg_motion", "line_noise", "motion_only")
METHODS = ("two_input", "no_motion", "fixed_threshold", "legacy_max")
DECISIONS = ("USE", "DOWN-WEIGHT", "FLAG")
FIXED = np.array([.20, 6., .105, .08])  # Arithmetic midpoint of each expert bound pair.
MAXIMUM = {"emg_motion": .55, "line_noise": .65, "motion_only": .55}
T = np.arange(SAMPLES)/FS
CLEAN = np.sin(2*np.pi*1.2*T)+.35*np.sin(2*np.pi*3*T)+.25*np.sin(2*np.pi*10*T)+.12*np.sin(2*np.pi*13*T)
BURST = np.exp(-((T-15)/5)**2)


def synthetic_epoch(kind, strength, rng, mains=50):
    eeg = CLEAN + .025*rng.standard_normal(SAMPLES)
    motion = np.zeros_like(T)
    if kind in ("emg_motion", "motion_only"):
        motion = strength*BURST*np.sin(2*np.pi*3*T)
    if kind == "emg_motion":
        eeg += 2*strength*BURST*np.sin(2*np.pi*34*T)
    if kind == "line_noise":
        eeg += strength*np.sin(2*np.pi*mains*T)
    epoch = np.round(np.column_stack([eeg, motion, np.zeros_like(T), np.ones_like(T)]), 6)
    return np.delete(epoch, SAMPLES//2, axis=0) if kind == "missing_sample" else epoch


def synthetic_recording(n, seed=6145):
    rng = np.random.default_rng(seed)
    for i in range(n):
        kind = LABELS[i % len(LABELS)]
        strength = MAXIMUM.get(kind, 0)
        if kind == "emg_motion" and (i//len(LABELS)) % 2 == 0:
            strength = .19
        yield kind, synthetic_epoch(kind, strength, rng)


def decision(c):
    return "FLAG" if c < THRESHOLDS[0] else "DOWN-WEIGHT" if c < THRESHOLDS[1] else "USE"


def legacy_confidence(x):
    """Reproduce the prior one-input, three-rule 257-point model."""
    aggregated = np.minimum(OUTPUT, membership(float(np.max(x)))[:, None]).max(axis=0)*WEIGHTS
    return float(GRID @ aggregated / aggregated.sum())


def compare(raw):
    if raw is None:
        return {name: "FLAG" for name in METHODS}
    x, _, _, full = score(raw)
    return {
        "two_input": full,
        "no_motion": decision(infer(float(x[:3].max()), 0.0)[1]),
        "fixed_threshold": "FLAG" if np.any(raw > FIXED) else "USE",
        "legacy_max": decision(legacy_confidence(x)),
    }


def extract_recording(recording):
    return [(kind, extract(epoch, 50) if len(epoch) == SAMPLES else None)
            for kind, epoch in recording]


def evaluate(features):
    counts = Counter()
    ablation = Counter()
    classification = Counter()
    for kind, raw in features:
        predictions = compare(raw)
        a, b = predictions["two_input"], predictions["no_motion"]
        ablation[kind, a, b] += 1
        for method, value in predictions.items():
            counts[method, kind, value] += 1
            if kind != "missing_sample":  # Input-integrity flags are not artifact detection.
                clean = kind == "clean"
                correct = (value == "USE") == clean
                classification[method, clean, correct] += 1
    summaries = [(m, k, *(counts[m,k,d] for d in DECISIONS)) for m in METHODS for k in LABELS]
    changes = [(k, sum(v for (kind, a, b), v in ablation.items() if kind == k and a != b),
                sum(v for (kind, _, _), v in ablation.items() if kind == k)) for k in LABELS]
    metrics = []
    for m in METHODS:
        tn, fp = (classification[m, True, c] for c in (True, False))
        tp, fn = (classification[m, False, c] for c in (True, False))
        ratio = lambda a, b: a/b if b else float("nan")
        metrics.append((m, tp+tn, tp+tn+fp+fn, fn, tp+fn, fp, tn+fp,
                        ratio(tp+tn,tp+tn+fp+fn), ratio(fn,tp+fn), ratio(fp,tn+fp)))
    return summaries, changes, metrics, ablation


def sweep():
    rows = []
    for kind in INTERFERENCE:
        for fraction in np.linspace(0, 1, 20):
            amplitude = MAXIMUM[kind]*fraction
            values = np.array([score(extract(synthetic_epoch(kind, amplitude, np.random.default_rng(seed), 50), 50))[2]
                               for seed in range(7000, 7020)])
            rows.append((kind, fraction, amplitude, values.mean(), values.std(ddof=1)))
    return rows


def comparison_value(method, raw):
    normalized, _, confidence, _ = score(raw)
    if method == "two_input":
        return confidence
    if method == "no_motion":
        return infer(float(normalized[:3].max()), 0.0)[1]
    if method == "legacy_max":
        return legacy_confidence(normalized)
    if method == "fixed_threshold":
        return float(not np.any(raw > FIXED))
    raise ValueError(f"Unknown comparison method: {method}")


def compare_strengths():
    rows = []
    for kind in INTERFERENCE:
        for fraction in np.linspace(0, 1, 20):
            amplitude = MAXIMUM[kind]*fraction
            samples = [extract(synthetic_epoch(kind, amplitude, np.random.default_rng(seed)), 50)
                       for seed in range(7000, 7020)]
            for method in METHODS:
                values = np.array([comparison_value(method, raw) for raw in samples])
                rows.append((kind, method, fraction, amplitude, values.mean(), values.std(ddof=1), values[0]))
    return rows


def save_comparison_csv(rows, path):
    write(path, ("injection", "method", "fraction", "amplitude", "mean", "sd", "seed_7000"),
          [(k, m, *(f"{v:.8f}" for v in values)) for k, m, *values in rows])


def save_comparison_plots(rows, folder):
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    outputs = []
    for kind in INTERFERENCE:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        for method in METHODS:
            x, _, avg, sd, first = np.array([r[2:] for r in rows if r[:2] == (kind, method)]).T
            if method == "fixed_threshold":
                ax.step(x, first, where="mid", color="#b45309", label="fixed threshold: seed 7000 (binary)")
                ax.step(x, avg, where="mid", color="#b45309", alpha=.55, linestyle=":",
                        label="fixed threshold: mean USE fraction")
            else:
                line, = ax.plot(x, avg, label=method.replace("_", " "))
                ax.fill_between(x, np.clip(avg-sd, 0, 1), np.clip(avg+sd, 0, 1),
                                alpha=.15, color=line.get_color())
        for threshold in THRESHOLDS:
            ax.axhline(threshold, linestyle="--", color="#64748b", linewidth=.75)
        ax.set(xlabel="Fraction of injection maximum", ylabel="Confidence / binary acceptance",
               ylim=(-.03, 1.03), title=f"Synthetic comparison: {kind.replace('_', ' ')}")
        ax.legend(frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        path = folder/f"methods_{kind}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        outputs.append((kind, path))
    return outputs


def cpu_model():
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def measure(n=96):
    extract(synthetic_epoch("clean", 0, np.random.default_rng(1)), 50)
    samples = []
    for kind, epoch in synthetic_recording(n):
        if kind == "missing_sample":
            continue
        start = perf_counter_ns()
        raw = extract(epoch, 50)
        extract_ms = (perf_counter_ns()-start)/1e6
        infer.cache_clear()
        start = perf_counter_ns()
        score(raw)
        samples.append((extract_ms, (perf_counter_ns()-start)/1e6))
    values = np.array(samples)
    return cpu_model(), platform.python_version(), np.__version__, values


def write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def save_benchmark(destination, results, curve, timing):
    summaries, changes, metrics, transitions = results
    destination.mkdir(parents=True, exist_ok=True)
    write(destination/"counts.csv", ("injected_label", *DECISIONS),
          [row[1:] for row in summaries if row[0] == "two_input"])
    write(destination/"baseline_counts.csv", ("method", "injected_label", *DECISIONS), summaries)
    write(destination/"baseline_metrics.csv",
          ("method","correct","scored","missed","interference","false_alarms","clean","accuracy","miss_rate","false_alarm_rate"),
          [(*row[:7], *(f"{x:.8f}" for x in row[7:])) for row in metrics])
    write(destination/"ablation.csv", ("injected_label","changed","epochs"), changes)
    write(destination/"ablation_transitions.csv", ("injected_label","with_motion","without_motion","count"),
          [(*key, count) for key,count in transitions.items()])
    write(destination/"strength_curve.csv", ("injected_label","fraction","amplitude","mean","sd"),
          [(kind, *(f"{v:.8f}" for v in values)) for kind,*values in curve])
    cpu, py, numpy, times = timing
    write(destination/"timing.csv", ("cpu","python","numpy","tasks","stage","median_ms","p95_ms","mean_ms"),
          [(cpu,py,numpy,len(times),stage,f"{np.median(col):.6f}",f"{np.percentile(col,95):.6f}",f"{col.mean():.6f}")
           for stage,col in zip(("extract","score_cold"),times.T)])
    write(destination/"timing_epochs.csv", ("scored_epoch","extract_ms","score_cold_ms"),
          [(i, f"{a:.6f}", f"{b:.6f}") for i,(a,b) in enumerate(times,1)])


def plot_strength(rows):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2,3.7))
    for kind in INTERFERENCE:
        x, _, avg, sd = np.array([r[1:] for r in rows if r[0] == kind]).T
        line, = ax.plot(x, avg, label=kind.replace("_"," "))
        ax.fill_between(x, np.clip(avg-sd,0,1), np.clip(avg+sd,0,1), color=line.get_color(), alpha=.18)
    for value in THRESHOLDS:
        ax.axhline(value, color="#64748b", linestyle="--", linewidth=.9)
        ax.text(1.012,value,f"{value:.2f}",va="center",fontsize=8)
    ax.set(xlabel="Fraction of each injection maximum", ylabel="Confidence", ylim=(0,1),
           title="Synthetic injection sweep: mean ± 1 SD")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def rule_view(e, m):
    import matplotlib.pyplot as plt
    strengths, c = infer(e,m)
    fig, ax = plt.subplots(figsize=(5.6,3.6))
    ax.imshow(RULE_TABLE,cmap="viridis_r",vmin=0,vmax=2,alpha=.83)
    for i, (level, w) in enumerate(zip(RULE_TABLE.flat,strengths)):
        ax.text(i%3,i//3,f"R{i+1} {('High','Medium','Low')[level]}\n{w:.3f}",
                ha="center",va="center",fontsize=9,color="white" if level != 0 else "black",
                bbox={"facecolor":"#263242","alpha":.78,"pad":3,"edgecolor":"none"} if level != 0 else None)
    ax.scatter(m*2,e*2,marker="o",s=800,facecolor="none",edgecolor="#f97316",linewidth=3)
    ax.set(xticks=range(3),yticks=range(3),xticklabels=("Low","Medium","High"),
           yticklabels=("Low","Medium","High"),xlabel=f"Motion m = {m:.2f}",ylabel=f"EEG severity e = {e:.2f}",
           title=f"Confidence {c:.3f}  /  {decision(c)}")
    fig.tight_layout()
    return fig


def demo_epoch(kind, fraction, seed=6145):
    """Create one reproducible episode for the interactive recording demo."""
    if kind not in ("clean", *INTERFERENCE) or not 0 <= fraction <= 1:
        raise ValueError("Choose a supported injection and intensity between 0 and 1")
    epoch = synthetic_epoch(kind, fraction*MAXIMUM.get(kind, 0), np.random.default_rng(seed))
    return epoch, extract(epoch, 50)


def plot_demo_epoch(epoch):
    import matplotlib.pyplot as plt
    fig, (eeg, motion) = plt.subplots(2, 1, sharex=True, figsize=(8, 3.4), layout="constrained")
    section = (T >= 11) & (T <= 19)
    eeg.plot(T[section], epoch[section, 0], color="#156c7b", linewidth=.8)
    motion.plot(T[section], epoch[section, 1], color="#b45309", linewidth=.9)
    eeg.set(ylabel="EEG (a.u.)", title="Synthetic epoch — central eight seconds")
    motion.set(xlabel="Time (s)", ylabel="x acceleration (g)")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, choices=(96,960), default=960)
    p.add_argument("--output", type=Path, default=ROOT/"evidence")
    args = p.parse_args()
    result = evaluate(extract_recording(synthetic_recording(args.epochs)))
    curve, timing = sweep(), measure()
    save_benchmark(args.output, result, curve, timing)
    comparison = compare_strengths()
    save_comparison_csv(comparison, args.output/"comparison_strengths.csv")
    print("Synthetic data, not real recordings")
    for filename in ("baseline_counts.csv","ablation.csv","baseline_metrics.csv","timing.csv"):
        print(filename, (args.output/filename).read_text(encoding="utf-8"), sep="\n")
    print(f"Comparison sweep: {len(comparison)} rows ({len(INTERFERENCE)} injections, "
          f"{len(METHODS)} methods, 20 strengths, 20 seeds)")
    figures = ROOT/"docs"/"figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_strength(curve).savefig(figures/"strength_curve.png", dpi=160)
    rule_view(0,1).savefig(figures/"colab_interaction_preview.png", dpi=150)
    save_comparison_plots(comparison, figures)


if __name__ == "__main__":
    main()
