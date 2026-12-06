"""BME6145 wearable sleep EEG quality scoring (Python + NumPy).

Install: python -m pip install numpy
Worked example: python bme6145_scoring_demo.py
End-to-end demo: python bme6145_scoring_demo.py --synthetic
CSV input: python bme6145_scoring_demo.py --csv epoch.csv --mains 50
Overnight recording: python bme6145_scoring_demo.py --recording night.csv --output quality.csv
Labeled 8 h simulation: python bme6145_scoring_demo.py --generate-night evidence

The CSV must contain 7,680 synchronized samples at 256 Hz with columns
eeg,ax,ay,az. Accelerometer units are g. EEG units may be consistent arbitrary
units.
"""
import argparse
from collections import Counter
import csv
import math
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np

FS = 256
SAMPLES = 30 * FS
FFT_SIZE = 8192
# Expert-designed assumptions, not fitted parameters. See docs/assumptions.md.
BOUNDS = np.array([[.05, .35], [3, 9], [.01, .20], [.01, .15]])
GRID = np.linspace(0, 1, 257)
RULE_NAMES = tuple(f"R{i}" for i in range(1, 10))
# Consequent indices order: High, Medium, Low.
RULE_TABLE = np.array([[0, 0, 1], [1, 1, 1], [2, 2, 2]])
THRESHOLDS = (.40, .65)  # Expert-designed decision assumptions.
SIGNALS = ("eeg", "ax", "ay", "az")
REPORT_FIELDS = (
    "epoch", "start_s", "end_s", "samples", "confidence", "decision", "reason",
    "high_band_ratio", "kurtosis", "line_noise_ratio", "imu_rms_g",
    "active_rules", *(f"r{i}" for i in range(1, 10)),
)

# Ordered, nonoverlapping interiors. The closed supports cover [0, 1].
OUTPUT = np.array([np.maximum(8*GRID-7, 0),
                   np.maximum(1-np.abs(GRID-.5)/.375, 0),
                   np.maximum(1-8*GRID, 0)])
WEIGHTS = np.ones_like(GRID)
WEIGHTS[[0, -1]] = .5  # Trapezoidal endpoint weights.


def membership(x):
    return np.array((max(1-2*x, 0), 1-abs(2*x-1), max(2*x-1, 0)))


@lru_cache(maxsize=4096)
def infer(e, m):
    firing = np.outer(membership(e), membership(m))
    heights = np.bincount(RULE_TABLE.ravel(), weights=firing.ravel(), minlength=3)
    aggregate = np.minimum(OUTPUT, heights[:, None]).max(axis=0)
    weighted = aggregate * WEIGHTS
    return tuple(firing.ravel()), float(GRID @ weighted / weighted.sum())


def score(features, bounds=BOUNDS, thresholds=THRESHOLDS):
    """Score high-band ratio, kurtosis, mains ratio, and IMU RMS."""
    raw = np.asarray(features, dtype=float)
    if raw.shape != (4,) or not np.isfinite(raw).all():
        raise ValueError("Expected four finite features")
    lower, upper = bounds.T
    x = np.clip((raw-lower)/(upper-lower), 0, 1)
    rules, confidence = infer(float(x[:3].max()), float(x[3]))
    lo, hi = thresholds
    decision = "FLAG" if confidence < lo else "DOWN-WEIGHT" if confidence < hi else "USE"
    return x, rules, confidence, decision


def extract(epoch, mains, clip_level=None):
    if epoch.shape != (SAMPLES, 4) or not np.isfinite(epoch).all():
        raise ValueError("Expected 7,680 synchronized rows with finite EEG, ax, ay, az")
    eeg = epoch[:, 0]
    if clip_level is not None and np.any(np.abs(eeg) >= clip_level):
        raise ValueError("EEG reaches the configured clipping level")
    centered = eeg - eeg.mean()
    variance = np.mean(centered**2)
    if variance <= 0:
        raise ValueError("Flatline EEG")
    power = abs(np.fft.rfft(centered * np.hanning(SAMPLES), n=FFT_SIZE))**2
    frequency = np.fft.rfftfreq(FFT_SIZE, 1/FS)

    def band(a, b):
        return power[(frequency >= a) & (frequency <= b)].sum()

    eeg_band, wide_band = band(.5, 45), band(.5, 70)
    if eeg_band <= 0 or wide_band <= 0:
        raise ValueError("EEG band power is zero")
    # Centered one-second moving mean estimates gravity and slow changes.
    acc = epoch[:, 1:]
    padded = np.pad(acc, ((FS//2, FS//2-1), (0, 0)), mode="edge")
    sums = np.vstack([np.zeros((1, 3)), np.cumsum(padded, axis=0)])
    dynamic = acc - (sums[FS:] - sums[:-FS]) / FS
    motion = np.sqrt(np.mean(np.sum(dynamic**2, axis=1)))
    return [band(25, 45)/eeg_band, np.mean(centered**4)/variance**2,
            band(mains-1, mains+1)/wide_band, motion]


def synthesize(mains):
    rng = np.random.default_rng(6145)
    t = np.arange(SAMPLES)/FS
    burst = np.exp(-((t-15)/2)**2)
    eeg = (np.sin(2*np.pi*2*t) + .35*np.sin(2*np.pi*10*t)
           + 1.4*burst*np.sin(2*np.pi*34*t) + .25*np.sin(2*np.pi*mains*t)
           + .05*rng.standard_normal(SAMPLES))
    motion = .28*burst*np.sin(2*np.pi*3*t)
    return np.column_stack([eeg, motion, np.zeros_like(t), np.ones_like(t)])


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def recording_epochs(source):
    rows = csv.DictReader(source)
    columns = rows.fieldnames or []
    if len(set(columns)) != len(columns) or not set(SIGNALS).issubset(columns):
        raise ValueError("CSV requires unique columns eeg,ax,ay,az")
    timed = "time_s" in columns
    current, previous, origin = 0, -1, None
    samples = []
    for row_number, row in enumerate(rows):
        slot = row_number
        if timed:
            timestamp = numeric(row["time_s"])
            if not math.isfinite(timestamp):
                raise ValueError(f"CSV line {rows.line_num}: invalid time_s")
            if origin is None:
                origin = timestamp
            offset = (timestamp - origin) * FS
            if not math.isfinite(offset):
                raise ValueError(f"CSV line {rows.line_num}: timestamp range overflow")
            slot = round(offset)
            # Allow timestamp rounding of up to one quarter sample.
            if slot <= previous or abs(offset - slot) > .25:
                raise ValueError(f"CSV line {rows.line_num}: time_s is off the 256 Hz sample grid or repeats")
        previous = slot
        epoch = slot // SAMPLES
        while current < epoch:
            yield current, samples
            samples = []
            current += 1
        samples.append([numeric(row[name]) for name in SIGNALS])
    if previous < 0:
        raise ValueError("Recording has no samples")
    yield current, samples


def report_epoch(index, samples, mains, clip_level, feature_log=None):
    result = dict(epoch=index+1, start_s=index*30, end_s=(index+1)*30,
                  samples=len(samples), decision="FLAG")
    try:
        if len(samples) != SAMPLES:
            raise ValueError("Missing samples or incomplete epoch")
        features = extract(np.asarray(samples), mains, clip_level)
        _, rules, confidence, decision = score(features)
    except ValueError as error:
        result["reason"] = str(error)
        return result
    if feature_log is not None:
        feature_log.append((features, decision))
    result.update(confidence=f"{confidence:.6f}", decision=decision,
                  reason="Fuzzy inference",
                  active_rules=" ".join(f"R{i}" for i, strength in enumerate(rules, 1) if strength > 1e-12))
    result.update(zip(REPORT_FIELDS[7:11], (f"{x:.6f}" for x in features)))
    result.update({f"r{i}": f"{strength:.6f}" for i, strength in enumerate(rules, 1)})
    return result


def process_recording(recording, output, mains, clip_level, feature_log=None):
    if recording.resolve() == output.resolve():
        raise ValueError("Input and output paths must differ")
    counts = Counter()
    temporary = None
    try:
        with recording.open(encoding="utf-8-sig", newline="") as source, NamedTemporaryFile(
            dir=output.parent, mode="w", encoding="utf-8", newline="", delete=False,
        ) as destination:
            temporary = Path(destination.name)
            writer = csv.DictWriter(destination, fieldnames=REPORT_FIELDS, lineterminator="\n")
            writer.writeheader()
            for index, samples in recording_epochs(source):
                result = report_epoch(index, samples, mains, clip_level, feature_log)
                writer.writerow(result)
                counts[result["decision"]] += 1
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return counts


def generate_night(folder, mains, epochs):
    """Write timestamped CSV, separate injection labels, actual report and counts."""
    folder.mkdir(parents=True, exist_ok=True)
    recording = folder / "night.csv"
    report = folder / "quality.csv"
    labels = []
    rng = np.random.default_rng(6145)
    t = np.arange(SAMPLES)/FS
    clean = (np.sin(2*np.pi*1.2*t) + .35*np.sin(2*np.pi*3*t)
             + .25*np.sin(2*np.pi*10*t) + .12*np.sin(2*np.pi*13*t))
    burst = np.exp(-((t-15)/5)**2)
    kinds = ("clean", "emg_motion", "line_noise", "missing_sample", "motion_only")
    with recording.open("w", encoding="ascii") as stream:
        stream.write("time_s,eeg,ax,ay,az\n")
        for i in range(epochs):
            kind = kinds[i % len(kinds)]
            eeg = clean + .025*rng.standard_normal(SAMPLES)
            motion = np.zeros_like(t)
            if kind == "emg_motion":
                strength = .19 if (i//len(kinds))%2 == 0 else .55
                motion = strength*burst*np.sin(2*np.pi*3*t)
                eeg += 2*strength*burst*np.sin(2*np.pi*34*t)
            elif kind == "motion_only":
                motion = .55*burst*np.sin(2*np.pi*3*t)
            elif kind == "line_noise":
                eeg += .65*np.sin(2*np.pi*mains*t)
            rows = np.column_stack([i*30+t, eeg, motion, np.zeros_like(t), np.ones_like(t)])
            if kind == "missing_sample":
                rows = np.delete(rows, SAMPLES//2, axis=0)
            np.savetxt(stream, rows, delimiter=",", fmt=("%.8f", "%.6f", "%.6f", "%.6f", "%.6f"))
            labels.append(kind)
    with (folder / "injection_labels.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("epoch", "injected_label"))
        writer.writerows(enumerate(labels, 1))
    feature_log = []
    process_recording(recording, report, mains, None, feature_log)
    counts = {kind: Counter() for kind in kinds}
    with report.open(encoding="utf-8", newline="") as stream:
        for i, (row, kind) in enumerate(zip(csv.DictReader(stream), labels, strict=True), 1):
            if int(row["epoch"]) != i:
                raise RuntimeError("Report and injection labels are misaligned")
            counts[kind][row["decision"]] += 1
    with (folder / "counts.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("injected_label", "USE", "DOWN-WEIGHT", "FLAG"))
        for kind, decisions in counts.items():
            writer.writerow((kind, *(decisions[d] for d in ("USE", "DOWN-WEIGHT", "FLAG"))))
    sensitivity(len(labels), feature_log, folder / "sensitivity.csv")
    print("Synthetic data, not real recordings")
    print((folder / "counts.csv").read_text(encoding="ascii"), end="")


def sensitivity(total, valid, output):
    scenarios = []
    for i, name in enumerate(REPORT_FIELDS[7:11]):
        for column, edge in enumerate(("lower", "upper")):
            for factor in (.8, 1.2):
                bounds = BOUNDS.copy()
                bounds[i, column] *= factor
                scenarios.append((f"{name}_{edge}_{factor:.1f}x", bounds, THRESHOLDS))
    for i, name in enumerate(("flag", "use")):
        for delta in (-.05, .05):
            thresholds = list(THRESHOLDS)
            thresholds[i] += delta
            scenarios.append((f"{name}_threshold_{delta:+.2f}", BOUNDS, thresholds))
    with output.open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("scenario", "changed", "all_epochs", "scored_epochs", "all_fraction", "scored_fraction"))
        for name, bounds, thresholds in scenarios:
            count = sum(score(raw, bounds, thresholds)[3] != old for raw, old in valid)
            writer.writerow((name, count, total, len(valid), f"{count/total:.6f}",
                             f"{count/len(valid):.6f}" if valid else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--csv", metavar="PATH")
    mode.add_argument("--recording", type=Path, metavar="PATH",
                      help="Continuous synchronized CSV, optionally with time_s")
    parser.add_argument("--output", type=Path, help="Output CSV for --recording")
    mode.add_argument("--generate-night", type=Path, metavar="DIR")
    parser.add_argument("--epochs", type=int, help="Synthetic epoch count (default 960 = 8 h)")
    parser.add_argument("--mains", type=int, choices=[50, 60], default=50)
    parser.add_argument("--clip-level", type=float, help="Optional positive ADC clipping level in EEG units")
    args = parser.parse_args()
    if args.epochs is not None and not args.generate_night:
        parser.error("--epochs requires --generate-night")
    if args.generate_night:
        epochs = 960 if args.epochs is None else args.epochs
        if epochs < 1:
            parser.error("--epochs must be positive")
        generate_night(args.generate_night, args.mains, epochs)
        return 0
    if bool(args.recording) != bool(args.output):
        parser.error("--recording and --output must be supplied together")
    if args.clip_level is not None and (not np.isfinite(args.clip_level) or args.clip_level <= 0):
        parser.error("--clip-level must be a positive finite number")
    if args.recording:
        try:
            counts = process_recording(args.recording, args.output, args.mains, args.clip_level)
        except (OSError, ValueError, csv.Error) as error:
            parser.exit(1, f"Recording error: {error}\n")
        counts_text = ", ".join(f"{name}={counts[name]}" for name in ("USE", "DOWN-WEIGHT", "FLAG"))
        print(f"Wrote {sum(counts.values())} epochs to {args.output} ({counts_text})")
        return 0
    label = "Worked example"
    features = [.275, 3, .01, .115]
    if args.synthetic or args.csv:
        label = "Synthetic EEG + IMU epoch" if args.synthetic else "Input CSV epoch"
        try:
            if args.synthetic:
                epoch = synthesize(args.mains)
            else:
                data = np.genfromtxt(args.csv, delimiter=",", names=True, encoding="utf-8-sig")
                epoch = np.column_stack([data[key] for key in ("eeg", "ax", "ay", "az")])
            features = extract(epoch, args.mains, args.clip_level)
        except (OSError, ValueError, KeyError) as error:
            print(f"Decision: FLAG (data quality: {error})")
            return 1
    normalized, rules, confidence, decision = score(features)
    print(label)
    print("Feature order: high-frequency ratio, Pearson kurtosis, line-noise ratio, IMU RMS")
    print("Raw:       ", np.round(features, 4))
    print("Normalized:", np.round(normalized, 4))
    print(f"Fuzzy inputs: e={normalized[:3].max():.6f}, m={normalized[3]:.6f}")
    for name, strength in zip(RULE_NAMES, rules):
        print(f"{name:9} {strength:.3f}")
    print(f"Confidence: {confidence:.3f}")
    print(f"Decision:   {decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
