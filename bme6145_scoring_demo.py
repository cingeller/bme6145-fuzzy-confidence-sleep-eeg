"""BME6145 wearable sleep EEG quality scoring (Python + NumPy).

Install: python -m pip install numpy
Worked example: python bme6145_scoring_demo.py
End-to-end demo: python bme6145_scoring_demo.py --synthetic
Implementation checks: python bme6145_scoring_demo.py --self-check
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
# Expert-designed assumptions, not fitted parameters. See the audit for rationale.
BOUNDS = np.array([[.05, .35], [3, 9], [.01, .20], [.01, .15]])
GRID = np.linspace(0, 1, 257)
RULE_NAMES = ("R1 High", "R2 Medium", "R3 Low")
THRESHOLDS = (.40, .65)  # Expert-designed decision assumptions.
SIGNALS = ("eeg", "ax", "ay", "az")
REPORT_FIELDS = (
    "epoch", "start_s", "end_s", "samples", "confidence", "decision", "reason",
    "high_band_ratio", "kurtosis", "line_noise_ratio", "imu_rms_g",
    "active_rules", *(f"r{i}" for i in range(1, 4)),
)

# Ordered, nonoverlapping interiors. The closed supports cover [0, 1].
OUTPUT = np.array([np.maximum(8*GRID-7, 0),
                   np.maximum(1-np.abs(GRID-.5)/.375, 0),
                   np.maximum(1-8*GRID, 0)])
WEIGHTS = np.ones_like(GRID)
WEIGHTS[[0, -1]] = .5  # Trapezoidal endpoint weights.


@lru_cache(maxsize=4096)
def infer(severity):
    rules = (max(1-2*severity, 0), 1-abs(2*severity-1), max(2*severity-1, 0))
    aggregate = np.minimum(OUTPUT, np.asarray(rules)[:, None]).max(axis=0)
    weighted = aggregate * WEIGHTS
    return rules, float(GRID @ weighted / weighted.sum())


def score(features):
    """Score raw features ordered as high-band ratio, kurtosis, mains ratio, IMU RMS."""
    values = np.asarray(features, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Expected four finite features")
    lo, hi = BOUNDS.T
    x = np.clip((values - lo) / (hi - lo), 0, 1)
    rules, confidence = infer(float(x.max()))
    lo, hi = THRESHOLDS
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


def report_epoch(index, samples, mains, clip_level):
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
    result.update(confidence=f"{confidence:.6f}", decision=decision,
                  reason="Fuzzy inference",
                  active_rules=" ".join(f"R{i}" for i, strength in enumerate(rules, 1) if strength > 1e-12))
    result.update(zip(REPORT_FIELDS[7:11], features))
    result.update({f"r{i}": f"{strength:.6f}" for i, strength in enumerate(rules, 1)})
    return result


def process_recording(recording, output, mains, clip_level):
    if recording.resolve() == output.resolve():
        raise ValueError("Input and output paths must differ")
    counts = Counter()
    temporary = None
    try:
        with recording.open(encoding="utf-8-sig", newline="") as source, NamedTemporaryFile(
            dir=output.parent, mode="w", encoding="utf-8", newline="", delete=False,
        ) as destination:
            temporary = Path(destination.name)
            writer = csv.DictWriter(destination, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            for index, samples in recording_epochs(source):
                result = report_epoch(index, samples, mains, clip_level)
                writer.writerow(result)
                counts[result["decision"]] += 1
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return counts


def self_check():
    normalized, rules, confidence, decision = score([.275, 3, .01, .115])
    np.testing.assert_allclose(normalized, [.75, 0, 0, .75])
    np.testing.assert_allclose(rules, [0, .5, .5])
    low_area = np.minimum(OUTPUT[2], .5) @ WEIGHTS
    medium_area = np.minimum(OUTPUT[1], .5) @ WEIGHTS
    low_moment = (np.minimum(OUTPUT[2], .5) * GRID) @ WEIGHTS
    np.testing.assert_allclose(confidence, (low_moment + .5*medium_area)/(low_area + medium_area))
    np.testing.assert_allclose(confidence, .435511997767857, rtol=0, atol=1e-12)
    if decision != "DOWN-WEIGHT" or score(BOUNDS[:, 0])[3] != "USE":
        raise RuntimeError("Unexpected threshold decision")
    for mains in (50, 60):
        result = score(extract(synthesize(mains), mains))
        assert 0 <= result[2] <= 1 and result[3] == "DOWN-WEIGHT"
    try:
        extract(np.zeros((SAMPLES, 4)), 50)
    except ValueError as error:
        if str(error) != "Flatline EEG":
            raise
    else:
        raise RuntimeError("Flatline input was accepted")
    # Apply the real score() to each point of an 11^4 lattice of raw features.
    axes = [np.linspace(lo, hi, 11) for lo, hi in BOUNDS]
    scores = np.empty((11,)*4)
    for index in np.ndindex(scores.shape):
        scores[index] = score([axis[i] for axis, i in zip(axes, index)])[2]
    for axis in range(4):
        assert np.diff(scores, axis=axis).max() <= 1e-12, f"Monotonicity failed on axis {axis}"
    assert np.diff([infer(float(s))[1] for s in np.linspace(0, 1, 4097)]).max() <= 1e-12
    clean, worst = score(BOUNDS[:, 0])[2], score(BOUNDS[:, 1])[2]
    np.testing.assert_allclose(worst, (1/8 - 1/(32*256))/3, atol=.002)
    assert clean > .95 and worst < .05
    np.testing.assert_allclose(score([.05, 9, .01, .01])[2], worst)
    print(f"All-low endpoint: {clean:.9f}; all-high endpoint: {worst:.9f}")
    print("Passed: 14,641 lattice points, 53,240 adjacent comparisons; worked example, 50/60 Hz, flatline.")


def generate_night(folder, mains, epochs):
    """Write timestamped CSV, separate injection labels, actual report and counts."""
    folder.mkdir(parents=True, exist_ok=True)
    recording = folder / "night.csv"
    report = folder / "quality.csv"
    labels = []
    rng = np.random.default_rng(6145)
    t = np.arange(SAMPLES)/FS
    clean = np.sin(2*np.pi*2*t) + .25*np.sin(2*np.pi*10*t)
    burst = np.exp(-((t-15)/5)**2)
    kinds = ("clean", "emg_motion", "line_noise", "missing_sample")
    with recording.open("w", encoding="ascii") as stream:
        stream.write("time_s,eeg,ax,ay,az\n")
        for i in range(epochs):
            kind = kinds[i % len(kinds)]
            eeg = clean + .025*rng.standard_normal(SAMPLES)
            motion = np.zeros_like(t)
            if kind == "emg_motion":
                strength = .19 if (i//4)%2 == 0 else .55
                motion = strength*burst*np.sin(2*np.pi*3*t)
                eeg += 2*strength*burst*np.sin(2*np.pi*34*t)
            elif kind == "line_noise":
                eeg += .65*np.sin(2*np.pi*mains*t)
            rows = np.column_stack([i*30+t, eeg, motion, np.zeros_like(t), np.ones_like(t)])
            if kind == "missing_sample":
                rows = np.delete(rows, SAMPLES//2, axis=0)
            np.savetxt(stream, rows, delimiter=",", fmt=("%.8f", "%.6f", "%.6f", "%d", "%d"))
            labels.append(kind)
    with (folder / "injection_labels.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "injected_label"))
        writer.writerows(enumerate(labels, 1))
    process_recording(recording, report, mains, None)
    counts = {kind: Counter() for kind in kinds}
    with report.open(encoding="utf-8", newline="") as stream:
        for i, (row, kind) in enumerate(zip(csv.DictReader(stream), labels, strict=True), 1):
            if int(row["epoch"]) != i:
                raise RuntimeError("Report and injection labels are misaligned")
            counts[kind][row["decision"]] += 1
    with (folder / "counts.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("injected_label", "USE", "DOWN-WEIGHT", "FLAG"))
        for kind, decisions in counts.items():
            writer.writerow((kind, *(decisions[d] for d in ("USE", "DOWN-WEIGHT", "FLAG"))))
    print("Synthetic data, not real recordings")
    print((folder / "counts.csv").read_text(encoding="ascii"), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--csv", metavar="PATH")
    mode.add_argument("--recording", type=Path, metavar="PATH",
                      help="Continuous synchronized CSV, optionally with time_s")
    parser.add_argument("--output", type=Path, help="Output CSV for --recording")
    mode.add_argument("--self-check", action="store_true")
    mode.add_argument("--generate-night", type=Path, metavar="DIR")
    parser.add_argument("--epochs", type=int, default=960, help="Synthetic epoch count (default 960 = 8 h)")
    parser.add_argument("--mains", type=int, choices=[50, 60], default=50)
    parser.add_argument("--clip-level", type=float, help="Optional positive ADC clipping level in EEG units")
    args = parser.parse_args()
    if args.generate_night:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        generate_night(args.generate_night, args.mains, args.epochs)
        return 0
    if bool(args.recording) != bool(args.output):
        parser.error("--recording and --output must be supplied together")
    if args.self_check:
        self_check()
        return 0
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
    for name, strength in zip(RULE_NAMES, rules):
        print(f"{name:9} {strength:.3f}")
    print(f"Confidence: {confidence:.3f}")
    print(f"Decision:   {decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
