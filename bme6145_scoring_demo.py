"""BME6145 wearable sleep EEG quality scoring (Python + NumPy).

Install: python -m pip install numpy
Worked example: python bme6145_scoring_demo.py
End-to-end demo: python bme6145_scoring_demo.py --synthetic
Implementation checks: python bme6145_scoring_demo.py --self-check
CSV input: python bme6145_scoring_demo.py --csv epoch.csv --mains 50
Overnight recording: python bme6145_scoring_demo.py --recording night.csv --output quality.csv

The CSV must contain 7,680 synchronized samples at 256 Hz with columns
eeg,ax,ay,az. Accelerometer units are g. EEG units may be consistent arbitrary
units. Membership breakpoints and decision thresholds are design assumptions.
"""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np

FS = 256
SAMPLES = 30 * FS
FFT_SIZE = 8192
BOUNDS = np.array([[.05, .35], [3, 9], [.01, .20], [.01, .15]])
GRID = np.linspace(0, 1, 9)
RULE_NAMES = ("R1 Low", "R2 Medium", "R3 Low", "R4 Low",
              "R5 Medium", "R6 Medium", "R7 High")
SIGNALS = ("eeg", "ax", "ay", "az")
REPORT_FIELDS = (
    "epoch", "start_s", "end_s", "samples", "confidence", "decision", "reason",
    "high_band_ratio", "kurtosis", "line_noise_ratio", "imu_rms_g",
    "active_rules", *(f"r{i}" for i in range(1, 8)),
)


def score(features):
    """Score raw features ordered as high-band ratio, kurtosis, mains ratio, IMU RMS."""
    values = np.asarray(features, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Expected four finite features")
    lo, hi = BOUNDS.T
    x = np.clip((values - lo) / (hi - lo), 0, 1)
    low = np.maximum(1 - 2*x, 0)
    med = 1 - np.abs(2*x - 1)
    high = np.maximum(2*x - 1, 0)
    rules = np.array([
        min(high[0], high[3]),
        min(high[0], max(low[3], med[3])),
        high[1], high[2], max(med), high[3], min(low),
    ])
    heights = np.array([max(rules[[0, 2, 3]]), max(rules[[1, 4, 5]]), rules[6]])
    centers = np.array([.25, .50, .75])
    triangles = np.maximum(1 - np.abs(GRID - centers[:, None]) / .25, 0)
    aggregate = np.minimum(triangles, heights[:, None]).max(axis=0)
    confidence = float(GRID @ aggregate / aggregate.sum())
    decision = "FLAG" if confidence < .40 else "DOWN-WEIGHT" if confidence < .65 else "USE"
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
    np.testing.assert_allclose(rules, [.5, .5, 0, 0, .5, .5, 0])
    np.testing.assert_allclose(confidence, .375)
    if decision != "FLAG" or score([.05, 3, .01, .01])[3] != "USE":
        raise RuntimeError("Unexpected threshold decision")
    for mains in (50, 60):
        result = score(extract(synthesize(mains), mains))
        np.testing.assert_allclose(result[2], .5)
        if result[3] != "DOWN-WEIGHT":
            raise RuntimeError("Unexpected synthetic epoch decision")
    try:
        extract(np.zeros((SAMPLES, 4)), 50)
    except ValueError as error:
        if str(error) != "Flatline EEG":
            raise
    else:
        raise RuntimeError("Flatline input was accepted")
    print("Passed: worked example, USE decision, 50/60 Hz synthetic runs, and flatline rejection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--csv", metavar="PATH")
    mode.add_argument("--recording", type=Path, metavar="PATH",
                      help="Continuous synchronized CSV, optionally with time_s")
    parser.add_argument("--output", type=Path, help="Output CSV for --recording")
    mode.add_argument("--self-check", action="store_true")
    parser.add_argument("--mains", type=int, choices=[50, 60], default=50)
    parser.add_argument("--clip-level", type=float, help="Optional positive ADC clipping level in EEG units")
    args = parser.parse_args()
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
    label = "Worked example (assumed features)"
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
