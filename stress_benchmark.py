"""Evaluate generalization on synthetic configurations with held-out artifact mixtures."""
import argparse
from pathlib import Path

import numpy as np

from benchmark import FIXED, T, compare, write
from bme6145_scoring_demo import BOUNDS, GRID, OUTPUT, RULE_TABLE, SAMPLES, THRESHOLDS, WEIGHTS, extract

TRAIN = ("clean", "emg", "motion", "emg+motion")
TEST = ("clean", "line", "emg+line", "motion+line", "emg+motion+line")
SCALE = 32767


def epoch(kind, rng, holdout):
    """合成带个体差异的背景，再叠加随机强度和时序的伪影。"""
    freqs = rng.uniform([.7, 2, 8, 11], [1.6, 4, 12, 16])
    phase = rng.uniform(0, 2*np.pi, 4)
    amplitudes = rng.uniform([.6, .15, .08, .04], [1.4, .45, .4, .2])
    waves = np.sin(2*np.pi*freqs[:, None]*T + phase[:, None])
    spectrum = np.fft.rfft(rng.standard_normal(SAMPLES))
    spectrum /= np.sqrt(np.maximum(np.arange(len(spectrum)), 1))
    pink = np.fft.irfft(spectrum, SAMPLES)
    eeg = amplitudes @ waves + rng.uniform(.08, .30)*pink/pink.std()
    envelope = np.exp(-((T-rng.uniform(8, 22))/rng.uniform(1.5, 6))**2)
    motion = np.zeros_like(T)
    mains = int(rng.choice([50, 60]))
    low, high = (.035, .37) if holdout else (.13, .70)
    strengths = rng.uniform(low, high, 3)
    if "emg" in kind:
        eeg += 2*strengths[0]*envelope*np.sin(2*np.pi*rng.uniform(26, 44)*T)
    if "motion" in kind:
        motion = strengths[1]*envelope*np.sin(2*np.pi*rng.uniform(2, 6)*T)
    if "line" in kind:
        eeg += strengths[2]*np.sin(2*np.pi*mains*T)
    return extract(np.column_stack((eeg, motion, np.zeros_like(T), np.ones_like(T))), mains)


def cohort(kinds, count, seed, holdout):
    return np.array([[epoch(kind, np.random.default_rng([seed, i, j]), holdout)
                      for j, kind in enumerate(kinds)] for i in range(count)])


def scores(raw, bounds=BOUNDS):
    x = np.clip((raw-bounds[:, 0])/np.diff(bounds, axis=1)[:, 0], 0, 1)
    e, m = x[..., :3].max(axis=-1), x[..., 3]
    triangle = lambda v: np.stack((np.maximum(1-2*v, 0), 1-np.abs(2*v-1), np.maximum(2*v-1, 0)), axis=-1)
    firing = triangle(e)[..., :, None]*triangle(m)[..., None, :]
    heights = np.stack([firing[..., RULE_TABLE == i].sum(axis=-1) for i in range(3)], axis=-1)
    a = np.minimum(OUTPUT, heights[..., None]).max(axis=-2)*WEIGHTS
    return (a*GRID).sum(axis=-1)/a.sum(axis=-1)


def fixed_infer(e, m):
    """Q15 memberships and clipping, with int64 centroid accumulators."""
    if not (0 <= e <= 1 and 0 <= m <= 1):
        raise ValueError("Expected normalized inputs in [0, 1]")
    q = lambda x: np.rint(x*SCALE).astype(np.int16)
    joins = []
    for value in (e, m):
        twice = 2*int(q(value))
        joins.append(np.array([max(SCALE-twice, 0), SCALE-abs(twice-SCALE),
                               max(twice-SCALE, 0)], dtype=np.int16))
    products = (np.multiply.outer(*[v.astype(np.int64) for v in joins]) + SCALE//2)//SCALE
    heights = [min(SCALE, int(products[RULE_TABLE == i].sum())) for i in range(3)]
    weights = np.minimum(q(OUTPUT), np.asarray(heights, dtype=np.int16)[:, None]).max(axis=0).astype(np.int64)
    weights[1:-1] *= 2
    return int(q(GRID).astype(np.int64) @ weights)/(SCALE*int(weights.sum()))


def genetic_fit(train, rng, generations):
    scale = np.diff(BOUNDS, axis=1)
    low, high = np.array([-.3]*8 + [.30, .50]), np.array([.3]*8 + [.49, .82])
    population = rng.uniform(low, high, (20, 10))
    population[0] = [0]*8 + list(THRESHOLDS)
    for _ in range(generations+1):
        values = []
        for genome in population:
            bounds = BOUNDS + genome[:8].reshape(4, 2)*scale
            c = scores(train, bounds)
            clean = c[:, 0] >= genome[9]
            hit = c[:, 1:] < genome[9]
            # Reward binary balance first, then a small clean/strong-artifact
            # margin term so the lower cutoff is also scored.
            strong = np.any(train[:, 1:] > BOUNDS[:, 1], axis=-1)
            flag_reward = np.where(strong, c[:, 1:] < genome[8], c[:, 1:] >= genome[8])
            values.append(.5*(clean.mean()+hit.mean()) + .02*flag_reward.mean())
        elite = population[np.argsort(values, kind="stable")[-4:]]
        j, k = rng.integers(len(elite), size=(2, 16))
        children = np.where(rng.random((16, 10)) < .5, elite[j], elite[k])
        children += rng.normal(0, .045, children.shape)
        population = np.vstack((elite, np.clip(children, low, high)))
    best = elite[-1]
    return BOUNDS+best[:8].reshape(4, 2)*scale, best[8:]


def evaluate_stress(n=50, generations=12, destination=None):
    if n < 2 or generations < 0:
        raise ValueError("Expected at least two seeds and a nonnegative generation count")
    train = cohort(TRAIN, n, 6145, False)
    test = cohort(TEST, n, 9600, True)
    tuned_bounds, tuned_thresholds = genetic_fit(train, np.random.default_rng(8145), generations)
    expert = scores(test)
    tuned = scores(test, tuned_bounds)
    flat = test.reshape(-1, 4)
    legacy = np.array([compare(row)["legacy_max"] == "USE" for row in flat]).reshape(test.shape[:2])
    no_motion = test.copy()
    no_motion[..., 3] = BOUNDS[3, 0]
    uses = {"expert": expert >= THRESHOLDS[1], "GA": tuned >= tuned_thresholds[1],
            "no_motion": scores(no_motion) >= THRESHOLDS[1], "legacy_max": legacy,
            "fixed_threshold": ~np.any(test > FIXED, axis=-1)}
    rng = np.random.default_rng(125)
    resamples = rng.integers(n, size=(2000, n))
    summaries, seed_rows = [], []
    for name, use in uses.items():
        correct = use.copy()
        correct[:, 1:] = ~correct[:, 1:]
        values = np.column_stack((correct.mean(axis=1), use[:, 1:].mean(axis=1), ~use[:, 0]))
        boot = values[resamples].mean(axis=1)
        for metric, mean, interval in zip(("accuracy", "miss_rate", "false_alarm"),
                                          values.mean(axis=0), np.percentile(boot, [2.5, 97.5], axis=0).T):
            summaries.append((name, metric, float(mean), *map(float, interval)))
        seed_rows.extend((name, i, *row) for i, row in enumerate(values))
    grid = np.linspace(0, 1, 101)
    points = np.array([(e, m) for e in grid for m in grid])
    normal = np.column_stack((points[:, 0], np.zeros((len(points), 2)), points[:, 1]))
    reference = scores(BOUNDS[:, 0] + normal*np.diff(BOUNDS, axis=1)[:, 0])
    quantized = np.array([fixed_infer(e, m) for e, m in points])
    decisions = lambda c: np.searchsorted(THRESHOLDS, c, side="right")
    fixed = float(np.max(np.abs(quantized-reference))), float(np.mean(decisions(quantized) == decisions(reference)))
    if destination is not None:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        write(destination/"stress_metrics.csv", ("method", "metric", "mean", "ci_low", "ci_high"), summaries)
        write(destination/"stress_by_seed.csv", ("method", "seed_index", "accuracy", "miss", "false_alarm"), seed_rows)
        write(destination/"fixed_point.csv", ("points", "max_error", "decision_agreement"), [(len(points), *fixed)])
        write(destination/"ga_parameters.csv", ("parameter", "lower", "upper"),
              list(zip(("high_band", "kurtosis", "line", "motion"), *tuned_bounds.T)) +
              [("decision_thresholds", *tuned_thresholds)])
    return summaries, fixed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    metrics, fixed = evaluate_stress(args.seeds, args.generations, args.output)
    print(f"Synthetic benchmark: {args.seeds} seeds per configuration")
    for name, metric, value, low, high in metrics:
        print(f"{name:17} {metric:12} {value:7.2%}  95% CI [{low:.2%}, {high:.2%}]")
    print(f"Q15 max error: {fixed[0]:.6f}; decision agreement: {fixed[1]:.2%}")
