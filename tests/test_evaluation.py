import numpy as np

import benchmark


def test_motion_only_ablation_and_baselines():
    raw = np.array([.05, 3, .01, .15])
    assert benchmark.compare(raw) == {
        "two_input": "DOWN-WEIGHT", "no_motion": "USE",
        "fixed_threshold": "FLAG", "legacy_max": "FLAG",
    }
    assert benchmark.compare(np.array([.20, 6, .105, .08]))["fixed_threshold"] == "USE"


def test_expected_labels_and_missing_data_denominator():
    raw = [.05, 3, .01, .15]
    counts, changes, metrics, transitions = benchmark.evaluate([
        ("motion_only", raw), ("clean", [.05, 3, .01, .01]), ("missing_sample", None),
    ])
    assert transitions["motion_only", "DOWN-WEIGHT", "USE"] == 1
    assert ("motion_only", 1, 1) in changes
    assert ("fixed_threshold", "missing_sample", 0, 0, 1) in counts
    assert {r[0]: r[1:5] for r in metrics}["no_motion"] == (1, 2, 1, 1)


def test_dense_two_input_surface_is_monotone():
    points = np.linspace(0, 1, 101)
    surface = np.array([[benchmark.infer(float(e), float(m))[1] for m in points] for e in points])
    for axis in (0, 1):
        np.testing.assert_array_less(np.diff(surface, axis=axis), 1e-12)


def test_legacy_endpoints_and_motion_sensitivity():
    np.testing.assert_allclose(benchmark.legacy_confidence([0, 0, 0, 0]), .9583740234375)
    np.testing.assert_allclose(benchmark.legacy_confidence([0, 0, 0, 1]), .0416259765625)


def test_live_replay_isolates_motion_when_eeg_is_clean():
    _, clean = benchmark.demo_epoch("motion_only", 0)
    _, moving = benchmark.demo_epoch("motion_only", 1)
    np.testing.assert_allclose(clean[:3], moving[:3])
    assert benchmark.compare(clean)["two_input"] == "USE"
    assert benchmark.compare(moving)["two_input"] == "DOWN-WEIGHT"
    assert benchmark.compare(moving)["no_motion"] == "USE"


def test_comparison_values_distinguish_binary_and_fuzzy_outputs():
    _, raw = benchmark.demo_epoch("motion_only", 1)
    np.testing.assert_allclose(
        [benchmark.comparison_value(name, raw) for name in benchmark.METHODS],
        [.5, .9583740234375, 0, .0416259765625],
    )
