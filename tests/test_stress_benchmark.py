import numpy as np
import pytest

from bme6145_scoring_demo import BOUNDS, infer, score
from stress_benchmark import TEST, TRAIN, cohort, fixed_infer, genetic_fit, scores


def test_vectorized_scoring_matches_core():
    rng = np.random.default_rng(42)
    samples = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], (25, 4))
    np.testing.assert_allclose(scores(samples), [score(row)[2] for row in samples])


@pytest.mark.parametrize("e,m", [(0, 0), (1, 1), (.75, .75), (.12, .81)])
def test_q15_inference_matches_float(e, m):
    assert fixed_infer(e, m) == pytest.approx(infer(e, m)[1], abs=.001)


def test_stress_split_and_reproducible_fit():
    assert set(TRAIN) & set(TEST) == {"clean"}
    training = cohort(TRAIN, 2, 42, False)
    a = genetic_fit(training, np.random.default_rng(3), 1)
    b = genetic_fit(training, np.random.default_rng(3), 1)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)
    assert np.all(a[0][:, 0] < a[0][:, 1])
    assert a[1][0] < a[1][1]
