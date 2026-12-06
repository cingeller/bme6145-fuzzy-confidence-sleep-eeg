# Fuzzy Confidence Scoring for Wearable Sleep EEG

BME6145 course project. The program turns synchronized overnight EEG and head-motion samples into a 30-second quality report. It records the score, decision, and strength of each active rule.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cingeller/bme6145-fuzzy-confidence-sleep-eeg/blob/main/notebooks/demo.ipynb)

Open [the notebook](notebooks/demo.ipynb) and select **Runtime → Run all**. FAST streams 96 epochs, FULL streams 960. The notebook clones this public repository and requires no package installation. It generates the benchmark in memory; the standalone CSV generator is optional.

## Method

Use **e**, the largest of three normalized EEG cues, and **m**, normalized head-motion RMS. Both inputs use Low = max(1−2x,0), Medium = 1−|2x−1|, and High = max(2x−1,0).

| EEG severity / motion | Low | Medium | High |
|---|---|---|---|
| Low | High | High | Medium |
| Medium | Medium | Medium | Medium |
| High | Low | Low | Low |

High motion alone can lower confidence to Medium. High EEG severity can drive it to Low regardless of motion. Product AND computes the nine rule strengths. Strengths are summed by consequent to determine Mamdani clipping heights, then the output sets are max-aggregated and defuzzified by a 257-point trapezoidal centroid. See the [monotonicity argument, scaling assumptions, and RAM derivation](docs/assumptions.md).

![Input and output membership functions](docs/figures/membership.png)

![Two-input rule surface](docs/figures/rule_surface.png)

## Run

Python 3.10 or later. NumPy is the only scoring dependency. Run these five commands from the repository root after cloning:

    python -m pip install -r requirements-dev.txt
    python -m pytest -q
    python bme6145_scoring_demo.py --recording evidence/sample_night.csv --output sample_quality.csv --mains 50
    python tools/make_figures.py
    python tools/build_deck.py

The last two commands build figures and then write editable PowerPoint and bilingual DOCX files to exports/. To reproduce the full evidence, run:

    python bme6145_scoring_demo.py --generate-night reproduced --epochs 960 --mains 50
    python bme6145_scoring_demo.py

The first command generates a large local recording and four smaller evidence files. The second prints the worked example and its nine rule strengths. For input formats and derivations see [assumptions](docs/assumptions.md). For example outputs see [evidence](evidence/).

## Results

**Synthetic data, not real recordings.** Eight hours, 960 epochs, seed 6145.

| Injected condition | USE | DOWN-WEIGHT | FLAG |
|---|---:|---:|---:|
| Clean | 192 | 0 | 0 |
| EMG + motion | 96 | 0 | 96 |
| Line noise | 0 | 0 | 192 |
| Missing sample | 0 | 0 | 192 |
| Motion only | 0 | 192 | 0 |

The milder EMG + motion injections were classified USE. Injection labels describe the perturbation rather than a clinician's usability verdict. Motion-only epochs stayed in the middle class. Missing samples produced FLAG with a blank score. The worked example is **0.435512 → DOWN-WEIGHT**.

![Timeline with injected labels](docs/figures/night_trace.png)

### Sensitivity

Each bound was varied individually by ±20%, and each cutoff individually by ±0.05. Raising the high-band ratio upper bound by 20% changed **96/960 decisions (10.00%)**, or **96/768 scored decisions (12.50%)**. The other 15 bound perturbations and all four threshold perturbations changed **0** decisions in this run. See [all 20 scenarios](evidence/sensitivity.csv). These results describe this particular injection mixture.

### Limitations

K-complexes and slow-wave transients may raise kurtosis and lower confidence. I designed the synthetic injections and defined the expected labels. The evaluation is circular: the same injection labels define the expected actions, so agreement measures consistency with this constructed benchmark. Rules, feature bounds, and 0.40/0.65 cutoffs are expert-designed assumptions. No real EEG or clinical validation has been performed. This course project is not a medical device and must not be used in clinical care.

## Synthetic benchmark comparison

All methods use the same synthetic epochs and the same missing-sample guard. The fixed baseline flags when any raw feature is **strictly greater** than its expert-bound midpoint: high-band ratio **0.20**, kurtosis **6**, line-noise ratio **0.105**, or dynamic RMS **0.08 g**. Midpoints are a simple untuned reference on the same scale. The legacy baseline is the previous one-input three-rule max model. The ablation keeps the two-input model and forces its normalized motion input to zero.

The project-defined binary expectation is **clean → USE** and **interference → DOWN-WEIGHT or FLAG**. Accuracy is correct/scored, miss rate is interference predicted USE/interference, and false-alarm rate is clean predicted non-USE/clean. Missing samples are reported separately and excluded from these denominators.

| Method | Accuracy | Miss rate | False alarms |
|---|---:|---:|---:|
| Two inputs | 672/768 (87.50%) | 96/576 (16.67%) | 0/192 |
| Motion off | 480/768 (62.50%) | 288/576 (50.00%) | 0/192 |
| Fixed threshold | 672/768 (87.50%) | 96/576 (16.67%) | 0/192 |
| Legacy max | 768/768 (100.00%) | 0/576 | 0/192 |

Motion ablation changed **192/192 motion-only decisions**, each from DOWN-WEIGHT to USE. It changed **0/192** decisions in each other category. The legacy max model scored highest by the binary benchmark rule and flagged all motion-only epochs. The two-input model's distinctive behavior is to down-weight motion-only epochs while retaining the reason, rather than treating motion alone as severe EEG contamination. No superiority claim follows from these labels.

The two-input model provides a graded confidence value and a trace of the rules behind each action. These are the benefits demonstrated here; the benchmark does not show an accuracy advantage.

See the [per-type baseline counts](evidence/baseline_counts.csv), [ablation transitions](evidence/ablation_transitions.csv), and [metrics](evidence/baseline_metrics.csv).

### Injection strength and runtime

Each interference family uses 20 evenly spaced strengths from zero to its own maximum and 20 fixed seeds per level. Lines show the mean and shaded bands show one sample standard deviation. The composition and maxima are specified in [benchmark.py](benchmark.py).

![Synthetic strength response](docs/figures/strength_curve.png)

![Rule heatmap shown in the notebook](docs/figures/colab_interaction_preview.png)

All four methods use the same 20 noise draws at each strength. The three fuzzy curves show mean confidence ± one sample SD. Fixed threshold has no confidence score: the solid staircase shows a single seed's binary acceptance (USE = 1, FLAG = 0), and the dotted staircase shows the mean fraction accepted across seeds. Intermediate values on that dotted line are proportions, not fuzzy scores.

![Method comparison for EMG plus motion](docs/figures/methods_emg_motion.png)

![Method comparison for line noise](docs/figures/methods_line_noise.png)

![Method comparison for motion only](docs/figures/methods_motion_only.png)

Locally measured with a 12th Gen Intel Core i7-12700H, Python 3.13.9 and NumPy 2.3.5 on 77 valid epochs. Feature extraction median/p95 was **1.251900/2.354820 ms**, and cache-cold scoring median/p95 was **0.078900/0.212780 ms**. Timing excludes data generation, CSV I/O, and cache clearing itself. These are local measurements. The notebook reports its own runtime.

    python benchmark.py --epochs 960

This command regenerates the evaluation CSVs and figures. The [timing summary](evidence/timing.csv), [per-epoch times](evidence/timing_epochs.csv), [strength summary](evidence/strength_curve.csv), and [four-method sweep](evidence/comparison_strengths.csv) are committed.

## Submission materials

The [editable report](deliverables/BME6145_final.pptx) is in `deliverables/`. The quickest review path is the [notebook](notebooks/demo.ipynb) and the [core scorer](bme6145_scoring_demo.py). The separate `benchmark.py` compares models, `tests/` verifies behavior, `evidence/` holds the result CSVs, and `docs/` and `tools/` document and reproduce the figures and deck. After uploading the video, set its YouTube URL in [tools/build_deck.py](tools/build_deck.py) and replace the published file at the same path. Replace the copyright holder placeholder in [LICENSE](LICENSE).

## References

See the [four-source list and DOI verification checklist](docs/references.md).

AI assistance was used to draft and revise project materials and code; the author is responsible for checking and submitting the final work.
## Stress benchmark and numerical feasibility

Run `python stress_benchmark.py --seeds 50 --generations 12` from the repository root. The original benchmark remains a controlled test. The stress benchmark varies background frequencies, amplitudes and phase, adds approximately 1/f power noise, and injects random artifact strengths. GA calibration uses clean, EMG, motion and EMG-plus-motion epochs. The held-out artifact configurations all contain mains noise and use a shifted, overlapping strength range. Clean epochs appear in both splits with independent seeds. GA tunes scaling bounds and cutoffs only. The nine-rule scorer stays the selected automation algorithm.

The held-out benchmark defines clean as USE and every injected artifact as non-USE, including weak artifacts. It reports mean accuracy, miss and false-alarm rates with 95% percentile bootstrap intervals over seed groups. Intervals describe this synthetic generator and split. A zero observed false-alarm rate can produce a degenerate empirical interval and does not establish population risk. The label rule and injections are designed together, so this remains a circular synthetic evaluation without real recordings.

See [metrics](evidence/stress_metrics.csv), [seed-level values](evidence/stress_by_seed.csv) and [GA parameters](evidence/ga_parameters.csv). The [fixed-point comparison](evidence/fixed_point.csv) quantizes normalized inputs and membership values to Q15, uses wide integer centroid accumulation, and compares inference on a 101×101 grid. Feature extraction, MCU timing and whole-pipeline fixed-point behavior are outside this comparison.

