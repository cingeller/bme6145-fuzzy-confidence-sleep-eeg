# Fuzzy Confidence Scoring for Wearable Sleep EEG

BME6145 course project. The program turns synchronized overnight EEG and head-motion samples into a 30-second quality report. It records the score, decision, and strength of each active rule.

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

K-complexes and slow-wave transients may raise kurtosis and lower confidence. The rules, feature bounds, and 0.40/0.65 cutoffs are expert-designed assumptions. No real EEG or clinical validation has been performed. This course project is not a medical device and must not be used in clinical care.

## Submission materials

The [deliverables](deliverables/) directory contains the editable deck and one-minute bilingual script. Replace the three URL placeholders in [tools/build_deck.py](tools/build_deck.py) and rebuild the last slide with clickable links and working QR codes. Replace the copyright holder placeholder in [LICENSE](LICENSE).

## References

See the [four-source list and DOI verification checklist](docs/references.md).

AI assistance was used to draft and revise project materials and code; the author is responsible for checking and submitting the final work.
