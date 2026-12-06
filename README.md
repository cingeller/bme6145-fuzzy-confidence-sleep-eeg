# Fuzzy Confidence Scoring for Wearable Sleep EEG Headbands

BME6145 project. Score synchronized EEG and accelerometer recordings in 30-second epochs using three ordered Mamdani rules.

```bash
python -m pip install numpy
python bme6145_scoring_demo.py
python bme6145_scoring_demo.py --self-check
python bme6145_scoring_demo.py --recording night.csv --output quality.csv --mains 50
python bme6145_scoring_demo.py --generate-night evidence --epochs 960 --mains 50
```

The worked example outputs 0.436 → DOWN-WEIGHT. The self-check verifies monotonicity while increasing each feature independently and reports the two endpoint scores. Input CSV columns are eeg,ax,ay,az at 256 Hz, with acceleration in g and optional time_s. Use --mains 60 for 60 Hz. The generated evidence contains the recording, independent injection labels, per-epoch results and the decision count table.

**Synthetic data, not real recordings**. The 960-epoch run produced USE / DOWN-WEIGHT / FLAG counts of 240 / 0 / 0 for clean, 0 / 120 / 120 for EMG plus motion, 0 / 0 / 240 for line noise, and 0 / 0 / 240 for missing samples. Scaling limits and decision thresholds are expert-designed assumptions.
