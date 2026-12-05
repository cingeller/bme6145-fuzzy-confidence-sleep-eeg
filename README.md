# Fuzzy Confidence Scoring for Wearable Sleep EEG Headbands

BME6145 project. Scores each 30-second EEG and accelerometer epoch using Mamdani fuzzy inference. The program prints four extracted features, the seven rule strengths, the confidence score, and the suggested action.

```bash
python -m pip install numpy
python bme6145_scoring_demo.py
python bme6145_scoring_demo.py --synthetic
python bme6145_scoring_demo.py --self-check
```

The worked example returns **0.375 → FLAG**. The synthetic EEG and IMU example returns **0.500 → DOWN-WEIGHT**. The self-check covers rule strengths, 50/60 Hz modes, and flatline rejection.

To score a synchronized recording, use `python bme6145_scoring_demo.py --csv epoch.csv --mains 50`. Supply 7,680 samples at 256 Hz with columns `eeg,ax,ay,az`; acceleration is in g. Use `--mains 60` for 60 Hz. This theoretical project uses design assumptions and synthetic examples.