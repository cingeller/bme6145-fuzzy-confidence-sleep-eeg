# Fuzzy Confidence Scoring for Wearable Sleep EEG Headbands

Score synchronized EEG and accelerometer recordings in 30-second epochs using Mamdani fuzzy inference.

## Process a continuous recording

```bash
python -m pip install numpy
python bme6145_scoring_demo.py --recording night.csv --output quality.csv --mains 50
```

- Input CSV requires `eeg,ax,ay,az` columns at 256 Hz, with acceleration in g. Use a local mains setting of 50 or 60 Hz.
- An optional `time_s` column contains increasing sample timestamps in seconds on the 256 Hz grid. Times are reported relative to the first sample. Timestamp gaps flag affected epochs and later epochs keep their time positions. Without timestamps, the program assumes contiguous rows and cannot detect dropped rows or verify device synchronization.
- Output CSV contains the epoch interval, sample count, extracted features, seven rule strengths, confidence, decision, and reason. Incomplete windows, invalid signal values, flatlines, and clipping at an explicitly configured `--clip-level` produce FLAG with an empty confidence field.
- The program processes one epoch at a time. The output path must differ from the input. A successful run replaces any existing report at the output path.

## Check the implementation

```bash
python bme6145_scoring_demo.py
python bme6145_scoring_demo.py --synthetic
python bme6145_scoring_demo.py --self-check
```

The worked example returns **0.375 → FLAG**. The synthetic input runs the full extraction and scoring pipeline and returns **0.500 → DOWN-WEIGHT**. Use `--csv epoch.csv` to score a single 7,680-sample epoch in the terminal.
