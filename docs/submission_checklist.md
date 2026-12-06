# Submission cross-check

| Quantity | Previous one-input design | Current two-input design |
|---|---|---|
| Severity | max of four cues | e = max of three EEG cues, m = independent motion |
| Rules | Three | Nine, product activation with summed consequent strengths |
| All-low / all-high | 0.958374023 / 0.041625977 | 0.958374023 / 0.041625977 |
| Motion alone at maximum, EEG at minimum | 0.041625977 / FLAG | 0.500000000 / DOWN-WEIGHT |
| Worked result | 0.435511998 | 0.435511998, unchanged by coincidence |
| Worked firing pattern | R2/R3 = 0.50 each | R5/R6/R8/R9 = 0.25 each |
| Output grid and cutoffs | 257 points; 0.40/0.65 | Same; cutoffs explicitly tested as assumptions |
| EEG/motion injection labels | Four conditions | Five, now with motion only |
| Decision changes under perturbation | Not reported | 0/960 except HF upper bound +20%, which changes 96/960 |

The worked inputs remain 0.75 and 0.75 on the new normalized axes. Slide 4, the gauge target, spoken decimal and pytest agree. The audio script is 130 English words; content timing is problem/gap 0–10, method 10–30, synthetic results and limitations 30–50, and conclusion/links 50–60 seconds.

## Before submission

1. Fill YOUTUBE_URL, GITHUB_URL and PPT_URL in tools/build_deck.py. Suggested GitHub URL is the project homepage. The generated placeholder QR codes encode the literal placeholders until replaced.
2. Replace COPYRIGHT_HOLDER in LICENSE. Review the AI assistance declaration against the course policy and check the four DOI entries in docs/references.md.
3. Clone the repository and run the five commands in README. Rebuild after editing the URLs and use that export for submission.
4. In a signed-out browser, open all three actual URLs and scan the three actual QR codes. Check files are accessible. Rehearse and time the English video, then verify the submitted video duration.

## Fresh clone checks

    git clone https://github.com/cingeller/bme6145-fuzzy-confidence-sleep-eeg.git
    cd bme6145-fuzzy-confidence-sleep-eeg
    python -m pip install -r requirements-dev.txt
    python -m pytest -q
    python benchmark.py --epochs 960
    python tools/make_figures.py
    python tools/build_deck.py

Open the notebook through the README badge and run all cells in FAST. Check the worked score, three comparison plots and Live replay. Verify README-relative URLs and images against the clone. Submit the PPT report and the requested YouTube and code demo links. Colab is the execution surface for the demo.
