# Assumptions and reproducibility

## Inputs and scaling

The CSV must contain synchronized 256 Hz EEG and three accelerometer channels. One epoch has 7,680 samples per channel. Timestamped gaps flag the affected window and preserve later windows. With no time_s column, the program groups consecutive rows.

Each endpoint below is an expert-designed assumption, not a fitted threshold. Clip (raw − lower)/(upper − lower) to [0,1].

| Feature | Lower / upper | Design meaning |
|---|---|---|
| EEG high-band power ratio | 0.05 / 0.35 | Small background share to prominent high-band energy |
| Pearson kurtosis | 3 / 9 | Gaussian reference to a stronger transient response |
| Mains power ratio | 0.01 / 0.20 | Small narrowband share to prominent line contamination |
| Dynamic acceleration RMS | 0.01 / 0.15 g | Near-still to strong movement |

The first EEG ratio uses 25–45 Hz over 0.5–45 Hz. The mains ratio uses ±1 Hz around 50 or 60 Hz over 0.5–70 Hz. Both use one Hann-windowed 8,192-point transform. Motion is three-axis RMS after subtracting a one-second moving average.

## Inference and monotonicity

e = max of the three normalized EEG cues; m = normalized motion RMS. For x = e or m, Low(x)=max(1−2x,0), Medium(x)=1−|2x−1|, High(x)=max(2x−1,0).

| e / m | Low | Medium | High |
|---|---|---|---|
| Low | High | High | Medium |
| Medium | Medium | Medium | Medium |
| High | Low | Low | Low |

R1–R9 follow row-major table order. Product AND forms nine strengths; add strengths sharing a consequent to obtain that consequent's clipping height. These bounded sums are a deliberate Mamdani variant. Clip the three fuzzy output sets at their respective heights, aggregate by max, and use a trapezoidal centroid. The disjoint interiors prevent double-counting by max. Low is a left shoulder over [0,.125], Medium a triangle over [.125,.875] with apex .5, and High a right shoulder over [.875,1]. The 257-point grid includes endpoints, all breakpoints, and 32 intervals per shoulder.

The original suggested e=M, m=H → Low was changed to Medium. The resulting adjacent EEG bands mix at most two surviving consequents. For e≤.5, High height is (1−2e)(1−High(m)) and Medium gets the complement. For e≥.5, Low height is 2e−1 and Medium gets the complement. Increasing either input therefore transfers clipped area from a higher to a lower output. The High shoulder's clipped centroid also moves left when its height decreases. The Low shoulder's clipped centroid moves left when its height increases. This proves nonincrease, including across e=.5, where both branches give the pure Medium set. Motion alone caps the penalty at Medium, while high EEG severity still reaches Low independently of motion.

0.40 (Flag below) and 0.65 (Use at or above) are expert-designed assumptions bracketing the pure Medium centroid. Sensitivity uses one change at a time over 16 multiplicative endpoint perturbations and four additive threshold perturbations, evaluated against full-precision extracted features. The all-epoch denominator includes invalid epochs whose decisions remain FLAG; the scored-only denominator excludes them. The committed sensitivity.csv reports both.

## Worked example

Raw (0.275,3,0.01,0.115) becomes (0.75,0,0,0.75), so e=m=.75. R5/R6/R8/R9 fire at .25 each. They combine to Medium=.50, Low=.50, High=0. In the implementation's sum units, Medium area/moment are 72/36 and Low area/moment are 12/.5830078125. The result is .435511997767857, so Down-weight. The prior three-rule model coincidentally gave the same score through different rule strengths.

## Generated data and memory

The clean base superposes delta-like components (1.2 and 3 Hz), 10 and 13 Hz oscillations and low Gaussian noise. It is a reproducible surrogate, not a physiological sleep model. Five injection types rotate through the recording. EMG plus motion alternates two strengths. Labels specify the injections, not an independent clinical usability verdict.

An analytical in-place complex FFT budget stores 7,680×4 samples and 8,192×2 FFT components. int16 requires 60+32=92 KiB; float32 requires 120+64=184 KiB. Stack, I/O, scratch and tables are additional. 128 KiB fixed-point and 256 KiB float candidates need platform-specific checks. Smaller SRAM requires buffer reduction or streaming with a reassessment of spectral features when the transform changes.
