"""Build the editable PowerPoint and timed bilingual speaker script."""
import csv
from io import BytesIO
from os import getenv
from pathlib import Path
import sys

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt as WordPt
from PIL import Image, ImageDraw, ImageSequence
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bme6145_scoring_demo import score

REPO_URL = "https://github.com/cingeller/bme6145-fuzzy-confidence-sleep-eeg"
URLS = {
    "YouTube": "https://youtu.be/vm1LG4_tMD0",
    "GitHub": REPO_URL,
    "PPT": f"{REPO_URL}/blob/main/deliverables/BME6145_final.pptx",
}
COLAB_URL = "https://colab.research.google.com/github/cingeller/bme6145-fuzzy-confidence-sleep-eeg/blob/main/notebooks/demo.ipynb"
FIG = ROOT / "docs" / "figures"
EXPORT = ROOT / "exports"
BG, WHITE, TEAL, GRAY, AMBER = "0B1220", "F7F9FC", "2DD4BF", "B5C1CF", "F59E0B"

SCRIPT = [
    ("0–12 s", "This notebook scores sleep EEG quality from EEG and head motion. Four rules fire here, giving a confidence of zero point four three six: down-weight.",
     "这个笔记本结合脑电与头动评估睡眠脑电质量。这里有四条规则触发，可信度为零点四三六，决策是降权。"),
    ("12–32 s", "In this synthetic replay, turning up head motion leaves the EEG unchanged. The two-input model switches from Use to Down-weight. With motion disabled, the same epoch stays at Use. The rule strengths show how the motion input changes the decision.",
     "这个合成回放中，提高头动强度不会改变脑电波形。双输入模型从可用变为降权。关闭头动输入，同一片段仍判为可用。规则强度显示头动是如何改变决策的。"),
    ("32–60 s", "Now I run the harder synthetic benchmark. It varies artifact strengths and holds out mixtures containing line noise. Genetic tuning adjusts the bounds and cutoffs. The same nine rules remain in the scorer. The Q fifteen check compares integer and floating-point inference across ten thousand two hundred and one input pairs. Every decision matched on this test grid. Validation on real sleep recordings is still needed.",
     "现在运行更难的合成评估。它改变干扰强度，并将包含工频噪声的组合留作测试。遗传算法只调整归一化界限和决策阈值，评分仍使用相同的九条规则。Q15 检查在 10,201 对输入上对比整数和浮点推理，网格内决策全部一致。结果仍需用真实睡眠记录验证。"),
]
SCREEN_CUES = [
    "Run Worked example. / 运行数值例子。",
    "In Live replay, move Motion only from 0% to 100%. / 仅头动强度从 0% 调到 100%。",
    "Run cell 9, then show the result and Q15 line. / 运行第 9 节，展示结果与 Q15 输出。",
]


def rgb(value):
    return RGBColor.from_string(value)


def label(s, text, x, y, w, h, size, color=WHITE, bold=False):
    item = s.shapes.add_textbox(*(Inches(v) for v in (x, y, w, h)))
    frame = item.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = True
    frame.text = text
    for p in frame.paragraphs:
        p.font.name = "Arial"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = rgb(color)
        p.space_after = Pt(0)
    return item


def panel(s, x, y, w, h):
    item = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, *(Inches(i) for i in (x, y, w, h)))
    item.fill.solid()
    item.fill.fore_color.rgb = rgb("122335")
    item.line.fill.background()


def pic(s, name, x, y, w):
    path = FIG / name
    source = str(path)
    if path.suffix == ".gif":
        frames, delays = [], []
        with Image.open(path) as gif:
            for frame in ImageSequence.Iterator(gif):
                frames.append(frame.convert("RGB"))
                delays.append(max(20, round(frame.info.get("duration", 100) / 20) * 10))
        source = BytesIO()
        frames[0].save(source, format="GIF", save_all=True, append_images=frames[1:],
                       duration=delays, loop=0, disposal=2)
        source.seek(0)
    return s.shapes.add_picture(source, Inches(x), Inches(y), width=Inches(w))


def page(deck, section, title=None):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    if section:
        label(s, section, .76, .43, 11.8, .33, 14, TEAL, True)
    if title:
        label(s, title, .76, 1.01, 12.0, .74, 35, WHITE, True)
    transition = OxmlElement("p:transition")
    transition.set("spd", "fast")
    transition.append(OxmlElement("p:fade"))
    s._element.insert_element_before(transition, "p:timing", "p:extLst")
    return s


def table(slide, rows, xs, widths, y, step, size=16):
    for i, row in enumerate(rows):
        top = y+step*i
        if i:
            panel(slide, xs[0]-.12, top-.06, xs[-1]+widths[-1]-xs[0]+.17, step-.052)
        for text,x,w in zip(row,xs,widths):
            label(slide, str(text), x, top, w, step-.06, size,
                  TEAL if i == 0 else WHITE, i == 0)


def read(name):
    with (ROOT/"evidence"/name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def qr(value):
    try:
        import qrcode
        image = qrcode.make(value).convert("RGB")
    except ModuleNotFoundError:
        # The desktop Office runtime also supports this QR encoder.
        from reportlab.graphics.barcode.qr import QrCodeWidget
        widget = QrCodeWidget(value)
        widget.qr.make()
        grid = widget.qr.modules
        scale, margin = 8, 4
        side = (len(grid)+2*margin)*scale
        image = Image.new("RGB", (side, side), "white")
        draw = ImageDraw.Draw(image)
        for y, row in enumerate(grid):
            for x, cell in enumerate(row):
                if cell:
                    l,t = (x+margin)*scale, (y+margin)*scale
                    draw.rectangle((l,t,l+scale-1,t+scale-1), fill="black")
    buf = BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return buf


def main():
    EXPORT.mkdir(exist_ok=True)
    d = Presentation()
    d.slide_width, d.slide_height = Inches(13+1/3), Inches(7.5)
    s = page(d, "BME6145  /  FUZZY LOGIC")
    label(s, "Fuzzy Confidence Scoring\nfor Wearable Sleep EEG", .76, 1.37, 11.6, 2.05, 48, WHITE, True)
    label(s, "From overnight EEG and head motion to a traceable quality report", .80, 3.63, 11.6, .6, 24, TEAL)
    student_id = getenv("BME6145_STUDENT_ID")
    if student_id:
        panel(s, .78, 5.00, 4.46, 1.23)
        label(s, "WANG Xinhui", 1.02, 5.23, 3.9, .42, 24, WHITE, True)
        label(s, f"Student ID  {student_id}", 1.04, 5.79, 3.86, .29, 15, GRAY)
    pic(s, "pipeline.gif", 6.20, 4.46, 6.20)

    s = page(d, "BACKGROUND  /  LITERATURE GAP", "Head motion adds context to sleep EEG quality")
    panel(s, .76, 2.07, 5.65, 2.58)
    panel(s, 6.73, 2.07, 5.83, 2.58)
    label(s, "Why EEG quality drops", 1.02, 2.33, 4.9, .45, 23, TEAL, True)
    label(s, "Muscle activity and movement can distort an epoch. EEG features and head motion capture different cues.", 1.02, 3.00, 4.96, 1.36, 21)
    label(s, "What the IMU adds", 7, 2.33, 4.9, .45, 23, TEAL, True)
    label(s, "Combine EEG and motion in an overnight workflow that exposes the rules behind each quality decision.", 7, 3.00, 5.17, 1.36, 21)
    label(s, "One report row per 30 s epoch: time, features, confidence, decision, and rule strengths.", .80, 5.39, 11.7, .77, 22)
    label(s, "Prior work covers wearable EEG quality scoring and fuzzy artifact handling. Here, motion has its own rule axis.", .80, 6.27, 11.65, .65, 18, GRAY)

    s = page(d, "SYSTEM DESIGN", "The program scores 30-second windows")
    pic(s, "pipeline.gif", .70, 2.20, 7.85)
    label(s, "256 Hz synchronized input", 8.75, 2.20, 3.85, .48, 21, TEAL, True)
    label(s, "7,680 samples per epoch\neeg, ax, ay, az; optional time_s", 8.75, 2.88, 3.82, 1, 19)
    label(s, "e = max of three EEG cues.\nm = head-motion RMS.", 8.75, 4.12, 3.80, .88, 19)
    label(s, "EEG features: high-band ratio, Pearson kurtosis, and 50/60 Hz line-noise ratio.", .80, 5.81, 11.65, .45, 19)
    label(s, "Scaling bounds are expert-designed assumptions. Two spectral ratios share one FFT.", .80, 6.48, 11.65, .45, 17, GRAY)

    s = page(d, "METHOD  /  MAMDANI", "EEG and motion play different roles in nine rules")
    pic(s, "membership.png", .79, 1.97, 7.20)
    pic(s, "gauge.gif", 8.12, 1.91, 4.25)
    table(s, [("e ↓ / m →", "Low", "Medium", "High"), ("Low","High","High","Medium"),
              ("Medium","Medium","Medium","Medium"), ("High","Low","Low","Low")],
          [.85,2.57,4.19,5.88], [1.50,1.45,1.45,1.35], 4.34, .45, 15)
    c=score([.275,3,.01,.115])[2]
    label(s, "Normalized inputs: e = 0.75, m = 0.75", 7.64, 4.42, 4.91, .36, 17, TEAL, True)
    label(s, f"Medium and Low confidence sets each clip at 0.50. Centroid {c:.6f} → Down-weight.", 7.64, 4.96, 4.91, .97, 17)
    label(s, "Product AND → sum by consequent → clip → max → 257-point centroid", .83, 6.45, 11.68, .39, 17, GRAY)
    label(s, "Flag: C < 0.40   |   Down-weight: 0.40 ≤ C < 0.65   |   Use: C ≥ 0.65", .83, 6.95, 11.68, .35, 16, TEAL)

    s = page(d, "METHOD  /  RULE GEOMETRY", "Motion matters most when EEG severity is low")
    pic(s, "membership_scan.gif", .78, 2.12, 6.29)
    pic(s, "rule_surface.png", 7.27, 2.08, 5.15)
    label(s, "One input can belong to two fuzzy sets. Both memberships contribute to the rule strengths.", .86, 5.73, 6.05, 1.03, 18, GRAY)
    label(s, "At high EEG severity, confidence stays low across all head-motion values.", 7.31, 5.73, 5.13, 1.03, 18, GRAY)

    s = page(d, "RESULTS  /  SYNTHETIC ONLY", "Evaluation on a synthetic benchmark")
    label(s, "Synthetic data, not real recordings  /  960 epochs  /  768 scored in binary metrics", .80, 1.87, 11.75, .40, 18, TEAL)
    metrics = {r["method"]: r for r in read("baseline_metrics.csv")}
    entries = [("Method", "Accuracy", "Miss", "False alarm")]
    for key, name in (("two_input","Two inputs"),("fixed_threshold","Fixed threshold"),("legacy_max","Legacy max")):
        r = metrics[key]
        entries.append((name, *(f"{float(r[k]):.2%}" for k in ("accuracy","miss_rate","false_alarm_rate"))))
    table(s, entries, [.88,2.73,3.98,5.03], [1.8,1.2,1.0,1.35], 2.64,.55,15)
    label(s, "Expected: clean → USE. Disturbed → DOWN-WEIGHT or FLAG. Incomplete epochs are flagged and excluded from these binary metrics.", .83, 5.10, 5.55, 1.25, 16, GRAY)
    pic(s, "strength_curve.png", 6.67, 2.36, 5.75)
    label(s, "Limit: designed injections also define the expected outcomes; no real-data validation.", .84, 6.60, 11.67, .52, 17, AMBER)

    s = page(d, "ABLATION  /  COLAB", "Motion changes decisions when EEG is clean")
    changes = {r["injected_label"]: r for r in read("ablation.csv")}
    hits = changes["motion_only"]
    label(s, f"{hits['changed']} / {hits['epochs']} motion-only epochs", .83, 2.10, 5.99, .62, 26, TEAL, True)
    label(s, "With motion: DOWN-WEIGHT\nMotion set to zero: USE", .85, 3.05, 5.80, 1.00, 22)
    label(s, "No decision changes in the other four injection groups.", .85, 4.45, 5.75, .73, 18, GRAY)
    pic(s, "colab_interaction_preview.png", 6.92, 2.02, 5.38)
    label(s, "Notebook rule view preview  /  e = 0, m = 1", 7.00, 5.66, 5.30, .51, 15, GRAY)

    s = page(d, "EVALUATION  /  DECISIONS AND SENSITIVITY", "The high-band bound changed the most decisions")
    rows = [("Synthetic injection", "Use", "Down-weight", "Flag")]
    names = {"clean": "Clean", "emg_motion": "EMG + motion", "line_noise": "Line noise",
             "missing_sample": "Missing sample", "motion_only": "Motion only"}
    for row in read("counts.csv"):
        rows.append((names[row["injected_label"]], row["USE"], row["DOWN-WEIGHT"], row["FLAG"]))
    table(s, rows, [1.00, 3.45, 4.33, 6.00], [2.3, .8, 1.55, .67], 2.32, .54, 16)
    sensitivity = read("sensitivity.csv")
    biggest = max(sensitivity, key=lambda row: int(row["changed"]))
    panel(s, 7.15, 2.28, 5.18, 4.10)
    label(s, f"{biggest['changed']} / {biggest['all_epochs']}", 7.43, 2.62, 4.55, .82, 38, TEAL, True)
    label(s, "decisions changed when the upper high-band ratio bound increased by 20%.", 7.43, 3.61, 4.52, .97, 20)
    label(s, "The ±0.05 decision-cutoff sweeps changed zero decisions on this record.", 7.43, 4.92, 4.52, 1.04, 18, GRAY)
    label(s, "960 synthetic epochs. Each sensitivity run changes one setting at a time.", .90, 6.64, 11.75, .38, 17, GRAY)

    s = page(d, "HELD-OUT SYNTHETIC TEST", "Calibration reduced misses on held-out mixtures")
    methods = {"expert": "Expert settings", "GA": "GA calibration", "no_motion": "No motion",
               "legacy_max": "Legacy max", "fixed_threshold": "Fixed threshold"}
    stress = {(r["method"], r["metric"]): r for r in read("stress_metrics.csv")}
    rows = [("Method", "Accuracy (95% CI)", "Miss", "False alarm")]
    for method, name in methods.items():
        a, m, f = (stress[method, k] for k in ("accuracy", "miss_rate", "false_alarm"))
        rows.append((name, f"{float(a['mean']):.1%} [{float(a['ci_low']):.1%}, {float(a['ci_high']):.1%}]",
                     f"{float(m['mean']):.1%}", f"{float(f['mean']):.1%}"))
    table(s, rows, [.99, 3.47, 6.86, 8.15], [2.4, 3.3, 1.2, 1.7], 2.62, .50, 17)
    label(s, "50 seeds per configuration · 250 test epochs · seed bootstrap intervals", .89, 1.96, 11.65, .42, 18, TEAL)
    label(s, "Training uses EMG and motion. The test artifacts all include mains noise, with shifted strengths. GA tunes bounds and cutoffs only.", .89, 5.94, 11.65, .74, 18, GRAY)
    label(s, "All labels are assigned by the synthetic generator. Results depend on the chosen mixtures and decision target.", .89, 6.81, 11.65, .52, 16, AMBER)

    s = page(d, "IMPLEMENTATION  /  TIMING AND MEMORY", "Feature extraction dominates local runtime")
    timing = {r["stage"]: r for r in read("timing.csv")}
    label(s, "Measured per valid 30 s epoch", .88, 2.04, 6.5, .48, 22, TEAL, True)
    rows = [("Stage", "Median", "95th pct.")]
    for key, name in (("extract", "Feature extraction"), ("score_cold", "Fuzzy score")):
        r = timing[key]
        rows.append((name, f"{float(r['median_ms']):.3f} ms", f"{float(r['p95_ms']):.3f} ms"))
    table(s, rows, [1.02, 4.0, 5.58], [2.9, 1.4, 1.4], 2.77, .58)
    label(s, f"Local CPU: i7-12700H · Python {timing['extract']['python']} · {timing['extract']['tasks']} epochs", .90, 4.75, 6.5, .77, 17, GRAY)
    label(s, "Analytical buffer budget", 7.52, 2.04, 5.0, .48, 22, TEAL, True)
    label(s, "int16: 60 + 32 = 92 KiB\nfloat32: 120 + 64 = 184 KiB", 7.53, 2.82, 5.0, 1.01, 21)
    label(s, "Epoch samples + complex FFT workspace. Stack, I/O and scratch space are additional. Smaller SRAM needs reduced buffers or streaming.", 7.53, 4.16, 4.83, 1.66, 18, GRAY)
    fixed = read("fixed_point.csv")[0]
    label(s, f"Q15 inference: {int(fixed['points']):,} grid points · max score error {float(fixed['max_error']):.6f} · decisions agree {float(fixed['decision_agreement']):.1%}.", .89, 6.46, 11.65, .53, 17, TEAL)

    s = page(d, "CONCLUSION", "The score and its rule trace explain each decision")
    _, strengths, confidence, action = score([.275, 3, .01, .115])
    active = [(f"R{i}", f"{w:.3f}") for i, w in enumerate(strengths, 1) if w > 0]
    panel(s, .83, 2.10, 5.65, 4.78)
    label(s, "Worked example · actual Colab output", 1.08, 2.39, 5.13, .43, 21, TEAL, True)
    label(s, "Normalized EEG severity e = 0.75\nNormalized head motion m = 0.75", 1.09, 3.08, 5.07, .85, 18)
    label(s, "Active rules: " + "   ".join(f"{r} {w}" for r, w in active), 1.09, 4.25, 5.10, .65, 16, GRAY)
    label(s, f"C = {confidence:.6f}", 1.09, 5.14, 5.07, .57, 30, TEAL, True)
    label(s, action, 1.12, 5.96, 5.03, .44, 20, AMBER, True)
    label(s, "What the benchmark shows", 6.91, 2.39, 5.48, .43, 21, TEAL, True)
    label(s, f"Motion changed {hits['changed']} of {hits['epochs']} motion-only decisions from USE to DOWN-WEIGHT. The report shows which rules fired for each scored epoch.", 6.91, 3.02, 5.50, 1.29, 18)
    label(s, "What to verify on real recordings", 6.91, 4.70, 5.49, .54, 21, AMBER, True)
    label(s, "Test the expert-set bounds against annotated sleep recordings. Normal K-complexes and slow waves may elevate kurtosis and lower confidence.", 6.91, 5.35, 5.49, 1.30, 18, GRAY)

    s = page(d, "REFERENCES", "Four sources inform the project")
    for i, reference in enumerate([
        "Grosselin et al. (2019). Quality Assessment of Single-Channel EEG for Wearable Devices.  DOI 10.3390/s19030601",
        "Agounad et al. (2022). Intelligent fuzzy system for automatic artifact detection and removal from EEG signals.  DOI 10.1016/j.jksuci.2022.09.020",
        "Versaci & La Foresta (2024). EEG Data Analysis Techniques for Precision Removal and Enhanced Alzheimer’s Diagnosis.  DOI 10.3390/signals5020018",
        "Systematic review of wearable EEG artifact detection, 2025.  DOI 10.3390/s25185770",
    ]):
        label(s, reference, .85, 2.12+.93*i, 11.55, .80, 20)

    s = page(d, "SUBMISSION LINKS", "Open the demo, source code and report")
    for i,(name,value) in enumerate(URLS.items()):
        x=.89+i*4.15
        label(s, name, x, 2.05, 3.7, .45, 24, TEAL, True)
        if value.startswith("<"):
            panel(s, x, 2.73, 2.43, 2.43)
            label(s, "Add video URL\nafter upload", x+.18, 3.52, 2.11, .90, 18, GRAY)
            continue
        img = s.shapes.add_picture(qr(value), Inches(x), Inches(2.73), width=Inches(2.43))
        link = label(s, f"Open {name}", x, 5.39, 3.6, .65, 17)
        img.click_action.hyperlink.address = value
        link.click_action.hyperlink.address = value

    colab = label(s, "Open in Google Colab", 5.04, 6.06, 3.70, .45, 15, TEAL)
    colab.click_action.hyperlink.address = COLAB_URL

    doc=Document()
    normal=doc.styles["Normal"]
    normal.font.name="Arial"
    normal.font.size=WordPt(10.5)
    normal.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"Microsoft YaHei")
    doc.add_heading("BME6145  |  一分钟 Colab 演示",0)
    doc.add_paragraph("按 60 秒 Colab 演示配音。先在 FAST 模式初始化笔记本，用第 1、8、9 节录制。")
    for i, (timing, en, zh) in enumerate(SCRIPT,1):
        cue=doc.add_paragraph(f"{timing}   {SCREEN_CUES[i-1]}")
        cue.runs[0].bold=True
        cue.paragraph_format.keep_with_next=True
        if en:
            doc.add_paragraph(en).paragraph_format.keep_with_next=True
            doc.add_paragraph(zh)
    count=sum(len(en.split()) for _,en,_ in SCRIPT)
    if not 130 <= count <= 150:
        raise RuntimeError(f"Expected 130–150 English words, got {count}")
    print(f"English narration: {count} words; {len(d.slides)} slides")
    doc.save(EXPORT/"BME6145_bilingual_script.docx")
    d.save(EXPORT/"BME6145_final.pptx")


if __name__ == "__main__":
    main()
