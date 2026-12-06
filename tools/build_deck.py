"""Build the editable PowerPoint and timed bilingual speaker script."""
import csv
from io import BytesIO
from pathlib import Path
import sys

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt as WordPt
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bme6145_scoring_demo import score

# Replace all three values in one place before rebuilding for submission.
URLS = {"YouTube": "<YOUTUBE_URL>", "GitHub": "<GITHUB_URL>", "PPT": "<PPT_URL>"}
COLAB_URL = "https://colab.research.google.com/github/cingeller/bme6145-fuzzy-confidence-sleep-eeg/blob/main/notebooks/demo.ipynb"
FIG = ROOT / "docs" / "figures"
EXPORT = ROOT / "exports"
BG, WHITE, TEAL, GRAY, AMBER = "0B1220", "F7F9FC", "2DD4BF", "B5C1CF", "F59E0B"

SCRIPT = [
    ("0–17 s", "This notebook scores wearable sleep EEG with two inputs. Here, normalized EEG severity and motion are both zero point seven five. Four rules fire at one quarter each, and the output is zero point four three six, so this epoch is down-weighted.",
     "这个 Notebook 用两个输入评估睡眠脑电质量。这里归一化脑电严重度和运动量都是零点七五。四条规则各激活零点二五，得到零点四三六，因此建议降权。"),
    ("17–37 s", "I keep EEG severity at zero and raise motion. Watch the rule weights change on the heatmap. At maximum motion, the score drops to one half. That lowers confidence while keeping a separate distinction between head motion and poor EEG.",
     "我把脑电严重度保持在零，然后调高运动量。热力图会显示规则强度的变化。运动量达到最大时，分数降至零点五。这让运动能降低可信度，同时仍能和脑电质量差区分开。"),
    ("37–60 s", "On the synthetic benchmark, the fixed threshold and two-input model both reach eighty-seven point five percent accuracy. The old max model scores higher under our expected labels. Turning motion off changes all motion-only decisions to Use. The table also shows the miss rate. These outcomes depend on the injections and labels I designed.",
     "在合成基准上，固定阈值和双输入模型的准确率都是百分之八十七点五。按我们设定的预期标签，旧 max 模型得分更高。关闭运动后，所有仅头动片段都改判为可用。表里也列出了漏检率。这些结果取决于我设计的干扰和标签。"),
]
SCREEN_CUES = [
    "Show only the executed Worked example cell. / 展示已运行的数值例子单元。",
    "Show Interactive rules. Fix e=0, move m from 0 to 1, and point at the rule weights. / 固定 e=0，将 m 从 0 调到 1，指向规则强度。",
    "Show the metrics table in Ablation and baselines. / 展示消融与基线对比单元中的指标表。",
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
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), width=Inches(w))


def page(deck, section, title=None):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    if section:
        label(s, section, .76, .43, 11.8, .33, 14, TEAL, True)
    if title:
        label(s, title, .76, 1.01, 12.0, .74, 35, WHITE, True)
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
    label(s, "From overnight EEG and head motion to a traceable quality report", .80, 3.78, 11.6, .6, 24, TEAL)

    s = page(d, "BACKGROUND  /  LITERATURE GAP", "Head motion adds context to sleep EEG quality")
    panel(s, .76, 2.07, 5.65, 2.58)
    panel(s, 6.73, 2.07, 5.83, 2.58)
    label(s, "The problem", 1.02, 2.33, 4.9, .45, 23, TEAL, True)
    label(s, "Muscle activity and movement can distort an epoch. EEG features and head motion capture different cues.", 1.02, 3.00, 4.96, 1.36, 21)
    label(s, "The project gap", 7, 2.33, 4.9, .45, 23, TEAL, True)
    label(s, "Combine EEG and motion in an overnight workflow that exposes the rules behind each quality decision.", 7, 3.00, 5.17, 1.36, 21)
    label(s, "One report row per 30 s epoch: time, features, confidence, decision, and rule strengths.", .80, 5.39, 11.7, .77, 22)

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

    s = page(d, "RESULTS  /  SYNTHETIC ONLY", "Evaluation on a synthetic benchmark")
    label(s, "Synthetic data, not real recordings  /  960 epochs  /  768 scored in binary metrics", .80, 1.87, 11.75, .40, 18, TEAL)
    metrics = {r["method"]: r for r in read("baseline_metrics.csv")}
    entries = [("Method", "Accuracy", "Miss", "False alarm")]
    for key, name in (("two_input","Two inputs"),("fixed_threshold","Fixed threshold"),("legacy_max","Legacy max")):
        r = metrics[key]
        entries.append((name, *(f"{float(r[k]):.2%}" for k in ("accuracy","miss_rate","false_alarm_rate"))))
    table(s, entries, [.88,2.73,3.98,5.03], [1.8,1.2,1.0,1.35], 2.64,.55,15)
    label(s, "The legacy max model leads on these binary labels.", .83, 5.12, 5.55, .70, 17, GRAY)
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

    s = page(d, "CONCLUSION", "Every decision leaves a rule trace")
    label(s, "Impact", .83, 2.31, 2.4, .4, 23, TEAL, True)
    label(s, "The report distinguishes motion-only caution from severe EEG interference and shows which rules fired.", .83, 2.95, 11.3, .92, 25)
    label(s, "Limitation", .83, 4.40, 3.3, .4, 23, AMBER, True)
    label(s, "Synthetic labels, expert rules and cutoffs all need testing on real recordings, including normal sleep events.", .83, 5.01, 11.3, .99, 24)

    s = page(d, "REFERENCES", "Four sources inform the project")
    for i, reference in enumerate([
        "Grosselin et al. (2019). Quality Assessment of Single-Channel EEG for Wearable Devices.",
        "Agounad et al. (2022). Intelligent fuzzy system for automatic artifact detection and removal from EEG signals.",
        "Versaci & La Foresta (2024). EEG Data Analysis Techniques for Precision Removal and Enhanced Alzheimer’s Diagnosis.",
        "Systematic review of wearable EEG artifact detection, 2025.",
    ]):
        label(s, reference, .85, 2.12+.93*i, 11.55, .80, 20)

    s = page(d, None)
    for i,(name,value) in enumerate(URLS.items()):
        x=.89+i*4.15
        label(s, name, x, 1.15, 3.7, .45, 24, TEAL, True)
        img=s.shapes.add_picture(qr(value), Inches(x), Inches(1.96), width=Inches(2.43))
        link=label(s,value if value.startswith("<") else f"Open {name}",x,4.71,3.6,.65,17)
        if not value.startswith("<"):
            img.click_action.hyperlink.address = value
            link.click_action.hyperlink.address = value

    colab = label(s, "Open in Google Colab", 5.04, 5.52, 3.70, .45, 15, TEAL)
    colab.click_action.hyperlink.address = COLAB_URL

    doc=Document()
    normal=doc.styles["Normal"]
    normal.font.name="Arial"
    normal.font.size=WordPt(10.5)
    normal.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"Microsoft YaHei")
    doc.add_heading("BME6145  |  一分钟 Colab 演示",0)
    doc.add_paragraph("录制前先执行 Run all，选 FAST。录制时不展示环境初始化。")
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
    print(f"English narration: {count} words; nine slides")
    doc.save(EXPORT/"BME6145_bilingual_script.docx")
    d.save(EXPORT/"BME6145_final.pptx")


if __name__ == "__main__":
    main()
