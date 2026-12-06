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
FIG = ROOT / "docs" / "figures"
EXPORT = ROOT / "exports"
BG, WHITE, TEAL, GRAY, AMBER = "0B1220", "F7F9FC", "2DD4BF", "B5C1CF", "F59E0B"

SCRIPT = [
    ("0–4 s", "This project grades wearable sleep EEG quality.", "这个项目评估可穿戴睡眠脑电的信号质量。"),
    ("4–10 s", "Muscle activity distorts EEG. Head motion can help identify segments that deserve review.", "肌肉活动会使脑电失真。头部运动有助于找出需要复核的片段。"),
    ("10–18 s", "The program analyzes synchronized data in thirty-second windows. It separates EEG severity from motion and evaluates both inputs using nine rules.", "程序按三十秒分段处理同步数据，把脑电严重程度和运动强度分开，再用九条规则综合判断。"),
    ("18–30 s", "Strong motion can lower confidence when EEG cues are clean. Worsening either input cannot raise the score. The worked example gives zero point four three six.", "脑电线索干净时，强烈头动也能降低可信度。任一输入变差都不会提高分数。算例得分为零点四三六。"),
    ("30–50 s", "The simulated night tests clean signals, muscle and motion artifacts, line noise, missing samples, and motion alone. The program flags gaps and continues scoring. Normal sleep events can raise kurtosis, and the bounds and thresholds still need validation.", "模拟整夜记录覆盖干净信号、肌电与头动、工频干扰、缺样和仅头动。程序标记缺样并继续评分。正常睡眠事件也可能推高峰度，上下界和阈值还有待验证。"),
    ("50–57 s", "The report gives each segment a decision and records which rules fired, so downstream analysis can focus its review.", "报告给每段记录判定动作及触发规则，方便下游分析有针对性地复核。"),
    ("57–58 s", "", ""),
    ("58–60 s", "The repository contains the reproducible workflow.", "仓库里提供可复现的运行流程。"),
]
SCREEN_CUES = [
    "Show the repository and open bme6145_scoring_demo.py. / 展示仓库并打开源码。",
    "Search for def extract, then point at the EEG and motion feature extraction. / 定位 def extract，指出特征提取。",
    "Point to score(), e and m, and RULE_TABLE. / 指向 score()、两个输入和规则矩阵。",
    "Run the script with no options and point at 0.436 → DOWN-WEIGHT. / 无参数运行，指向终端得分和判定。",
    "Run the prefilled sample command below and open sample_quality.csv. / 执行预先粘贴的小样本命令，打开结果。",
    "Point at confidence, decision, reason and r1–r9. / 指向分数、判定、原因和九条规则强度。",
    "Keep the CSV on screen. / 停留在 CSV。",
    "Show the GitHub repository URL. / 展示 GitHub 仓库地址。",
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

    s = page(d, "RESULTS  /  ANALYTICAL RAM", "Synthetic sanity check")
    label(s, "Synthetic data, not real recordings  /  960 × 30 s  /  Seed 6145", .79, 1.88, 11.68, .41, 19, TEAL)
    counts=read("counts.csv")
    names={"clean":"Clean","emg_motion":"EMG + motion","line_noise":"Line noise",
           "missing_sample":"Missing sample","motion_only":"Motion only"}
    table(s, [("Injection","USE","DOWN-WEIGHT","FLAG")]+[
        (names[row["injected_label"]],row["USE"],row["DOWN-WEIGHT"],row["FLAG"]) for row in counts],
        [.87,3.04,4,5.85], [2.08,.81,1.74,.64], 2.59,.48,15)
    sensitivity=read("sensitivity.csv")
    bounds=max((r for r in sensitivity if "threshold" not in r["scenario"]),key=lambda r:int(r["changed"]))
    cuts=max((r for r in sensitivity if "threshold" in r["scenario"]),key=lambda r:int(r["changed"]))
    label(s, "Sensitivity  /  one change at a time", 7.02, 2.60, 5.43, .38, 20, TEAL, True)
    label(s, f"Each bound ±20%: up to {int(bounds['changed'])*100/960:.2f}% changed\nEach threshold ±0.05: up to {int(cuts['changed'])*100/960:.2f}% changed", 7.02, 3.13, 5.43, .99, 18)
    label(s, "Thresholds 0.40 / 0.65: expert-designed assumption", 7.02, 4.30, 5.43, .59, 16, GRAY)
    label(s, "Analytical raw + complex FFT RAM  /  int16 92 KiB  /  float32 184 KiB", .83, 5.69, 11.68, .4, 18, TEAL)
    label(s, "128 KiB fixed-point and 256 KiB float candidates. Smaller devices need buffer reduction.", .83, 6.34, 11.68, .54, 17)

    s = page(d, "CONCLUSION", "Every decision leaves a rule trace")
    label(s, "Impact", .83, 2.31, 2.4, .4, 23, TEAL, True)
    label(s, "An overnight quality report lets downstream analysis weight usable epochs and review flagged intervals.", .83, 2.95, 11.3, .92, 25)
    label(s, "Limitation", .83, 4.40, 3.3, .4, 23, AMBER, True)
    label(s, "K-complexes and slow-wave transients can elevate kurtosis, and the design needs validation on annotated recordings.", .83, 5.01, 11.3, .99, 24)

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

    doc=Document()
    normal=doc.styles["Normal"]
    normal.font.name="Arial"
    normal.font.size=WordPt(10.5)
    normal.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"Microsoft YaHei")
    doc.add_heading("BME6145  |  一分钟代码演示",0)
    for i, (s, (timing, en, zh)) in enumerate(zip(d.slides,SCRIPT),1):
        s.notes_slide.notes_text_frame.text = en
        cue=doc.add_paragraph(f"{timing}   {SCREEN_CUES[i-1]}")
        cue.runs[0].bold=True
        cue.paragraph_format.keep_with_next=True
        if en:
            doc.add_paragraph(en).paragraph_format.keep_with_next=True
            doc.add_paragraph(zh)
    doc.add_paragraph("Recording commands / 录屏前准备好这两条命令")
    doc.add_paragraph("python bme6145_scoring_demo.py")
    doc.add_paragraph("python bme6145_scoring_demo.py --recording evidence/sample_night.csv --output sample_quality.csv")
    count=sum(len(en.split()) for _,en,_ in SCRIPT)
    if not 130 <= count <= 150:
        raise RuntimeError(f"Expected 130–150 English words, got {count}")
    print(f"English narration: {count} words; eight slides")
    doc.save(EXPORT/"BME6145_bilingual_script.docx")
    d.save(EXPORT/"BME6145_final.pptx")


if __name__ == "__main__":
    main()
