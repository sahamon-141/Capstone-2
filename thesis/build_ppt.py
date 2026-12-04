"""Fill the VIT-AP capstone PPT template with the IATFCM project.
    py -3.14 thesis/build_ppt.py deck_with_18_slides.pptx OUT.pptx
(The input is the template with slide 13 duplicated twice by the pptx skill's add_slide.py.)"""
import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
RES = ROOT / "results" / "pipeline"
C = json.loads((RES / "comparison_metrics.json").read_text())
MAROON, TEAL, GREY, LIGHT = RGBColor(0x57, 0x23, 0x14), RGBColor(0x38, 0x91, 0xA7), RGBColor(0x40, 0x40, 0x40), RGBColor(0xF4, 0xEE, 0xEC)
FONT = "Gill Sans MT"
TITLE = ("Inter-Arrival Time Based Fuzzy Anomaly Detection, Quantized Multiclass Attack Classification "
         "and Attack-Specific Mitigation (IATFCM) for Resource-Constrained IoT Networks")

prs = Presentation(sys.argv[1])
out = sys.argv[2]

# ---- move the two duplicated outcome slides (17, 18) right after slide 13
lst = prs.slides._sldIdLst
ids = list(lst)
for el in (ids[16], ids[17]):
    lst.remove(el)
pos = list(lst).index(ids[12]) + 1
lst.insert(pos, ids[17]); lst.insert(pos, ids[16])
S = list(prs.slides)
BULLET_PROTO = [p for p in S[1].shapes[1].text_frame.paragraphs if p.level == 1][0]._p   # outline sub-bullet


def textbox(slide, x, y, w, h, name):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    return tb, tf


def bullets(slide, x, y, w, h, items, size=14, name="Bullets"):
    """items: str or (str, level) or ('**head**', 0). Bullets copied from the template's outline."""
    tb, tf = textbox(slide, x, y, w, h, name)
    first = True
    for it in items:
        text, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        ppr = copy.deepcopy(BULLET_PROTO.find(qn("a:pPr")))
        old = p._p.find(qn("a:pPr"))
        if old is not None:
            p._p.remove(old)
        p._p.insert(0, ppr)
        ppr.set("marL", str(int(Inches(0.22 + 0.25 * lvl)))); ppr.set("indent", str(int(-Inches(0.2))))
        ppr.set("lvl", "0")
        bold = text.startswith("**")
        r = p.add_run(); r.text = text.strip("*")
        r.font.size = Pt(size - 2 * lvl); r.font.name = FONT; r.font.bold = bold
        r.font.color.rgb = RGBColor(0, 0, 0)
        p.space_after = Pt(4)
    return tb


def para_box(slide, x, y, w, h, text, size=12, color=GREY, bold=False, align=PP_ALIGN.LEFT, italic=False, name="Text"):
    tb, tf = textbox(slide, x, y, w, h, name)
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.name = FONT; r.font.bold = bold; r.font.italic = italic; r.font.color.rgb = color
    return tb


def card(slide, x, y, w, h, head, body, size=12, name="Card"):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name
    sh.adjustments[0] = 0.08
    sh.fill.solid(); sh.fill.fore_color.rgb = LIGHT
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.12); tf.margin_top = Inches(0.08)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = head; r.font.size = Pt(size + 2); r.font.bold = True; r.font.color.rgb = MAROON; r.font.name = FONT
    for line in body if isinstance(body, list) else [body]:
        q = tf.add_paragraph(); q.space_before = Pt(3)
        r = q.add_run(); r.text = line; r.font.size = Pt(size); r.font.color.rgb = RGBColor(0x20, 0x20, 0x20); r.font.name = FONT
    return sh


def stat(slide, x, y, w, value, label, name="Stat"):
    para_box(slide, x, y, w, 0.55, value, size=28, color=MAROON, bold=True, name=name + " value")
    para_box(slide, x, y + 0.52, w, 0.5, label, size=11, color=GREY, name=name + " label")


def table(slide, x, y, w, rows, col_w=None, size=10.5, bold_last=False, name="Table", row_h=0.27, left=False):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    gt.name = name
    t = gt.table
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.05); cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            cell.fill.fore_color.rgb = MAROON if i == 0 else (RGBColor(0xE8, 0xF3, 0xF6) if (bold_last and i == nr - 1) else (LIGHT if i % 2 else RGBColor(0xFF, 0xFF, 0xFF)))
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if (j == 0 or left) else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val); r.font.size = Pt(size); r.font.name = FONT
            r.font.bold = i == 0 or (bold_last and i == nr - 1)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else RGBColor(0x20, 0x20, 0x20)
    return gt


def picture(slide, path, x, y, w=None, h=None, name="Figure"):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic.name = name
    return pic


def set_subtitle(slide, text):
    tf = slide.shapes[1].text_frame
    runs = tf.paragraphs[0].runs
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def caption(slide, x, y, w, text):
    para_box(slide, x, y, w, 0.3, text, size=10, color=GREY, italic=True, name="Caption")


# ---------------------------------------------------------------- slide 1: title
s = S[0]
tp = s.shapes[0].text_frame.paragraphs[1]
tp.runs[0].text = TITLE
for r in tp.runs[1:]:
    r.text = ""
for r in tp.runs:
    r.font.size = Pt(20)

# ---------------------------------------------------------------- slide 3: project overview
s = S[2]
bullets(s, 0.35, 1.2, 4.3, 3.8, [
    "IoT gateways have little memory and CPU, so a heavy classifier cannot inspect every traffic window",
    "IATFCM runs three modules, and the expensive ones only when needed:",
    ("Module 1 – label-free fuzzy detection from inter-arrival time (IAT) and behaviour", 1),
    ("Module 2 – Random Forest / INT8 network names the attack, or flags it as zero-day", 1),
    ("Module 3 – attack-specific mitigation, verified by re-running Module 1", 1),
    "Evaluated on CICIoT2023 with the Mirai family held out as an unseen attack"], size=14)
picture(s, ROOT / "thesis" / "figs" / "workflow.png", 4.85, 1.35, w=4.95)
caption(s, 4.85, 3.4, 4.95, "IATFCM workflow: Module 1 gates every window; Modules 2 and 3 run only on suspicious ones")

# ---------------------------------------------------------------- slide 4: problem statement
s = S[3]
card(s, 0.35, 1.25, 2.95, 2.55, "Constrained devices", ["Gateways cannot run a heavy multiclass model on every 20-record window.",
                                                          "Most windows are normal, so most of that work is wasted."])
card(s, 3.5, 1.25, 2.95, 2.55, "Unseen attacks", ["Supervised IDS always answer with a known class.",
                                                    "A new attack such as a Mirai variant is silently mislabelled."])
card(s, 6.65, 1.25, 2.95, 2.55, "No verified response", ["Existing works stop at detection or classification.",
                                                           "None applies a response and checks that the attack stopped."])
para_box(s, 0.35, 4.05, 9.2, 0.8, "Problem: detect, identify and stop attacks on resource-constrained IoT networks, "
         "including attacks that were never seen in training, while keeping the computation per window low.",
         size=13, color=MAROON, bold=True)

# ---------------------------------------------------------------- slide 5: objectives
s = S[4]
bullets(s, 0.35, 1.2, 5.3, 3.9, [
    "Detect anomalous windows without attack labels (IAT statistics + behaviour deviation)",
    "Name the attack with a lightweight classifier, including an INT8 model for edge devices",
    "Recognise unseen attacks as zero-day instead of mislabelling them",
    "Respond with attack-specific mitigation and verify that it worked",
    "Run the expensive stages only on suspicious traffic"], size=14)
stat(s, 6.0, 1.25, 3.6, "96.2%", "attack windows detected (99.2% precision)", "Stat 1")
stat(s, 6.0, 2.4, 3.6, "100%", "unseen Mirai windows recognised as unknown", "Stat 2")
stat(s, 6.0, 3.55, 3.6, "35.5%", "less computation per window with the Module 1 gate", "Stat 3")

# ---------------------------------------------------------------- slide 6: related work
s = S[5]
table(s, 0.3, 1.2, 9.4, [
    ["Short name", "Core technique", "Main limitation"],
    ["PP-TTF [1]", "26 IAT-only features + Random Forest / SVM / LSTM", "Weak on low-rate attacks; no unseen attacks or response"],
    ["HFF-XGB [2]", "Block statistics + CNN features, XGBoost", "Many attributes per block; closed-set; no mitigation"],
    ["SAE-PSVM [3]", "Stacked autoencoder + PSO-tuned SVM", "Heavy multi-stage pipeline; binary only"],
    ["BCT [4]", "1D convolution + boosted soft decision trees", "Macro-F1 0.47 on CICIoT2023; class imbalance"],
    ["DNN-BiLSTMQ [5]", "DNN-BiLSTM + quantization-aware training", "Minority classes weak; not tested on a device"],
    ["DT-3σ [6]", "Mean ± 3σ thresholds on packets/s and bytes/s", "Assumes normal traffic; binary only"],
    ["DNN-KDQ [7]", "Knowledge distillation + INT8 quantization", "One older dataset; closed-set; no mitigation"]],
    col_w=[1.6, 3.9, 3.9], size=10.5, name="Related work table", row_h=0.42, left=True)

# ---------------------------------------------------------------- slide 7: improvements
s = S[6]
Y, N = "✓", "–"
table(s, 0.3, 1.2, 6.0, [
    ["Work", "Multiclass", "Unseen", "Lightweight", "Mitigation"],
    ["PP-TTF", Y, N, Y, N], ["HFF-XGB", Y, N, N, N], ["SAE-PSVM", N, "partial", N, N], ["BCT", Y, N, Y, N],
    ["DNN-BiLSTMQ", Y, N, Y, N], ["DT-3σ", N, Y, Y, N], ["DNN-KDQ", Y, N, Y, N], ["IATFCM (ours)", Y, Y, Y, Y]],
    col_w=[1.6, 1.1, 1.1, 1.1, 1.1], size=11, bold_last=True, name="Capability table", row_h=0.4)
bullets(s, 6.5, 1.2, 3.25, 3.8, [
    "Label-free fuzzy gate in front of the classifier",
    "Nearest-neighbour check turns unseen traffic into ‘Unknown’",
    "INT8 network with integer-only arithmetic (16.2 KB)",
    "Mitigation verified by the same detector"], size=13)

# ---------------------------------------------------------------- slide 8: architecture
s = S[7]
picture(s, ROOT / "thesis" / "figs" / "workflow.png", 0.6, 1.2, w=8.8)
caption(s, 0.6, 4.55, 8.8, "Module 1 checks every window; only suspicious or attack windows reach Module 2; Module 3 applies the policy-based or shape-based action and verifies it with Module 1.")

# ---------------------------------------------------------------- slide 9: modules
s = S[8]
card(s, 0.3, 1.2, 3.05, 3.75, "Module 1 · Detect", [
    "Window of 20 flow records", "Inputs: IAT coefficient of variation, median rate, IAT deviation, behaviour deviation B",
    "15-rule Mamdani fuzzy system → attack risk", "Risk < 0.35 → forward; otherwise → Module 2"], size=11)
card(s, 3.48, 1.2, 3.05, 3.75, "Module 2 · Identify", [
    "Per-record Random Forest (or INT8 MLP)", "Attack vote: majority among records that look like attacks",
    "Zero-day score Z: distance to all known training traffic", "Z > 1 → ‘Unknown (zero-day)’"], size=11)
card(s, 6.66, 1.2, 3.05, 3.75, "Module 3 · Respond", [
    "31 classes → 10 policy families", "Unknown attacks → ladder chosen by traffic shape",
    "Filtering may run automatically; blocking waits for an analyst", "Re-run Module 1 after each action; escalate until risk < 0.35"], size=11)

# ---------------------------------------------------------------- slide 10: algorithms & tools
s = S[9]
card(s, 0.3, 1.2, 4.6, 3.75, "Algorithms and methods", [
    "Mamdani fuzzy inference (min–max, centroid)", "k-NN behaviour deviation on benign traffic (k = 5)",
    "Random Forest, 60 trees, attack-vote rule", "INT8 MLP 46-128-64-31, affine input quantization",
    "Nearest-neighbour zero-day score", "Policy table + shape-based containment ladders"], size=12)
card(s, 5.1, 1.2, 4.6, 3.75, "Technologies and tools", [
    "Python 3.14, NumPy, pandas", "scikit-learn (models, k-NN), XGBoost (baselines)",
    "JSON policy file for Module 3", "Streamlit web app showing all three modules",
    "Matplotlib for the result figures", "Automated tests of the full pipeline"], size=12)

# ---------------------------------------------------------------- slide 11: dataset
s = S[10]
table(s, 0.3, 1.2, 5.6, [
    ["Family", "Classes", "Train records", "Test records"],
    ["Benign", "1", "6,000", "1,500"], ["DDoS", "12", "66,128", "16,331"], ["DoS", "4", "24,000", "5,771"],
    ["Reconnaissance", "5", "22,645", "5,140"], ["Spoofing", "2", "12,000", "3,000"], ["Web-based", "6", "2,821", "626"],
    ["Brute force", "1", "1,541", "319"], ["Mirai (unseen)", "3", "not used", "4,500"], ["Total", "34", "153,135", "37,187"]],
    col_w=[1.8, 1.0, 1.4, 1.4], size=11, name="Dataset table", row_h=0.36)
bullets(s, 6.1, 1.2, 3.65, 3.8, [
    "CICIoT2023: 105 real IoT devices, 33 attacks, 46 flow features",
    "Input: windows of 20 flow records (IAT, Rate and 44 other features)",
    "Output: Normal / attack class / Unknown (zero-day), plus a verified mitigation plan",
    "Mirai is held out of every model, threshold and policy"], size=12)

# ---------------------------------------------------------------- slide 12: parameters
s = S[11]
table(s, 0.3, 1.2, 9.4, [
    ["Parameter", "Value", "Meaning"],
    ["W, S", "20, 10", "Window size and step (50% overlap)"],
    ["Risk zones", "< 0.35 / 0.35–0.65 / ≥ 0.65", "Normal / Suspicious / Attack"],
    ["θB", "99th percentile", "Behaviour threshold from benign windows (B = 1)"],
    ["Fuzzy rules", "15", "Mamdani rules over 4 inputs, 3 terms each"],
    ["Random Forest", "60 trees, depth 20", "Balanced class weights, attack vote ≥ 30% of records"],
    ["INT8 MLP", "46-128-64-31", "8-bit weights and activations, 32-bit accumulation"],
    ["θZ", "97.5th percentile", "Zero-day threshold from validation windows"],
    ["Policy thresholds", "0.60–0.75", "Confidence needed for an automatic first action"]],
    col_w=[1.8, 2.6, 5.0], size=11, name="Parameter table", row_h=0.4, left=True)

# ---------------------------------------------------------------- slides 13–15: outcomes
d = C["detection"]
s = S[12]
set_subtitle(s, " Experimental Outcomes: detection")
rows = [["Method", "Recall", "Precision", "F1", "FPR"]]
for key, name in (("DT-3sigma", "DT-3σ (label-free)"), ("SAE-PSVM", "SAE-PSVM (supervised)"),
                  ("PP-TTF", "PP-TTF (supervised)"), ("IATFCM", "IATFCM (label-free)")):
    m = d[key]
    rows.append([name] + [f"{100 * m[k]:.2f}" for k in ("recall", "precision", "f1", "fpr")])
table(s, 0.3, 1.2, 4.6, rows, col_w=[1.8, 0.7, 0.75, 0.65, 0.7], size=10.5, bold_last=True, name="Detection table", row_h=0.36)
para_box(s, 0.3, 3.15, 4.6, 1.7, "IATFCM is far ahead of the other label-free detector (F1 97.66 vs 15.97). "
         "PP-TTF, trained with labels of the same attack types as the test, is slightly better on these known attacks "
         "(F1 99.11, FPR 0.42%).", size=12, name="Detection note")
picture(s, FIG / "fig_cmp_detection_by_share.png", 5.05, 1.25, w=4.7)
caption(s, 5.05, 3.45, 4.7, "Attack windows detected vs share of attack records in the window")

s = S[13]
set_subtitle(s, " Experimental Outcomes: unseen attacks and classification")
picture(s, RES / "fig_cmp_mirai_answers.png", 0.25, 1.2, w=5.4)
caption(s, 0.25, 3.3, 5.4, "Answers for the 144 unseen Mirai windows")
c = C["classification"]
rows = [["Classifier", "Known-class acc.", "Mirai → Unknown"]]
for key, name in (("HFF-XGB", "HFF-XGB"), ("PP-TTF (cls)", "PP-TTF"), ("DNN-KDQ", "DNN-KDQ"),
                  ("IATFCM-INT8", "IATFCM INT8"), ("IATFCM-RF", "IATFCM RF")):
    rows.append([name, f"{100 * c[key]['accuracy']:.2f}%", f"{100 * c[key]['zero_day_flagged_unknown']:.0f}%"])
table(s, 5.85, 1.2, 3.9, rows, col_w=[1.4, 1.3, 1.2], size=10.5, bold_last=True, name="Classification table", row_h=0.36)
para_box(s, 5.85, 3.5, 3.9, 1.4, "Only IATFCM recognises the unseen attack; HFF-XGB is more accurate on the known classes.",
         size=12, name="Classification note")

s = S[14]
set_subtitle(s, " Experimental Outcomes: mitigation and cost")
picture(s, FIG / "fig_mitigation_by_family.png", 0.25, 1.2, w=5.0)
caption(s, 0.25, 4.35, 5.0, "Windows resolved and plans started automatically, per policy family")
stat(s, 5.5, 1.15, 2.1, "96.1%", "mitigations verified (33 classes)", "Stat A")
stat(s, 7.7, 1.15, 2.1, "94.8%", "known attacks routed to the right policy", "Stat B")
stat(s, 5.5, 2.35, 2.1, "16.2 KB", "INT8 model, 74.6% smaller than FP32", "Stat C")
stat(s, 7.7, 2.35, 2.1, "32 → 3", "benign windows given a plan, with the gate", "Stat D")
stat(s, 5.5, 3.55, 2.1, "85.4%", "less legitimate traffic dropped", "Stat E")
stat(s, 7.7, 3.55, 2.1, "8.53 ms", "per window, 35.5% less than without the gate", "Stat F")

# ---------------------------------------------------------------- slide 16: summary
s = S[15]
tf = s.shapes[1].text_frame
heads = [p for p in tf.paragraphs if p.text.strip()]
for p in [p for p in tf.paragraphs if not p.text.strip()]:
    p._p.getparent().remove(p._p)
content = {
    "Key Findings": ["Label-free detection F1 97.66% (DT-3σ: 15.97%); all unseen Mirai windows recognised as unknown",
                     "Verified mitigation for 96.1% of attack windows; the gate saves 35.5% of the computation"],
    "Limitations": ["Supervised PP-TTF and HFF-XGB are more accurate on known attacks; controller is simulated",
                    "CSV release has no timestamps, so windows are assembled; latency measured on a desktop CPU"],
    "Future Directions": ["Raw packet captures and real gateways; learned fuzzy rule weights",
                          "Compact boosted model instead of the large Random Forest"]}
for h in heads:
    for r in h.runs:
        r.font.size = Pt(16)
    key = h.text.strip()
    anchor = h._p
    for line in content[key]:
        np_ = copy.deepcopy(h._p)
        for r in np_.findall(qn("a:r"))[1:]:
            np_.remove(r)
        anchor.addnext(np_); anchor = np_
        from pptx.text.text import _Paragraph
        q = _Paragraph(np_, h._parent)
        q.runs[0].text = line
        q.runs[0].font.size = Pt(12); q.runs[0].font.bold = False
        ppr = np_.find(qn("a:pPr"))
        ppr.set("marL", str(int(Inches(0.55)))); ppr.set("indent", str(int(-Inches(0.2))))

# ---------------------------------------------------------------- slide 17: bibliography
s = S[16]
refs = [
    "[1] Ertam F, Aydogmus O. Privacy-preserving detection of Wi-Fi deauthentication attacks on robotic systems using temporal traffic features. IEEE Access, 2026.",
    "[2] Şolpan Ş, et al. A hybrid feature fusion approach for multiclass Wi-Fi intrusion detection using classical machine learning. Int. J. Inf. Security, 2026.",
    "[3] Nie X, et al. Intrusion detection algorithm of wireless network based on network traffic anomaly analysis. Egyptian Informatics J., 2025.",
    "[4] Tuman M, Fang D, Hasan MH. Edge-friendly IoT intrusion detection using efficient boosted convolutional trees. IEEE AIoT, 2025.",
    "[5] Misrak SF, Melaku HM. Lightweight IDS for IoT with improved feature engineering and advanced dynamic quantization. Discover IoT, 2025.",
    "[6] Lightweight dynamic-threshold network anomaly detection for edge devices, 2025 (reference details to be completed).",
    "[7] Umar HGA, et al. Energy-efficient deep learning-based IDS for edge computing: a novel DNN-KDQ model. J. Cloud Computing, 2025.",
    "[8] Neto ECP, et al. CICIoT2023: a real-time dataset and benchmark for large-scale attacks in IoT environment. Sensors, 2023.",
    "[9] Mamdani EH, Assilian S. An experiment in linguistic synthesis with a fuzzy logic controller. Int. J. Man-Machine Studies, 1975.",
    "[10] Jacob B, et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference. CVPR, 2018."]
ph = s.shapes[1]
ph.left, ph.top, ph.width, ph.height = Inches(0.35), Inches(0.95), Inches(9.3), Inches(4.2)
tf = ph.text_frame; tf.word_wrap = True
for i, ref in enumerate(refs):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.alignment = PP_ALIGN.LEFT
    ppr = p._p.get_or_add_pPr(); ppr.set("marL", "0"); ppr.set("indent", "0")
    for b in list(ppr):
        if b.tag in (qn("a:buChar"), qn("a:buAutoNum"), qn("a:buNone")):
            ppr.remove(b)
    ppr.append(ppr.makeelement(qn("a:buNone"), {}))
    r = p.add_run(); r.text = ref; r.font.size = Pt(10.5); r.font.name = FONT; r.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
    p.space_after = Pt(3)

# ---------------------------------------------------------------- slide numbers
for i, s in enumerate(prs.slides, 1):
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().isdigit() and sh.top > Inches(4.9):
            runs = sh.text_frame.paragraphs[0].runs
            if not runs:
                continue
            runs[0].text = str(i)
            for r in runs[1:]:
                r.text = ""

prs.save(out)
print("saved", out, len(prs.slides), "slides")
