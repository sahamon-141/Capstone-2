"""Build the capstone thesis (VIT-AP format) from the IATFCM paper.

    py -3.14 thesis/build_thesis.py TEMPLATE.docx OUT.docx [pages.json]

The template's front matter, styles, headers/footers, biodata and note pages are kept; its sample
chapters are replaced by the chapters below, whose text comes from paper/paper_iatfcm.tex.
pages.json (written by find_pages.py after a first render) fills the page numbers of the
table of contents and the lists of tables and figures.
"""
import copy
import json
import re
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "paper" / "paper_iatfcm.tex").read_text(encoding="utf-8")
FIG_DIR = ROOT / "paper" / "figures"
EXTRA_FIG = ROOT / "thesis" / "figs"
TITLE = ("Inter-Arrival Time Based Fuzzy Anomaly Detection, Quantized Multiclass Attack Classification "
         "and Attack-Specific Mitigation (IATFCM) for Resource-Constrained IoT Networks")

tpl, out = sys.argv[1], sys.argv[2]
PAGES = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}

# ------------------------------------------------------------------ LaTeX helpers
def balanced(s, i):
    """s[i] == '{' -> (content, index after the closing brace)."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced")


def replace_cmd(s, cmd, fn, nargs=1):
    out, i = [], 0
    pat = "\\" + cmd
    while True:
        k = s.find(pat, i)
        if k < 0 or (k + len(pat) < len(s) and s[k + len(pat)].isalpha()):
            if k < 0:
                out.append(s[i:]); break
            out.append(s[i:k + len(pat)]); i = k + len(pat); continue
        j = k + len(pat)
        while j < len(s) and s[j] == " ":
            j += 1
        if j >= len(s) or s[j] != "{":
            out.append(s[i:j]); i = j; continue
        args = []
        for _ in range(nargs):
            a, j = balanced(s, j)
            args.append(a)
            while nargs > 1 and j < len(s) and s[j] == " ":
                j += 1
        out.append(s[i:k]); out.append(fn(*args)); i = j
    return "".join(out)


SYM = {r"\mu": "μ", r"\sigma": "σ", r"\theta": "θ", r"\epsilon": "ε", r"\Pi": "Π", r"\sum": "Σ",
       r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥", r"\neq": "≠", r"\wedge": "∧", r"\rightarrow": "→",
       r"\Rightarrow": "⇒", r"\times": "×", r"\in": "∈", r"\cdot": "·", r"\approx": "≈", r"\int": "∫",
       r"\lVert": "‖", r"\rVert": "‖", r"\ldots": "…", r"\dots": "…", r"\mapsto": "↦", r"\log": "log",
       r"\min": "min", r"\max": "max", r"\arg": "arg ", r"\checkmark": "✓", r"\gets": "←", r"\pm": "±"}
SUB_A, SUB_B, SUP_A, SUP_B, B_A, B_B, I_A, I_B = "\x03\x04\x05\x06\x07\x08\x0e\x0f"


def math2text(m):
    m = re.sub(r"\\(left|right|big|Big)\b", "", m)
    m = m.replace(r"\!", "").replace(r"\,", " ").replace(r"\;", " ").replace(r"\qquad", "    ").replace(r"\quad", "  ")
    m = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}",
               lambda g: "{ " + "; ".join(r.replace("&", ", if ").strip() for r in g.group(1).split(r"\\") if r.strip()) + " }",
               m, flags=re.S)
    for c in ("operatorname", "mathrm", "text", "mathbf", "mathcal", "textbf"):
        m = replace_cmd(m, c, lambda a: a)
    m = replace_cmd(m, "frac", lambda a, b: f"({a})/({b})" if len(a) > 1 or len(b) > 1 else f"{a}/{b}", nargs=2)
    m = replace_cmd(m, "tfrac", lambda a, b: f"{a}/{b}", nargs=2)
    m = replace_cmd(m, "sqrt", lambda a: f"√({a})")
    m = replace_cmd(m, "tilde", lambda a: a + "\u0303")
    m = replace_cmd(m, "bar", lambda a: a + "\u0304")
    m = replace_cmd(m, "hat", lambda a: a + "\u0302")
    for k in sorted(SYM, key=len, reverse=True):
        m = re.sub(re.escape(k) + r"(?![A-Za-z])", SYM[k], m)
    m = m.replace(r"\{", "{").replace(r"\}", "}").replace(r"\%", "%")
    m = re.sub(r"_\{([^{}]*)\}", lambda g: SUB_A + g.group(1) + SUB_B, m)
    m = re.sub(r"\^\{([^{}]*)\}", lambda g: SUP_A + g.group(1) + SUP_B, m)
    m = re.sub(r"_(\\?[A-Za-z0-9])", lambda g: SUB_A + g.group(1) + SUB_B, m)
    m = re.sub(r"\^(\\?[A-Za-z0-9'])", lambda g: SUP_A + g.group(1) + SUP_B, m)
    m = m.replace("{", "").replace("}", "").replace("~", " ")
    return re.sub(r"[ ]{2,}", " ", m).strip()


REF = {}       # label -> thesis number text
CITE = {}      # bib key -> number


def tex2text(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = s.replace(r"\c{S}", "Ş")
    s = re.sub(r"\s*\\cite\{([^}]*)\}", lambda g: " [" + ", ".join(str(CITE.setdefault(k.strip(), len(CITE) + 1))
                                                              for k in g.group(1).split(",")) + "]", s)
    s = re.sub(r"\s*\(Fig\.~\\ref\{fig:zeroday\}\)", "", s)
    s = re.sub(r"Fig\.~\\ref\{([^}]*)\}", lambda g: "Figure " + REF.get(g.group(1), "?"), s)
    s = re.sub(r"Table~\\ref\{([^}]*)\}", lambda g: "Table " + REF.get(g.group(1), "?"), s)
    s = re.sub(r"Algorithm~\\ref\{([^}]*)\}", lambda g: "Algorithm " + REF.get(g.group(1), "?"), s)
    s = re.sub(r"Section~\\ref\{([^}]*)\}", lambda g: REF.get(g.group(1), "?"), s)
    s = re.sub(r"Eq\.~\\ref\{([^}]*)\}", lambda g: "Eq. " + REF.get(g.group(1), "?"), s)
    s = re.sub(r"\\ref\{([^}]*)\}", lambda g: REF.get(g.group(1), "?"), s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\$([^$]+)\$", lambda g: I_A + math2text(g.group(1)) + I_B, s)
    s = replace_cmd(s, "textbf", lambda a: B_A + a + B_B)
    s = replace_cmd(s, "textit", lambda a: I_A + a + I_B)
    s = replace_cmd(s, "emph", lambda a: I_A + a + I_B)
    s = replace_cmd(s, "textcolor", lambda a, b: "", nargs=2)   # guide notes in red are not part of the report
    for c in ("texttt", "url"):
        s = replace_cmd(s, c, lambda a: a)
    s = s.replace("``", "“").replace("''", "”").replace("---", "—").replace("--", "–").replace("~", " ")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_").replace(r"\#", "#")
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s).replace("{", "").replace("}", "")
    s = s.replace("this paper", "this work").replace("This paper", "This work").replace("the paper", "the work")
    return re.sub(r"\s+", " ", s).strip()


def runs_of(text):
    """Split marker-coded text into (text, bold, italic, sub, sup) runs."""
    out, b, it, sub, sup, buf = [], False, False, False, False, ""
    for ch in text:
        if ch in (SUB_A, SUB_B, SUP_A, SUP_B, B_A, B_B, I_A, I_B):
            if buf:
                out.append((buf, b, it, sub, sup)); buf = ""
            b = {B_A: True, B_B: False}.get(ch, b); it = {I_A: True, I_B: False}.get(ch, it)
            sub = {SUB_A: True, SUB_B: False}.get(ch, sub); sup = {SUP_A: True, SUP_B: False}.get(ch, sup)
        else:
            buf += ch
    if buf:
        out.append((buf, b, it, sub, sup))
    return out


# ------------------------------------------------------------------ split the paper into sections
def env_blocks(body):
    """Turn a LaTeX section body into blocks: (kind, data)."""
    body = re.sub(r"(?m)^[ \t]*%.*\n?", "", body)
    blocks, i = [], 0
    pat = re.compile(r"\\begin\{(figure|table|equation|enumerate|algorithm)\}|\\unhead\{")
    while True:
        m = pat.search(body, i)
        text = body[i:m.start() if m else len(body)]
        for para in re.split(r"\n\s*\n", text):
            if para.strip() and not para.strip().startswith("%"):
                blocks.append(("p", para))
        if not m:
            break
        if m.group(0).startswith("\\unhead"):
            head, j = balanced(body, m.end() - 1)
            blocks.append(("unhead", head)); i = j; continue
        env = m.group(1)
        end = body.index("\\end{%s}" % env, m.end())
        blocks.append((env, body[m.end():end])); i = end + len("\\end{%s}" % env)
    return blocks


def sections(tex):
    doc = tex.split("\\begin{document}")[1]
    parts = re.split(r"(\\(?:sub)?section\*?\{[^}]*\}(?:\\label\{[^}]*\})?)", doc)
    out, cur = {}, None
    for p in parts:
        m = re.match(r"\\((?:sub)?section)\*?\{([^}]*)\}(?:\\label\{([^}]*)\})?", p)
        if m:
            cur = m.group(2); out[cur] = {"label": m.group(3), "body": ""}
        elif cur:
            out[cur]["body"] += p
    return out


SEC = sections(TEX)
ABSTRACT = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", TEX, re.S).group(1)


def sec(title):
    return env_blocks(SEC[title]["body"])


# ------------------------------------------------------------------ the thesis outline
# Each chapter: (title, [ (number-or-None, heading, blocks) ... ]) ; headings with 3 levels "4.1.2"
def custom(*paras):
    return [("p", p) for p in paras]


def items(*xs):
    return [("list", list(xs))]


lit = sec("Literature Survey")
iat = sec(next(k for k in SEC if k.startswith("Inter-Arrival Time Based Fuzzy Detection")))
k_ds = next(i for i, b in enumerate(iat) if b == ("unhead", "Dataset"))
k_wk = next(i for i, b in enumerate(iat) if b[0] == "unhead" and b[1].startswith("Working"))
intro = sec("Introduction")
intro = [b for b in intro if "rest of the paper is organised" not in b[1]]
contrib = sec("Contributions and Novelty")
novelty = ("p", r"\textbf{Novelty:} Traditional intrusion detection systems use traffic features that contain "
                r"sensitive information about the user to detect an attack. To overcome this, IATFCM uses the "
                r"inter-arrival time (IAT) of the packets to detect an attack while respecting the privacy of the "
                r"users. Most intrusion detection systems detect an attack but do not mitigate it; IATFCM adds a "
                r"mitigation engine (Module 3) that directs the user to the response for each type of attack.")
contrib = [b for b in contrib if not b[1].strip().startswith(r"\textbf{Novelty:}")] + [novelty]
abl = {k: sec(k) for k in ("Ablation Study", "Inputs and rules of Module 1", "Voting, zero-day check and quantization in Module 2",
                           "Escalation, verification and collateral damage in Module 3", "Gating by Module 1")}
res = {k: sec(k) for k in ("Results and Discussion", "Experimental setup", "Detection performance",
                           "Detection and recognition of unseen attacks", "Multiclass classification performance",
                           "Computational cost", "Mitigation performance", "Comparison with published results",
                           "Discussion and limitations")}

CHAPTERS = [
    ("INTRODUCTION", [
        (None, None, intro),
        ("1.1", "Objectives", custom("The objectives of this project are:") + items(
            "To detect anomalous IoT traffic windows without attack labels, using inter-arrival time statistics and a behaviour deviation learned only from benign traffic.",
            "To identify the attack type of a flagged window with a lightweight classifier, including an INT8-quantized model for constrained devices.",
            "To recognise attacks that were never seen in training as possible zero-day attacks instead of mislabelling them.",
            "To respond to each detected attack with an attack-specific mitigation plan and to verify that the plan worked.",
            "To keep the computation per window low by running the expensive stages only on suspicious traffic.")
         + custom("The main contributions of this work are:") + contrib),
        ("1.2", "Background and Literature Survey", lit[:-0 or None]),
        ("1.2.1", "Motivation", sec("Motivation")),
        ("1.3", "Organization of the Report", custom("The remaining chapters of the project report are described as follows:") + items(
            "Chapter 2 describes the proposed IATFCM system, the dataset, the working of its three modules and the software and hardware details.",
            "Chapter 3 analyses the computational cost of IATFCM and of the compared algorithms.",
            "Chapter 4 presents the ablation study and the results compared with existing algorithms.",
            "Chapter 5 concludes the report and outlines future work.",
            "Chapter 6 lists the main parts of the code.",
            "Chapter 7 gives the references.")),
    ]),
    ("IATFCM: PROPOSED SYSTEM", [
        (None, None, custom("This chapter describes the proposed system, the dataset, the working methodology of the three modules, and the software and hardware details.")),
        ("2.1", "Proposed System", iat[:k_ds] + [("figure", "WORKFLOW")] + [("algorithm", "ALGO")]),
        ("2.2", "Dataset", iat[k_ds + 1:k_wk]),
        ("2.3", "Working Methodology", [b for b in iat[k_wk + 1:] if b[0] not in ("figure", "algorithm")]),
        ("2.3.1", "Module 1: IAT-based fuzzy anomaly detection", sec("Module 1: IAT-based fuzzy anomaly detection")),
        ("2.3.2", "Module 2: quantized multiclass attack identification", sec("Module 2: quantized multiclass attack identification")),
        ("2.3.3", "Module 3: attack-specific mitigation and verification", sec("Module 3: attack-specific mitigation and verification")),
        ("2.4", "System Details", custom("This section describes the software and hardware details of the system.")),
        ("2.4.1", "Software Details", custom(
            "IATFCM is implemented in Python 3.14 with NumPy, pandas, scikit-learn and XGBoost. The code is organised in one package (ids/) with a module for each stage: module1_detection.py contains the Mamdani fuzzy inference system written directly in NumPy, module2_classification.py the Random Forest, the INT8 network with integer-only matrix products and the zero-day check, and module3_mitigation.py the policy engine, the shape-based router and the simulated network controller. The mitigation policies are kept in an external JSON file (policies.json), so that attack classes and actions can be added without changing the code.",
            "pipeline.py connects the three modules into one stream processor, and the evaluation scripts (comparison.py, ablation.py and evaluate_module3.py) produce every number and figure of this report from the same code. A Streamlit web application (app.py) shows the three modules step by step: it streams traffic windows, displays the fuzzy rules that fired and the attack risk, the class votes and the zero-day score of Module 2, and the mitigation plan with the risk before and after each action. Automated tests (tests/test_pipeline.py) check the pipeline end to end.")),
        ("2.4.2", "Hardware Details", custom(
            "No special hardware is required. All experiments were run on a desktop CPU under Windows, and the reported latencies were measured there. The intended deployment is an IoT gateway that sees the traffic of the connected devices: Module 1 needs only the timing statistics of each window and a small benign reference set, the INT8 network of Module 2 needs 16.2 KB and integer arithmetic, so it suits microcontroller-class devices, and the larger Random Forest suits a gateway. The mitigation actions are issued to the network controller of the gateway, which is simulated in this work.")),
    ]),
    ("COST ANALYSIS", [
        (None, None, custom("As IATFCM is a software system, its cost is the computation and memory that it needs on the device. This chapter compares the latency per window and the model size of IATFCM with those of the compared algorithms.")),
        ("3.1", "Latency and model size of the compared algorithms", res["Computational cost"]),
    ]),
    ("RESULTS AND DISCUSSIONS", [
        ("4.1", "Ablation Study", abl["Ablation Study"]),
        ("4.1.1", "Inputs and rules of Module 1", abl["Inputs and rules of Module 1"]),
        ("4.1.2", "Voting, zero-day check and quantization in Module 2", abl["Voting, zero-day check and quantization in Module 2"]),
        ("4.1.3", "Escalation, verification and collateral damage in Module 3", abl["Escalation, verification and collateral damage in Module 3"]),
        ("4.1.4", "Gating by Module 1", abl["Gating by Module 1"]),
        ("4.2", "Experimental Setup", res["Results and Discussion"] + res["Experimental setup"]),
        ("4.3", "Detection Performance", res["Detection performance"]),
        ("4.4", "Detection and Recognition of Unseen Attacks", res["Detection and recognition of unseen attacks"]),
        ("4.5", "Multiclass Classification Performance", res["Multiclass classification performance"]),
        ("4.6", "Mitigation Performance", res["Mitigation performance"]),
        ("4.7", "Comparison with Published Results", res["Comparison with published results"]),
        ("4.8", "Discussion and Limitations", res["Discussion and limitations"]),
    ]),
    ("CONCLUSION AND FUTURE WORK", [
        ("5.1", "Conclusion", sec("Conclusion")),
        ("5.2", "Future Work", sec("Future Scope")),
    ]),
]

# Section labels of the paper -> numbers in the report (for "Section~\ref{...}")
REF.update({"sec:lit": "Section 1.2", "sec:iatfcm": "Chapter 2", "sec:m1": "Section 2.3.1", "sec:m2": "Section 2.3.2",
            "sec:m3": "Section 2.3.3", "sec:ablation": "Section 4.1", "sec:abl-m1": "Section 4.1.1",
            "sec:results": "Chapter 4", "sec:published": "Section 4.7", "sec:conclusion": "Chapter 5"})


# ------------------------------------------------------------------ numbering pass (figures, tables, equations)
def number_pass():
    figs, tabs = [], []
    for ci, (_, secs) in enumerate(CHAPTERS, 1):
        nf = nt = ne = 0
        for _, _, blocks in secs:
            for kind, data in blocks:
                if kind == "figure":
                    nf += 1
                    lab = "fig:workflow" if data == "WORKFLOW" else re.search(r"\\label\{([^}]*)\}", data).group(1)
                    REF[lab] = f"{ci}.{nf}"
                elif kind == "table":
                    nt += 1; REF[re.search(r"\\label\{([^}]*)\}", data).group(1)] = f"{ci}.{nt}"
                elif kind == "equation":
                    ne += 1
                    m = re.search(r"\\label\{([^}]*)\}", data)
                    if m:
                        REF[m.group(1)] = f"({ci}.{ne})"
                elif kind == "algorithm":
                    REF["alg:iatfcm"] = f"{ci}.1"
    REF["fig:workflow"] = REF.get("fig:workflow", "2.1")


number_pass()

# ------------------------------------------------------------------ document surgery
D = docx.Document(tpl)
body = D.element.body
P = D.paragraphs


def find(pred):
    return next(p for p in D.paragraphs if pred(p))


proto = {
    "chap_no": find(lambda p: p.text.strip() == "CHAPTER 1"),
    "chap_title": find(lambda p: p.text.strip() == "INTRODUCTION"),
    "section": find(lambda p: "Organization of the Report" in p.text and p.style.name == "Normal"),
    "body": find(lambda p: p.text.startswith("Automobiles have become")),
    "caption": find(lambda p: p.style.name == "Caption"),
    "list": find(lambda p: p.text.startswith("Chapter 2 contains")),
    "code": find(lambda p: p.text.startswith("import serial")),
    "ref": find(lambda p: p.text.startswith("[1] Jr-Jen")),
    "refs_head": find(lambda p: p.text.strip() == "REFERENCES"),
}
proto = {k: copy.deepcopy(v._p) for k, v in proto.items()}
start = find(lambda p: p.text.strip() == "CHAPTER 1")._p
bio = find(lambda p: p.text.strip() == "BIODATA")._p
anchor = bio.getprevious()          # the page break paragraph before BIODATA
while anchor is not None and 'w:type="page"' not in anchor.xml:
    anchor = anchor.getprevious()

# delete the sample chapters (CHAPTER 1 ... up to the page break before BIODATA)
el = start
while el is not None and el is not anchor:
    nxt = el.getnext()
    body.remove(el)
    el = nxt


def new_par(kind, before=None):
    el = copy.deepcopy(proto[kind])
    for child in list(el):
        if child.tag != qn("w:pPr"):
            el.remove(child)
    (before if before is not None else anchor).addprevious(el)
    return Paragraph(el, D._body)


def base_rpr(kind):
    r = proto[kind].find(qn("w:r"))
    return r.find(qn("w:rPr")) if r is not None else None


def add_text(par, text, kind, size=None, bold=None, italic=None):
    rpr = base_rpr(kind)
    for t, b, it, sub, sup in runs_of(text):
        run = par.add_run(t)
        if rpr is not None:
            run._r.insert(0, copy.deepcopy(rpr))
        if bold is not None or b:
            run.bold = True if b else bold
        if it or italic:
            run.italic = True
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True
        if size:
            run.font.size = Pt(size)
    return par


def para(text, kind="body", before=None, **kw):
    return add_text(new_par(kind, before), text, kind, **kw)


FIGS, TABS, TOC = [], [], []


def heading(number, title, level):
    if level == 1:
        p = para(number, "chap_no"); p.paragraph_format.page_break_before = True
        para(title, "chap_title")
    else:
        p = para(f"{number} {title}", "section")
        if level == 3:
            for r in p.runs:
                r.font.size = Pt(12)
    TOC.append((level, number, title))


def picture(path, width_in, caption_num, caption):
    p = new_par("body")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    c = para(f"Figure {caption_num} {caption}", "caption")
    FIGS.append((caption_num, caption))
    return c


def table(caption_num, caption, rows):
    c = para(f"Table {caption_num} {caption}", "caption")
    c.paragraph_format.keep_with_next = True
    TABS.append((caption_num, caption))
    t = D.add_table(rows=len(rows), cols=max(len(r) for r in rows))
    t.style = D.styles["Table Grid"]
    t.alignment = 1
    tw = t._tbl.tblPr.find(qn("w:tblW"))
    if tw is None:
        from docx.oxml import OxmlElement
        tw = OxmlElement("w:tblW"); t._tbl.tblPr.append(tw)
    tw.set(qn("w:type"), "pct"); tw.set(qn("w:w"), "5000")
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            cp = t.cell(i, j).paragraphs[0]
            add_text(cp, cell, "body", size=9.5, bold=(i == 0) or None)
            cp.paragraph_format.first_line_indent = Inches(0)
            cp.paragraph_format.line_spacing = 1.0
            cp.paragraph_format.space_after = Pt(0)
    ncol = max(len(r) for r in rows)
    lens = [max(min(len(re.sub(r"[\x00-\x1f]", "", r[j])) if j < len(r) else 0, 60) for r in rows) + 4 for j in range(ncol)]
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = Inches(6.4 * lens[j] / sum(lens))
    anchor.addprevious(t._tbl)
    para("", "body")


def tex_table(data, num):
    cap, _ = balanced(data, data.index("\\tbl{") + 4)
    tab = data[data.index("\\begin{tabular}"):data.index("\\end{tabular}")]
    tab = re.sub(r"^\\begin\{tabular\}\{[^}]*\}", "", tab)
    rows = []
    for line in re.split(r"\\\\", tab):
        line = re.sub(r"\\(toprule|midrule|bottomrule)", "", line).strip()
        if line:
            rows.append([tex2text(c) for c in re.split(r"(?<!\\)&", line)])
    table(num, tex2text(cap), rows)


def tex_figure(data, num):
    f = re.search(r"\\includegraphics(?:\[width=([0-9.]*)\\(?:linewidth|textwidth)\])?\{([^}]*)\}", data)
    cap, _ = balanced(data, data.index("\\caption{") + 8)
    frac = float(f.group(1) or 1) if f.group(1) else 1.0
    picture(FIG_DIR / f.group(2), 6.0 * frac, num, tex2text(cap))


def render_algorithm():
    """Algorithm 1 of the paper as numbered, indented lines (Input / Output / Steps)."""
    src = re.search(r"\\begin\{algorithmic\}\[1\](.*?)\\end\{algorithmic\}", TEX, re.S).group(1)
    c = para("Algorithm 2.1 The IATFCM algorithm", "body", bold=True)
    c.paragraph_format.keep_with_next = True
    depth, n = 0, 0
    for raw in src.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"\\(Require|Ensure|Step\{(\d)\}|State|While|EndWhile|If|Else|EndIf|For|EndFor|Comment)\s*(.*)", line)
        if not m:
            continue
        cmd, rest = m.group(1), m.group(3)
        comment = ""
        if "\\Comment{" in rest:
            k = rest.index("\\Comment{")
            comment, _ = balanced(rest, k + 8)
            rest = rest[:k]
        def arg(r):
            return balanced(r, r.index("{"))[0] if "{" in r and r.strip().startswith("{") else r
        if cmd in ("EndWhile", "EndIf", "EndFor"):
            depth -= 1
            text = {"EndWhile": "end while", "EndIf": "end if", "EndFor": "end for"}[cmd]
        elif cmd == "Require":
            text = B_A + "Input: " + B_B + tex2text(rest)
        elif cmd == "Ensure":
            text = B_A + "Output: " + B_B + tex2text(rest)
        elif cmd.startswith("Step"):
            text = B_A + f"Step {m.group(2)}: " + B_B + tex2text(rest)
        elif cmd == "While":
            text = B_A + "while " + B_B + tex2text(arg(rest)) + B_A + " do" + B_B
        elif cmd == "If":
            text = B_A + "if " + B_B + tex2text(arg(rest)) + B_A + " then" + B_B
        elif cmd == "For":
            text = B_A + "for " + B_B + tex2text(arg(rest)) + B_A + " do" + B_B
        elif cmd == "Else":
            depth -= 1; text = B_A + "else" + B_B
        else:
            text = tex2text(rest)
        if comment:
            text += "   " + I_A + "▷ " + tex2text(comment) + I_B
        if cmd not in ("Require", "Ensure"):
            n += 1
            text = f"{n:>2}:  " + "      " * max(depth, 0) + text
        p = para(text, "body", size=10.5)
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(1)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if cmd in ("While", "If", "For", "Else"):
            depth += 1
    para("", "body")


def render_blocks(blocks, ci, counters):
    for kind, data in blocks:
        if kind == "p":
            para(tex2text(data))
        elif kind == "list":
            for x in data:
                para(x, "list")
        elif kind == "unhead":
            para(tex2text(data), "body", bold=True)
        elif kind == "enumerate":
            for it in re.split(r"\\item\s*", data)[1:]:
                para(tex2text(it), "list")
        elif kind == "equation":
            counters["e"] += 1
            p = para(math2text(re.sub(r"\\label\{[^}]*\}", "", data)) + f"      ({ci}.{counters['e']})", "body")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Inches(0)
        elif kind == "figure":
            counters["f"] += 1
            if data == "WORKFLOW":
                picture(EXTRA_FIG / "workflow.png", 6.0, f"{ci}.{counters['f']}",
                        "Workflow of the IATFCM algorithm. Module 1 checks every window, only suspicious or attack windows reach Module 2, and Module 3 applies the policy-based or shape-based action and verifies it with Module 1.")
            else:
                tex_figure(data, f"{ci}.{counters['f']}")
        elif kind == "table":
            counters["t"] += 1
            tex_table(data, f"{ci}.{counters['t']}")
        elif kind == "algorithm":
            render_algorithm()


for ci, (ctitle, secs) in enumerate(CHAPTERS, 1):
    heading(f"CHAPTER {ci}", ctitle, 1)
    counters = {"f": 0, "t": 0, "e": 0}
    for number, title, blocks in secs:
        if number:
            heading(number, title, 2 if number.count(".") == 1 else 3)
        render_blocks(blocks, ci, counters)

# ---- Chapter 6: appendix with the main code
heading("CHAPTER 6", "APPENDIX", 1)
para("This appendix lists the central functions of the three modules. The complete implementation, including the training, evaluation and web application code, is in the project repository.")


def code_of(path, start_pat, stop_pat):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if re.search(start_pat, l))
    j = next((k for k in range(i + 1, len(lines)) if re.search(stop_pat, lines[k])), len(lines))
    return lines[i:j]


for title, path, a, b in [
        ("Module 1: Mamdani inference (ids/module1_detection.py)", "ids/module1_detection.py", r"def infer\(", r"^    def analyse_window"),
        ("Module 2: window classification with attack vote and zero-day check (ids/module2_classification.py)",
         "ids/module2_classification.py", r"def zero_day_score\(", r"^    def |^class |^def "),
        ("Module 3: execution and verification of a mitigation plan (ids/module3_mitigation.py)",
         "ids/module3_mitigation.py", r"def execute_and_verify\(", r"^    def |^class |^def ")]:
    para(title, "body", bold=True)
    lines = code_of(path, a, b)
    if "zero_day_score" in a:
        lines = code_of(path, a, r"^class |^def ") [:80]
    for l in lines:
        p = new_par("code"); add_text(p, l.replace("\t", "    ") or " ", "code", size=9)
        p.paragraph_format.space_after = Pt(0)

# ---- References
h = new_par("refs_head"); add_text(h, "REFERENCES", "refs_head")
h.paragraph_format.page_break_before = True
TOC.append((1, "7", "References"))
bib = dict(re.findall(r"\\bibitem\{([^}]*)\}\s*(.*?)(?=\n\\bibitem|\n\\end\{thebibliography\})", TEX, re.S))
for key, num in sorted(CITE.items(), key=lambda kv: kv[1]):
    para(f"[{num}] " + tex2text(bib[key]), "ref")

# ------------------------------------------------------------------ front matter
def set_par_text(p, old, new):
    for r in p.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            return True
    return False


def drop_empty_after(p, n):
    el = p._p.getnext()
    while n and el is not None and el.tag == qn("w:p") and not "".join(el.itertext()).strip()             and "w:drawing" not in el.xml and "w:sectPr" not in el.xml and 'w:type="page"' not in el.xml:
        nxt = el.getnext(); body.remove(el); el = nxt; n -= 1


for p in D.paragraphs:
    if p.text.strip() == "TITLE OF THE PROJECT":
        set_par_text(p, "TITLE OF THE PROJECT", TITLE.upper())
        for r in p.runs:
            r.font.size = Pt(14)
        drop_empty_after(p, 1)
    elif "TITLE OF THE PROJECT" in p.text:
        set_par_text(p, "TITLE OF THE PROJECT", TITLE)
        drop_empty_after(p, 2)

abs_head = find(lambda p: p.text.strip() == "ABSTRACT")
abs_par = find(lambda p: p.text.startswith("In this paper an efficient"))
for r in abs_par.runs:
    r._r.getparent().remove(r._r)
abs_text = tex2text(ABSTRACT)
cut = abs_text.index("On CICIoT2023")
second = copy.deepcopy(abs_par._p); abs_par._p.addnext(second)
kw = copy.deepcopy(abs_par._p); second.addnext(kw)
add_text(abs_par, abs_text[:cut].strip(), "body")
add_text(Paragraph(second, abs_par._parent), abs_text[cut:].strip(), "body")
add_text(Paragraph(kw, abs_par._parent), B_A + "Keywords: " + B_B + "IoT security; intrusion detection system; inter-arrival time; "
         "fuzzy logic; zero-day attack; INT8 quantization; attack mitigation; CICIoT2023", "body")

# Table of contents, list of tables, list of figures: rebuilt as tables in the template's layout
def pg(key):
    return str(PAGES.get(key, ""))


def front_table(after_el, header, rows, widths):
    t = D.add_table(rows=len(rows) + 1, cols=len(header))
    t.alignment = 1
    for j, h_ in enumerate(header):
        cp = t.cell(0, j).paragraphs[0]; add_text(cp, h_, "body", size=11, bold=True)
    for i, row in enumerate(rows, 1):
        for j, cell in enumerate(row):
            cp = t.cell(i, j).paragraphs[0]; add_text(cp, cell, "body", size=11)
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = Inches(widths[j])
            for cp in c.paragraphs:
                cp.paragraph_format.first_line_indent = Inches(0)
                cp.paragraph_format.line_spacing = 1.15
                cp.paragraph_format.space_after = Pt(2)
                if j in (0, len(header) - 1):
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    after_el.addnext(t._tbl)


toc_rows, n = [], 0
for name, key in (("Acknowledgement", "Acknowledgement"), ("Abstract", "Abstract"), ("List of Figures and Tables", "Lists")):
    n += 1; toc_rows.append([f"{n}.", "", name, pg(key)])
for level, number, title in TOC:
    if level == 1:
        n += 1
        cno = number.replace("CHAPTER ", "")
        toc_rows.append([f"{n}.", cno, title.title() if title.isupper() else title, pg(f"chap{cno}")])
    elif level == 2:
        toc_rows.append(["", number, title, pg(number)])
for t in list(D.tables)[:2]:
    t._tbl.getparent().remove(t._tbl)
toc_head = find(lambda p: p.text.strip() == "TABLE OF CONTENTS")
front_table(toc_head._p, ["S.No.", "Chapter", "Title", "Page Number"], toc_rows, [0.6, 0.8, 3.6, 1.0])

lot_head = find(lambda p: p.text.strip() == "List of Tables")
lof_head = find(lambda p: p.text.strip() == "List of Figures")
el = lot_head._p.getnext()
while el is not None and el is not lof_head._p:
    nxt = el.getnext(); body.remove(el); el = nxt
front_table(lot_head._p, ["Table No.", "Title", "Page No."],
            [[num, re.sub(r"\s*\(.*$", "", cap)[:90], pg("T" + num)] for num, cap in TABS], [0.9, 4.2, 0.9])
spacer = copy.deepcopy(proto["body"])
for c in list(spacer):
    if c.tag != qn("w:pPr"):
        spacer.remove(c)
lot_head._p.getnext().addnext(spacer)
# list of figures: everything after its heading up to CHAPTER 1 is the old list
el = lof_head._p.getnext()
first_chapter = find(lambda p: p.text.strip() == "CHAPTER 1")._p
while el is not None and el is not first_chapter:
    nxt = el.getnext()
    if el.tag in (qn("w:tbl"), qn("w:p")) and "w:sectPr" not in el.xml:
        body.remove(el)
    el = nxt


def short(cap):
    s = re.split(r"(?<=[a-z0-9)])[.;:] ", cap)[0]
    return s if len(s) <= 95 else s[:92] + "..."


front_table(lof_head._p, ["Figure No.", "Title", "Page No."],
            [[num, short(cap), pg("F" + num)] for num, cap in FIGS], [0.9, 4.2, 0.9])

D.core_properties.title = TITLE
D.save(out)
json.dump({"toc": TOC, "figs": FIGS, "tabs": TABS}, open(Path(out).with_suffix(".index.json"), "w"), indent=1)
print("saved", out, "|", len(FIGS), "figures,", len(TABS), "tables,", len(CITE), "references")
