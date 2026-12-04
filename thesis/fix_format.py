"""Normalise alignment, indentation and spacing of the edited thesis, keeping its text.
    py -3.14 thesis/fix_format.py IN.docx OUT.docx [pages.json]"""
import json
import re
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

src, out = sys.argv[1], sys.argv[2]
PAGES = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
D = docx.Document(src)
body = D.element.body


def fmt(p, align=None, first=None, left=None, before=None, after=None, spacing=None, keep=None):
    f = p.paragraph_format
    if align is not None:
        p.alignment = align
    if first is not None:
        f.first_line_indent = first
    if left is not None:
        f.left_indent = left
    if before is not None:
        f.space_before = Pt(before)
    if after is not None:
        f.space_after = Pt(after)
    if spacing is not None:
        f.line_spacing = spacing
    if keep is not None:
        f.keep_with_next = keep


paras = D.paragraphs
idx = {id(p._p): i for i, p in enumerate(paras)}
txt = lambda p: p.text.strip()
first_chapter = next(i for i, p in enumerate(paras) if txt(p) == "CHAPTER 1")
refs_at = next(i for i, p in enumerate(paras) if txt(p) == "REFERENCES" and i > first_chapter)
bio_at = next(i for i, p in enumerate(paras) if txt(p) == "BIODATA")

# ------------------------------------------------------------------ front matter
for i, p in enumerate(paras[:first_chapter]):
    t = txt(p)
    if t.startswith("This is to certify"):
        fmt(p, align=AL.JUSTIFY, first=Inches(0), spacing=1.15)
    elif t.startswith(("We would like", "We are deeply", "We express our", "We are profoundly", "We would also", "Finally, we")):
        fmt(p, align=AL.JUSTIFY, first=Inches(0), spacing=1.5, after=6)
    elif t == "Guide" or t.startswith("Guide"):
        for r in p.runs:
            r.text = r.text.rstrip("\t ")
        fmt(p, align=AL.RIGHT)
    elif re.search(r"–\s*23B", t) or t == "Project Team Members:":
        fmt(p, align=AL.LEFT, first=Inches(0), left=Inches(0.5) if "–" in t else Inches(0), after=0, spacing=1.15)
    elif i > 0 and paras[i - 1].text.strip() == "ABSTRACT" or t.startswith("On CICIoT2023") or t.startswith("Keywords"):
        fmt(p, align=AL.JUSTIFY, first=Inches(0.5) if not t.startswith("Keywords") else Inches(0), spacing=1.5, after=6)

# team members: one paragraph per member (the last one shares a line break with the previous)
import copy
for p in paras[:first_chapter]:
    if re.search(r"–\s*23B", p.text) and chr(10) in p.text:
        lines = [l for l in p.text.split(chr(10)) if l.strip()]
        runs = p.runs
        runs[0].text = lines[0]
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        for br in p._p.findall(".//" + qn("w:br")):
            br.getparent().remove(br)
        prev = p._p
        for l in lines[1:]:
            new = copy.deepcopy(p._p)
            prev.addnext(new); prev = new
            Paragraph(new, p._parent).runs[0].text = l

# table of contents heading must stand above its table
toc_head = next(p for p in D.paragraphs if txt(p) == "TABLE OF CONTENTS")
el = toc_head._p.getprevious()
while el is not None and el.tag != qn("w:tbl"):
    el = el.getprevious()
if el is not None and toc_head._p.getprevious() is not None:
    # the TOC table sits right before the heading: move the heading in front of it
    prev = el
    nxt = toc_head._p.getnext()
    if prev.getnext() is toc_head._p or (prev.getnext() is not None and not "".join(prev.getnext().itertext()).strip()):
        prev.addprevious(toc_head._p)
fmt(toc_head, align=AL.CENTER, after=12, keep=True)

# ------------------------------------------------------------------ chapters
paras = D.paragraphs
first_chapter = next(i for i, p in enumerate(paras) if txt(p) == "CHAPTER 1")
refs_at = next(i for i, p in enumerate(paras) if txt(p) == "REFERENCES" and i > first_chapter)
bio_at = next(i for i, p in enumerate(paras) if txt(p) == "BIODATA")
in_code = False
for i in range(first_chapter, bio_at):
    p = paras[i]
    t = txt(p)
    style = p.style.name
    has_img = bool(p._p.findall(".//" + qn("w:drawing")))
    if re.fullmatch(r"CHAPTER \d+", t):
        fmt(p, align=AL.CENTER, first=Inches(0), left=Inches(0), before=0, after=0, keep=True)
        p.paragraph_format.page_break_before = True
        title = paras[i + 1]
        fmt(title, align=AL.CENTER, first=Inches(0), left=Inches(0), before=0, after=18, keep=True)
    elif i > 0 and re.fullmatch(r"CHAPTER \d+", txt(paras[i - 1])):
        continue
    elif t == "REFERENCES":
        fmt(p, align=AL.CENTER, first=Inches(0), after=12)
    elif i > refs_at and re.match(r"\[\d+\]", t):
        fmt(p, align=AL.JUSTIFY, first=Inches(-0.4), left=Inches(0.4), after=6, spacing=1.15)
    elif style == "Plain Text":
        fmt(p, align=AL.LEFT, first=Inches(0), left=Inches(0.3), before=0, after=0, spacing=1.0)
    elif re.match(r"\d+\.\d+(\.\d+)? \S", t) and all(r.bold for r in p.runs if r.text.strip()):
        lvl3 = t.split(" ")[0].count(".") == 2
        fmt(p, align=AL.LEFT, first=Inches(0), left=Inches(0), before=12 if not lvl3 else 10, after=6, keep=True)
    elif has_img:
        fmt(p, align=AL.CENTER, first=Inches(0), left=Inches(0), before=6, after=4, keep=True)
    elif style == "Caption" or re.match(r"(Figure|Table) \d+\.\d+ ", t):
        is_table = t.startswith("Table")
        fmt(p, align=AL.CENTER, first=Inches(0), left=Inches(0), before=6 if is_table else 2,
            after=4 if is_table else 12, keep=is_table, spacing=1.0)
    elif t.startswith("Algorithm 2.1"):
        fmt(p, align=AL.LEFT, first=Inches(0), left=Inches(0.3), before=6, after=4, keep=True)
    elif re.match(r"(\d+:\s|Input:|Output:)", t):
        fmt(p, align=AL.LEFT, first=Inches(0), left=Inches(0.3), after=1, spacing=1.0)
    elif style.startswith("List"):
        fmt(p, align=AL.JUSTIFY, first=Inches(-0.25), left=Inches(0.75), after=4, spacing=1.5)
    elif p.alignment == AL.CENTER and re.search(r"\(\d+\.\d+\)\s*$", t):            # display equation
        fmt(p, align=AL.CENTER, first=Inches(0), left=Inches(0), before=4, after=8, spacing=1.15)
    elif t and all(r.bold for r in p.runs if r.text.strip()) and len(t) < 140:    # bold run-in heading
        fmt(p, align=AL.LEFT, first=Inches(0), left=Inches(0), before=8, after=4, keep=True)
    elif t:
        fmt(p, align=AL.JUSTIFY, first=Inches(0.5), left=Inches(0), before=0, after=6, spacing=1.5)
    else:                                                                             # empty spacer
        fmt(p, first=Inches(0), left=Inches(0), before=0, after=0, spacing=1.0)

# tables in the body: cells without indents, compact spacing, table centred
from docx.oxml import OxmlElement
for t in D.tables:
    n = len(t.rows)
    for ri, row in enumerate(t.rows):
        trpr = row._tr.get_or_add_trPr()
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0 and trpr.find(qn("w:tblHeader")) is None:
            trpr.append(OxmlElement("w:tblHeader"))        # repeat the header row on a new page
        for c in row.cells:
            for cp in c.paragraphs:
                # keep short tables together with their caption; long ones may break between rows
                fmt(cp, first=Inches(0), left=Inches(0), before=1, after=1, spacing=1.0,
                    keep=(ri < n - 1) and n <= 16)

# ------------------------------------------------------------------ page numbers of TOC / lists
if PAGES:
    tables = D.tables
    for t in tables:
        head = [c.text.strip() for c in t.rows[0].cells]
        if head[:2] == ["S.No.", "Chapter"]:
            chap = None
            for row in t.rows[1:]:
                cells = row.cells
                sno, ch, title = cells[0].text.strip(), cells[1].text.strip(), cells[2].text.strip()
                key = {"Acknowledgement": "Acknowledgement", "Abstract": "Abstract",
                       "List of Figures and Tables": "Lists"}.get(title)
                if key is None and ch:
                    key = f"chap{ch}" if sno else ch
                val = PAGES.get(key, "")
                cell = cells[3]
                for r in cell.paragraphs[0].runs[1:]:
                    r._r.getparent().remove(r._r)
                if cell.paragraphs[0].runs:
                    cell.paragraphs[0].runs[0].text = str(val)
                else:
                    cell.paragraphs[0].add_run(str(val))
        elif head[0] in ("Table No.", "Figure No."):
            pre = "T" if head[0].startswith("Table") else "F"
            for row in t.rows[1:]:
                num = row.cells[0].text.strip()
                cell = row.cells[2]
                runs = cell.paragraphs[0].runs
                for r in runs[1:]:
                    r._r.getparent().remove(r._r)
                if runs:
                    runs[0].text = str(PAGES.get(pre + num, ""))

D.save(out)
print("saved", out)
