"""Read the printed page numbers of headings, figures and tables from a rendered thesis PDF.
    py -3.14 thesis/find_pages.py thesis.pdf thesis.index.json pages.json"""
import json
import re
import sys

import pymupdf

pdf, index, out = sys.argv[1:4]
idx = json.load(open(index, encoding="utf-8"))
d = pymupdf.open(pdf)
pages = []
for p in d:
    lines = [l.strip() for l in p.get_text().splitlines() if l.strip()]
    H = p.rect.height
    bottom = [b[4].strip() for b in p.get_text("blocks") if b[1] > 0.9 * H]
    foot = next((t for t in bottom if re.fullmatch(r"\d{1,3}|[ivxlc]{1,6}", t)), "")
    pages.append((lines, foot))


def first(pred, start=0):
    for i in range(start, len(pages)):
        if any(pred(l) for l in pages[i][0]):
            return i
    return None


res = {}
body_start = first(lambda l: l == "CHAPTER 1", 4) or 0
for key, txt in (("Acknowledgement", "ACKNOWLEDGEMENT"), ("Abstract", "ABSTRACT"), ("Lists", "List of Tables")):
    i = first(lambda l, t=txt: l == t)
    if i is not None:
        res[key] = pages[i][1]
for level, number, title in idx["toc"]:
    if level == 1:
        n = number.replace("CHAPTER ", "")
        i = first(lambda l, n=n: l == f"CHAPTER {n}", body_start) if n != "7" else first(lambda l: l == "REFERENCES", body_start)
        if i is not None:
            res[f"chap{n}"] = pages[i][1]
    else:
        i = first(lambda l, s=f"{number} {title}": l.startswith(s[:40]), body_start)
        if i is not None:
            res[number] = pages[i][1]
for num, _ in idx["figs"]:
    i = first(lambda l, n=num: l.startswith(f"Figure {n} "), body_start)
    if i is not None:
        res["F" + num] = pages[i][1]
for num, _ in idx["tabs"]:
    i = first(lambda l, n=num: l.startswith(f"Table {n} "), body_start)
    if i is not None:
        res["T" + num] = pages[i][1]
json.dump(res, open(out, "w"), indent=1)
missing = [k for k in ([f"F{n}" for n, _ in idx["figs"]] + [f"T{n}" for n, _ in idx["tabs"]]) if k not in res]
print(len(res), "page numbers; missing:", missing)
