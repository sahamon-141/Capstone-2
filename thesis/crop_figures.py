"""Crop the TikZ workflow figure and Algorithm 1 out of the compiled paper PDF.
    py -3.14 thesis/crop_figures.py paper.pdf thesis/figs"""
import sys
from pathlib import Path

import pymupdf

pdf, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d = pymupdf.open(pdf)
Z = pymupdf.Matrix(3, 3)
for page in d:
    cap = page.search_for("Workflow of the IATFCM algorithm")
    if cap:
        lab = page.search_for("Module 1: IAT-based fuzzy anomaly detection")
        top = lab[0].y0 - 8
        clip = pymupdf.Rect(page.rect.x0 + 30, max(top, 0), page.rect.x1 - 30, cap[0].y0 - 4)
        page.get_pixmap(matrix=Z, clip=clip).save(out / "workflow.png"); print("workflow on page", page.number + 1, clip)
    a = page.search_for("Algorithm 1")
    if a:
        end = page.search_for("end while")
        y1 = end[-1].y1 + 4 if end else page.rect.y1 - 60
        clip = pymupdf.Rect(page.rect.x0 + 40, a[0].y0 - 6, page.rect.x1 - 40, y1)
        page.get_pixmap(matrix=Z, clip=clip).save(out / "algorithm.png"); print("algorithm on page", page.number + 1, clip, bool(end))
