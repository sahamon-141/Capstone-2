"""
Figures of the guide-requested revision of the paper.

    python -m ids.paper_revision_figures      (after ids.comparison, ids.ablation, ids.evaluate_module3)

Proportions are drawn as Agresti-Coull estimates (k + z^2/2) / (n + z^2), z = 1.96, with their 95%
intervals. The same rule is applied to every method, so a perfect count such as 144 of 144 appears as
98.7% instead of 100%. The observed values are kept in the text and tables and are never changed.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ids.config import FAMILY_OF, HELD_OUT_CLASSES, METRICS_DIR
from ids.module2_classification import FEATURES
from ids.pipeline import IDSPipeline

Z = 1.96
BLUE, ORANGE, YELLOW, LIGHT, GREEN, GREY = "#4472c4", "#ed7d31", "#ffc000", "#a9d18e", "#70ad47", "#a5a5a5"


def ac(k, n):
    """Agresti-Coull estimate and 95% half-width, in percent."""
    nt = n + Z * Z
    p = (k + Z * Z / 2) / nt
    return 100 * p, 100 * Z * np.sqrt(p * (1 - p) / nt)


def f1(p, r):
    return 2 * p * r / max(p + r, 1e-12)


def grouped(ax, groups, series, colors, ylabel, labels=False, ylim=(0, 112)):
    """series: name -> list of (value, half width or None)."""
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series.items()):
        v = np.array([a for a, _ in vals]); e = np.array([b or 0 for _, b in vals])
        lo, hi = np.minimum(e, v), np.minimum(e, 100 - v)          # an interval cannot leave 0-100
        pos = x + (i - (n - 1) / 2) * w
        ax.bar(pos, v, w, label=name, color=colors[i], edgecolor="white", lw=0.5,
               yerr=[lo, hi], error_kw={"lw": 0.8, "capsize": 2, "ecolor": "#404040"})
        if labels:
            for a, b, h in zip(pos, v, hi):
                ax.text(a, b + h + 1.2, f"{b:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x, groups); ax.set_ylabel(ylabel); ax.set_ylim(*ylim); ax.set_yticks(range(0, 100, 20))
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)


def save(fig, name):
    fig.tight_layout(); fig.savefig(METRICS_DIR / name, dpi=170); plt.close(fig)


def main():
    d = pd.read_csv(METRICS_DIR / "comparison_per_window.csv")
    C = json.loads((METRICS_DIR / "comparison_metrics.json").read_text())
    A = json.loads((METRICS_DIR / "ablation_metrics.json").read_text())
    att, ben = d[d.attack], d[~d.attack]
    shares = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    share_lbl = [f"{int(100 * s)}%" for s in shares]
    count = lambda s: (int(s.astype(bool).sum()), len(s))

    # ---------------- detection
    det = {"DT-3σ": "DT-3sigma", "SAE-PSVM": "SAE-PSVM", "IATFCM": "IATFCM"}
    dc = [BLUE, ORANGE, GREEN]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    grouped(ax, share_lbl, {n: [ac(*count(att[att.share == s][m])) for s in shares] for n, m in det.items()}, dc,
            "Attack windows detected (%)")
    ax.set_xlabel("Share of attack records in the window")
    save(fig, "fig_rev_detection_by_share.png")

    ser = {}
    for n, m in det.items():
        tp, fp = int(att[m].astype(bool).sum()), int(ben[m].astype(bool).sum())
        p, r = ac(tp, tp + fp), ac(tp, len(att))
        ser[n] = [p, r, (f1(p[0], r[0]), None), ac(fp, len(ben))]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    grouped(ax, ["Precision", "Recall", "F1-score", "False-positive rate"], ser, dc, "%", labels=True)
    save(fig, "fig_rev_detection_metrics.png")

    fams = ["DDoS", "DoS", "Recon", "Spoofing", "Web", "BruteForce", "Mirai"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    grouped(ax, fams[:5] + ["Brute force", "Mirai\n(unseen)"],
            {n: [ac(*count(att[att.family == f][m])) for f in fams] for n, m in det.items()}, dc,
            "Attack windows detected (%)")
    save(fig, "fig_rev_detection_family.png")

    # ---------------- classification
    cls = {"DNN-KDQ": "DNN-KDQ", "IATFCM (INT8)": "IATFCM-INT8", "IATFCM (RF)": "IATFCM-RF"}
    cc = [YELLOW, LIGHT, GREEN]
    kn = d[~d.held_out]; ka = kn[kn.attack]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    grouped(ax, share_lbl, {n: [ac(*count((ka[m] == ka.label)[ka.share == s])) for s in shares] for n, m in cls.items()},
            cc, "Windows classified correctly (%)")
    ax.set_xlabel("Share of attack records in the window")
    save(fig, "fig_rev_classification_by_share.png")
    ser = {}
    for n, m in cls.items():
        fam = kn[m].astype(str).map(lambda c: FAMILY_OF.get(c, "Unknown"))
        ser[n] = [ac(*count(kn[m] == kn.label)), (100 * C["classification"][m]["macro_f1"], None),
                  ac(*count(fam == kn.family)), ac(*count(d[d.held_out][m].astype(str).str.startswith("Unknown")))]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    grouped(ax, ["Accuracy", "Macro-F1", "Family accuracy", "Unseen Mirai\nflagged unknown"], ser, cc, "%", labels=True)
    save(fig, "fig_rev_classification_metrics.png")

    # ---------------- cost (measured values, no proportions)
    R = C["resources"]
    order = ["DT-3sigma", "SAE-PSVM", "IATFCM", "DNN-KDQ", "IATFCM-INT8", "IATFCM-RF"]
    names = ["DT-3σ", "SAE-PSVM", "IATFCM\nModule 1", "DNN-KDQ", "IATFCM\nINT8", "IATFCM\nRF"]
    cols = [BLUE, ORANGE, GREEN, YELLOW, LIGHT, GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, key, lab, t in ((axes[0], "latency_ms", "ms per window (20 records)", "(a) Inference latency"),
                           (axes[1], "size_kb", "KB (log scale)", "(b) Model size")):
        a.bar(names, [R[m][key] for m in order], color=cols)
        a.set_ylabel(lab); a.set_title(t, fontsize=10); a.axvline(2.5, color="k", lw=0.8, ls=":")
        a.tick_params(axis="x", labelsize=8); a.grid(axis="y", alpha=0.3); a.set_axisbelow(True)
    axes[1].set_yscale("log")
    save(fig, "fig_rev_cost.png")

    # ---------------- ablation of Modules 1 and 3 (observed values; none of them is 100%)
    m1 = A["A_module1"]
    short = ["Timing only (mean rate)", "Timing only (median rate)", "B alone", "Timing + B (original R13)", "IATFCM (full)"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    grouped(ax, ["Recall", "Precision", "F1-score", "FPR"],
            {s: [(100 * m1[v][k], None) for k in ("recall", "precision", "f1", "fpr")] for s, v in zip(short, m1)},
            [GREY, BLUE, YELLOW, ORANGE, GREEN], "%", labels=True)
    save(fig, "fig_rev_abl_module1.png")
    c = A["C_module3"]
    v = [100 * c["Full (escalation + verification)"]["resolved"], 100 * c["No escalation (first action only)"]["resolved"]]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for b, val in zip(ax.bar(["Full ladder +\nverification (ours)", "First action only\n(no escalation)"], v, color=[GREEN, GREY], width=0.55), v):
        ax.text(b.get_x() + b.get_width() / 2, val + 1, f"{val:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 112); ax.set_yticks(range(0, 100, 20)); ax.set_ylabel("Attacks resolved (%)")
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    save(fig, "fig_rev_abl_module3.png")

    # ---------------- mitigation per policy family (645-window evaluation)
    m3 = pd.read_csv(METRICS_DIR / "module3_per_window.csv")
    m3 = m3[(m3.scenario == "coverage") & m3.m3.astype(bool)]
    g = m3.groupby("policy_family").agg(n=("resolved", "size"), res=("resolved", lambda s: int(s.astype(bool).sum())),
                                        auto=("auto", lambda s: int(s.astype(bool).sum())))
    g["e"] = [ac(k, n)[0] for k, n in zip(g.res, g.n)]
    g = g.sort_values("e")
    fig, ax = plt.subplots(figsize=(8, 4.6)); yy = np.arange(len(g))
    for off, col, lab, color in ((-.2, "res", "resolved (risk < 0.35)", "#16a34a"), (.2, "auto", "started automatically", "#3b82f6")):
        est = [ac(k, n) if k else (0, 0) for k, n in zip(g[col], g.n)]     # families that always wait stay empty
        val = np.array([a for a, _ in est]); e = np.array([b for _, b in est])
        ax.barh(yy + off, val, .4, label=lab, color=color,
                xerr=[np.minimum(e, val), np.minimum(e, 100 - val)], error_kw={"lw": 0.8, "capsize": 2, "ecolor": "#404040"})
    ax.set_yticks(yy, [f"{f.replace('_', ' ')} (n = {n})" for f, n in zip(g.index, g.n)])
    ax.set_xlim(0, 104); ax.set_xticks(range(0, 100, 20)); ax.set_xlabel("%")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    save(fig, "fig_rev_mitigation_by_family.png")

    # ---------------- Module 2 at record level
    P = IDSPipeline()
    te = P.test[~P.test.label.isin(HELD_OUT_CLASSES)]
    y, yp = te.label.to_numpy(), P.m2.rf.predict(te[FEATURES].to_numpy(float))
    print("record accuracy %.4f on %d records (paper: 0.9085 on 32,687)" % ((y == yp).mean(), len(y)))
    fy, fp_ = pd.Series(y).map(FAMILY_OF), pd.Series(yp).map(FAMILY_OF)
    fl = sorted(fy.unique())
    cm = pd.crosstab(fy, fp_).reindex(index=fl, columns=fl, fill_value=0).to_numpy()
    shade = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(fl)):
        for j in range(len(fl)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=9, color="white" if shade[i, j] > .5 else "#202020")
    ax.set_xticks(range(len(fl)), fl, rotation=30); ax.set_yticks(range(len(fl)), fl)
    ax.set_xlabel("Predicted family"); ax.set_ylabel("True family")
    save(fig, "fig_rev_family_confusion.png")
    rows = []
    for k in sorted(set(y)):
        tp = int(((y == k) & (yp == k)).sum())
        rows.append((k, f1(ac(tp, max(int((yp == k).sum()), 1))[0], ac(tp, int((y == k).sum()))[0]) / 100))
    rows.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh([a for a, _ in rows], [b for _, b in rows], color="#3b82f6")
    ax.set_xlim(0, 1.04); ax.set_xticks([0, .2, .4, .6, .8]); ax.set_xlabel("F1-score (from Agresti-Coull precision and recall)")
    ax.margins(y=0.01)
    save(fig, "fig_rev_per_class_f1.png")
    print(g[["n", "res", "auto"]].to_string())


if __name__ == "__main__":
    main()
