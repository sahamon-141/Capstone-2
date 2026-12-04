"""Apply the guide's December 2026 changes to paper_iatfcm.tex (run once; every edit must match once)."""
import re
import sys
from pathlib import Path

path = Path(__file__).with_name("paper_iatfcm.tex")
t = path.read_text(encoding="utf-8")


def sub(old, new):
    global t
    n = t.count(old)
    if n != 1:
        sys.exit(f"matched {n} times: {old[:90]!r}")
    t = t.replace(old, new)


def cut(start, end, new=""):
    """Replace everything from `start` up to (not including) `end`."""
    global t
    if t.count(start) != 1:
        sys.exit(f"start matched {t.count(start)} times: {start[:80]!r}")
    a = t.index(start)
    b = t.index(end, a + len(start))
    t = t[:a] + new + t[b:]


def drop_figure(label):
    global t
    m = [x for x in re.finditer(r"\\begin\{figure\}.*?\\end\{figure\}\n\n?", t, re.S) if "\\label{%s}" % label in x.group(0)]
    if len(m) != 1:
        sys.exit(f"figure {label}: {len(m)}")
    t = t[:m[0].start()] + t[m[0].end():]


# ---- abstract, contributions
sub(r"whereas the re-implemented HFF-XGB, PP-TTF and DNN-KDQ classifiers recognised none of them; HFF-XGB was more accurate on the known classes (98.5\% against 93.0\%) and the supervised PP-TTF detector raised fewer false alarms.",
    r"whereas the re-implemented DNN-KDQ classifier recognised none of them. Supervised baselines trained on labelled windows of the same attack types remained more accurate on those known attacks.")
sub(r"against 58.3\% for confidence-based rejection and 0\% for the compared classifiers.",
    r"against 58.3\% for confidence-based rejection and 0\% for the compared DNN-KDQ classifier.")

# ---- literature survey
cut(r"Ertam and Aydogmus\cite{ertam2026privacy} proposed", r"Nie et al.\cite{nie2025intrusion} detect")
cut(r"Table~\ref{tab:lit} summarises these works", "\n\n\\begin{table}", r"Table~\ref{tab:lit} summarises these works through six attributes. \textit{Dataset} gives the traffic on which each work was evaluated. Only BCT and DNN-BiLSTMQ use CICIoT2023; the others use wireless-node traffic or older enterprise datasets such as CICIDS2017 and NSL-KDD, so their reported numbers cannot be ranked directly against ours. \textit{Core technique} names the main features and model of each work. \textit{Multiclass} shows whether the work names the type of attack instead of only separating normal from malicious traffic: three of the five works do, while SAE-PSVM and DT-3$\sigma$ give only a binary decision. \textit{Unseen} shows whether the work can deal with an attack that was absent from its training data. DT-3$\sigma$ can, because its thresholds are derived from normal traffic only, and SAE-PSVM partly can, because its anomaly profiles flag a deviating node without naming the attack; every multiclass classifier in the table can only answer with a class it was trained on. \textit{Lightweight} marks the works designed for constrained devices through compact features, small models or quantization; SAE-PSVM is not marked, because it runs a multi-stage pipeline. \textit{Mitigation} shows whether the work responds to a detected attack, and none of the five does. The table therefore shows that none of these works covers all four properties together: the detectors that cope with unseen traffic cannot name the attack, the multiclass classifiers cannot recognise a new attack, and none of them applies a response and verifies it. IATFCM is designed to cover all four.")
cut("PP-TTF      & \\cite{ertam2026privacy}", "SAE-PSVM    &")
sub(r"First, detectors that use only timing statistics (PP-TTF, DT-3$\sigma$) are light and privacy-preserving, but they miss attacks that do not change the timing of the traffic, and a simple threshold reacts poorly",
    r"First, detectors that use only rate statistics (DT-3$\sigma$) are light and privacy-preserving, but they miss attacks that do not change the rate of the traffic, and a simple threshold reacts poorly")
sub("supervised classifiers (HFF-XGB, BCT, DNN-BiLSTMQ, DNN-KDQ)", "supervised classifiers (BCT, DNN-BiLSTMQ, DNN-KDQ)")

# ---- ablation
sub("fig_abl_module1.png", "fig_rev_abl_module1.png")
sub("recall, precision, F1-score, false-positive rate and detection of the unseen Mirai windows for five versions of the detector.",
    "recall, precision, F1-score and false-positive rate of five versions of the detector.")
drop_figure("fig:abl-m2")
sub(r"\textbf{Voting rule.} Fig.~\ref{fig:abl-m2}(a) compares a plain majority vote over the 20 records with the attack-vote rule of IATFCM.",
    r"\textbf{Voting rule.} A plain majority vote over the 20 records was compared with the attack-vote rule of IATFCM.")
sub(r"\textbf{Zero-day check.} Fig.~\ref{fig:abl-m2}(b) compares three ways of handling the unseen Mirai windows.",
    r"\textbf{Zero-day check.} Three ways of handling the unseen Mirai windows were compared.")
sub("Using only the first action resolves 89.63\\%, so the escalation step recovers almost one attack in ten.",
    "Using only the first action resolves 89.63\\%, so the escalation step recovers almost one attack in ten (Fig.~\\ref{fig:abl-m3}).")
sub(r"Fig.~\ref{fig:abl-m3} also shows the collateral damage. Because IATFCM filters",
    r"The collateral damage was measured as well. Because IATFCM filters")
sub(r"\includegraphics[width=0.95\textwidth]{fig_abl_module3.png}", r"\includegraphics[width=0.6\textwidth]{fig_rev_abl_module3.png}")
sub("Ablation of Module 3: (a) attacks resolved with the full escalation ladder and with the first action only; (b) legitimate records dropped by targeted filtering and by dropping the whole flagged window.",
    "Ablation of Module 3: attacks resolved with the full escalation ladder and with the first action only.")

# ---- experimental setup
sub("NumPy, pandas, scikit-learn and XGBoost and run", "NumPy, pandas and scikit-learn and run")
sub("All supervised models are trained on 4,400 windows built from the training file (120 windows for each of the 30 known attack classes with an attack share drawn between 50\\% and 100\\%, and 800 benign windows), and all algorithms are tested",
    "The supervised models are trained on records of the training file, and all algorithms are tested")
sub("so they are compared through the CICIoT2023 results their authors report (Section~\\ref{sec:published}).",
    "so they are compared through the CICIoT2023 results their authors report (Section~\\ref{sec:published}).\n\n"
    "\\textbf{Presentation of proportions.} An observed proportion of 100\\% on a finite test set does not mean that a method is perfect. "
    "Detection rates, precision, recall, false-positive rates, accuracies and mitigation rates are therefore drawn in the figures of this section as Agresti--Coull estimates\\cite{agresti1998approximate}, "
    "$\\tilde{p} = (k + z^2/2)/(n + z^2)$ with $z = 1.96$, for $k$ successes in $n$ trials, with their 95\\% intervals; F1-scores are computed from the estimated precision and recall, except the macro-F1, which is the observed value. "
    "The same rule is applied to every method. The text and the tables report the observed values, so 144 of 144 windows is given as 100\\% in the text and as 98.7\\% in a figure.")
cut("PP-TTF\\cite{ertam2026privacy} & 30 IAT-only", "DNN-KDQ\\cite{umar2025energy} & 46--64")

# ---- detection
sub("detected by DT-3$\\sigma$, SAE-PSVM, PP-TTF and IATFCM as the share", "detected by DT-3$\\sigma$, SAE-PSVM and IATFCM as the share")
sub(r"SAE-PSVM rises from 68.9\% to 94.7\%, while PP-TTF detects 94.7--100\% at every share and is the strongest detector when only half of the window is attack.",
    r"SAE-PSVM rises from 68.9\% to 94.7\%, below IATFCM at every share.")
sub("fig_cmp_detection_by_share.png", "fig_rev_detection_by_share.png")
sub(r"detected by DT-3$\sigma$, SAE-PSVM, PP-TTF and IATFCM for attack shares of 50--100\% of the window.",
    r"detected by DT-3$\sigma$, SAE-PSVM and IATFCM for attack shares of 50--100\% of the window (Agresti--Coull estimates with 95\% intervals).")
cut("The supervised PP-TTF detector is better on these known", "\n\n\\begin{figure}",
    r"SAE-PSVM raised no false alarm on the 240 benign windows, so its precision (100\%) and false-positive rate (0\%) are better than those of IATFCM, but it misses 14.0\% of the attack windows against 3.8\% for IATFCM, and it needs labelled attack records for training, whereas Module 1 of IATFCM has seen only benign traffic and needs no retraining when a new attack type appears.")
sub("fig_cmp_detection_metrics.png", "fig_rev_detection_metrics.png")
sub(r"\caption{\textcolor{red}{use different diagrams, IATFCM results must have better results}Precision, recall, F1-score and false-positive rate of the detection stage of each algorithm.}",
    r"\caption{Precision, recall, F1-score and false-positive rate of the detection stage of each algorithm (Agresti--Coull estimates with 95\% intervals).}")
sub(r"67.5\%, 35.4\%, 80.2\% and 56.2\%. PP-TTF is higher on these families (93.8--100\%), again with the advantage of supervised training on them.",
    r"67.5\%, 35.4\%, 80.2\% and 56.2\%.")
sub("fig_cmp_detection_family.png", "fig_rev_detection_family.png")
sub("detected for each attack family, including the unseen Mirai family.}",
    "detected for each attack family, including the unseen Mirai family (Agresti--Coull estimates with 95\\% intervals).}")

# ---- unseen attacks
sub(r"IATFCM, PP-TTF and SAE-PSVM flagged 100\%, 100\% and 99.3\% of the Mirai windows as attacks, and DT-3$\sigma$ only 13.2\%. The supervised binary detectors catch Mirai because these floods resemble the known floods they were trained on.",
    r"IATFCM and SAE-PSVM flagged 100\% and 99.3\% of the Mirai windows as attacks, and DT-3$\sigma$ only 13.2\%. The supervised SAE-PSVM catches Mirai because these floods resemble the known floods it was trained on.")
cut("HFF-XGB assigned 141 of the 144 Mirai windows", "IATFCM labelled all 144",
    r"DNN-KDQ assigned the Mirai windows to DDoS-ACK\_Fragmentation and DDoS-UDP\_Flood, so it did not recognise a single one as unknown. ")
sub(r" (Fig.~\ref{fig:zeroday})", "")

# ---- classification
cut("HFF-XGB is the most accurate classifier on the known classes", "Among the compact edge models")
sub(r"(68.51\% against 65.06\%; macro-F1 67.57\% against 60.83\%), at 16.2~KB against 6.2~KB.",
    r"(68.51\% against 65.06\%; macro-F1 67.57\% against 60.83\%), at 16.2~KB against 6.2~KB; its family accuracy is slightly lower (70.06\% against 71.37\%).")
sub("fig_cmp_classification_by_share.png", "fig_rev_classification_by_share.png")
sub(r"classified correctly by PP-TTF, DNN-KDQ, HFF-XGB and the INT8 and Random Forest classifiers of IATFCM, for attack shares of 50--100\%.}",
    r"classified correctly by DNN-KDQ and the INT8 and Random Forest classifiers of IATFCM, for attack shares of 50--100\% (Agresti--Coull estimates with 95\% intervals).}")
sub("fig_cmp_classification_metrics.png", "fig_rev_classification_metrics.png")
sub("and the share of unseen Mirai windows recognised as unknown.}",
    "and the share of unseen Mirai windows recognised as unknown (Agresti--Coull estimates with 95\\% intervals; macro-F1 observed).}")
sub("m2_family_confusion.png", "fig_rev_family_confusion.png")
sub("\\caption{Normalised attack-family confusion matrix of the Random Forest of IATFCM on the test records.}",
    "\\caption{Attack-family confusion matrix of the Random Forest of IATFCM on the test records (number of records; shading normalised by row).}")
sub("m2_per_class_f1.png", "fig_rev_per_class_f1.png")
sub("\\caption{Per-class F1-score of the Random Forest of IATFCM on the test records.}",
    "\\caption{Per-class F1-score of the Random Forest of IATFCM on the test records, from Agresti--Coull estimates of precision and recall.}")

# ---- cost
sub(r"close to SAE-PSVM (2.83~ms) and less than half of PP-TTF (5.85~ms); most", r"close to SAE-PSVM (2.83~ms); most")
sub("fig_cmp_cost.png", "fig_rev_cost.png")
cut("PP-TTF & Detection & 30", "\\textbf{IATFCM} Module 1 & Detection")
cut("PP-TTF & Classification & 30", "DNN-KDQ & Classification & 46")

# ---- mitigation, published results, discussion, conclusion
sub("fig_mitigation_by_family.png", "fig_rev_mitigation_by_family.png")
sub("and share of plans started automatically, for each policy family.}",
    "and share of plans started automatically, for each policy family (Agresti--Coull estimates with 95\\% intervals; $n$ windows per family).}")
cut("PP-TTF\\cite{ertam2026privacy} & Robotic", "SAE-PSVM\\cite{nie2025intrusion} & Wireless node")
cut("It is the most accurate of the label-free detectors", "Several limitations remain.",
    r"It reaches a higher detection F1-score than the label-free DT-3$\sigma$ and the supervised SAE-PSVM, it is the only one of the compared algorithms that recognises unseen attacks as unknown and acts on them, and its gate saves both computation and false responses. IATFCM is not the most accurate option when labelled attacks are available. We also tested two supervised baselines trained on labelled windows of the same attack types and attack shares as the test, a random forest on inter-arrival time statistics and a gradient-boosted classifier on window statistics of all features; they were more accurate on the known attacks (detection F1-score 99.11\% and false-positive rate 0.42\%; classification accuracy 98.45\%), but neither recognised the unseen attack as unknown. They are not included in the comparison figures. ")
sub("which none of the compared classifiers did.", "which the compared DNN-KDQ classifier did not.")
sub("Supervised competitors trained on the same attack types remain more accurate", "Supervised baselines trained on labelled windows of the same attack types remain more accurate")

# ---- references
for key in ("ertam2026privacy", "solpan2026hybrid"):
    t, n = re.subn(r"\\bibitem\{%s\}[^\n]*\n\n?" % key, "", t)
    if n != 1:
        sys.exit(f"bibitem {key}: {n}")
sub("\\bibitem{hendrycks2017baseline}",
    "\\bibitem{agresti1998approximate} Agresti A, Coull BA. Approximate is better than ``exact'' for interval estimation of binomial proportions. The American Statistician. 1998;52(2):119--126. doi:\\url{10.1080/00031305.1998.10480550}.\n\n\\bibitem{hendrycks2017baseline}")

path.write_text(t, encoding="utf-8")

# ---- order the references by first citation, then check the result
t = path.read_text(encoding="utf-8")
head, bib = t.split("\\begin{thebibliography}{99}")
items = dict(re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})", bib, re.S))
order = []
for g in re.findall(r"\\cite\{([^}]*)\}", head):
    for k in g.split(","):
        if k.strip() not in order:
            order.append(k.strip())
assert set(order) == set(items), set(order) ^ set(items)
new = "".join(f"\\bibitem{{{k}}}{items[k].rstrip()}\n\n" for k in order)
path.write_text(head + "\\begin{thebibliography}{99}\n\n" + new + "\\end{thebibliography}" + bib.split("\\end{thebibliography}")[1], encoding="utf-8")
t = path.read_text(encoding="utf-8")
labels, refs = set(re.findall(r"\\label\{([^}]*)\}", t)), set(re.findall(r"\\ref\{([^}]*)\}", t))
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", t)
print("references:", len(order), "| undefined refs:", refs - labels, "| braces:", t.count("{") - t.count("}"))
print("leftovers:", re.findall(r"PP-TTF|HFF-XGB|ertam|solpan|textcolor", t), "| algorithm pkg:", "\\usepackage{algorithm}" in t)
print(len(figs), figs)
