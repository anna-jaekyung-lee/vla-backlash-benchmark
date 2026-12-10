"""Re-render the paper's figures as standalone PNGs (for the README, slides, posts).
The plotted values live in ../paper.tex (pgfplots coordinates); nothing is redrawn by hand.
Requires pdflatex (TeX Live with pgfplots) and pdftoppm (poppler-utils).
Usage: python3 export_figures.py"""
import os, re, subprocess, tempfile, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = open(os.path.join(HERE, "..", "paper.tex"), encoding="utf-8").read()

FIGS = {  # label in paper.tex -> (output name, title, subtitle)
    "fig:arch": ("fig0_arch", "Co-simulated joint-torque transmission model",
                 "Backlash is injected between the controller and the physics engine, not into the action space."),
    "fig:sweep": ("fig1_sweep", r"Success rate vs.\ imposed backlash",
                  r"GR00T N1.7 on LIBERO, 54 episodes per point, 95\% intervals. Any backlash drops success to a\\task-specific level; the size of the backlash makes no measurable difference after that."),
    "fig:ladder": ("fig2_ladder", "What predicts episode failure",
                   r"Held-out AUROC on the frozen confirmatory replicate. The imposed severity ($M_B$) is the weakest predictor;\\generic motion statistics alone come within 0.03 of the combined model."),
    "fig:prefix": ("fig3_prefix", "How early does execution state beat the severity label?",
                   r"AUROC gain of realized execution state over imposed severity, by how much of the episode\\the features see (confirmatory replicate, 95\% bootstrap CI)."),
}
PRE = r"""\documentclass[border=8pt]{standalone}
\usepackage{times}\usepackage{amsmath,amssymb}\usepackage{xcolor}
\usepackage{pgfplots}\pgfplotsset{compat=1.18}\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit}
\begin{document}\begin{minipage}{16cm}\begin{center}
{\large\bfseries %s}\\[2pt]{\footnotesize\color{black!55} %s}\\[8pt]
%s
\end{center}\end{minipage}\end{document}
"""

def tikz_for(label):
    figs = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", TEX, re.S)
    fig = next(f for f in figs if "\\label{%s}" % label in f)
    body = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", fig, re.S).group(0)
    # paper widths are relative to \linewidth; make them absolute for the standalone page
    body = body.replace("width=0.85\\linewidth", "width=15cm").replace("width=0.8\\linewidth", "width=14cm")
    return body.replace("width=\\linewidth", "width=16cm").replace("bar width=5pt", "bar width=13pt")

tmp = tempfile.mkdtemp()
try:
    for label, (name, title, sub) in FIGS.items():
        src = os.path.join(tmp, name + ".tex")
        open(src, "w", encoding="utf-8").write(PRE % (title, sub, tikz_for(label)))
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"],
                       cwd=tmp, check=True, capture_output=True)
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", name + ".pdf",
                        os.path.join(HERE, name)], cwd=tmp, check=True)
        print("wrote", name + ".png")
finally:
    shutil.rmtree(tmp)
