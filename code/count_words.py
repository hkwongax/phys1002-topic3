#!/usr/bin/env python3
"""Reproducible LaTeX word and token counter for PHYS1002 Topic 3.

Run from the repository root:
    python3 code/count_words.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "manuscript" / "PHYS1002_Topic3_ApJ_Research_Paper.tex"


def strip_latex_to_words(text, keep_math_as_one=True):
    s = re.sub(r"(?<!\\)%.*", "", text)
    s = re.sub(r"\\begin\{(?:table|figure)\*?\}.*?\\end\{(?:table|figure)\*?\}", " ", s, flags=re.S)
    s = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", s, flags=re.S)
    s = re.sub(r"\\(?:section|subsection|subsubsection)\*?\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", " ", s)
    s = re.sub(r"\\label\{[^}]*\}", " ", s)
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\(?:cite[a-z]*|ref)\{[^}]*\}", " ", s)
    if keep_math_as_one:
        s = re.sub(r"\$[^$]+\$", " MATHTOKEN ", s)
    else:
        s = re.sub(r"\$[^$]+\$", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}$~\\]", " ", s)
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.'%]*", s)


def main():
    tex = TEX.read_text(encoding="utf-8")
    m_abs = re.search(r"\\textbf\{ABSTRACT\}\\par\\smallskip\\noindent\s*(.*?)\\par\\smallskip\\noindent", tex, re.S)
    abs_raw = m_abs.group(1) if m_abs else ""
    abs_words_math1 = strip_latex_to_words(abs_raw, keep_math_as_one=True)
    abs_words_nomath = strip_latex_to_words(abs_raw, keep_math_as_one=False)
    abs_plain = re.sub(r"\\(?:textit|textbf|mathrm|texttt)\{([^}]*)\}", r"\1", abs_raw)
    abs_plain = re.sub(r"\\,|~", " ", abs_plain)
    abs_plain = re.sub(r"[{}$\\]", "", abs_plain)
    abs_ws = abs_plain.split()

    s_intro = tex.split(r"\section{Introduction}")[1]
    main_part, rest = s_intro.split(r"\section*{Acknowledgments and AI Disclosure}")
    ack_part, app_rest = rest.split(r"\appendix")
    app_part = app_rest.split(r"\begin{thebibliography}")[0]

    n_eq = len(re.findall(r"\\begin\{equation\}", tex))
    n_fig = len(re.findall(r"\\begin\{figure\*?\}", tex))
    n_tab = len(re.findall(r"\\begin\{table\*?\}", tex))
    n_bib = len(re.findall(r"\\bibitem", tex))

    print("=== Reproducible Source Counts (PHYS1002_Topic3_ApJ_Research_Paper.tex) ===")
    print(f"Abstract (plain whitespace tokens):  {len(abs_ws)}  (AAS limit <= 250)")
    print(f"Abstract (prose words, math=1):      {len(abs_words_math1)}")
    print(f"Abstract (prose words, no math):     {len(abs_words_nomath)}")
    print(f"Main text Secs 1-7 (math=1 / no):    {len(strip_latex_to_words(main_part, True))} / {len(strip_latex_to_words(main_part, False))}")
    print(f"Acknowledgments (math=1):            {len(strip_latex_to_words(ack_part, True))}")
    print(f"Appendices A-B (math=1 / no):        {len(strip_latex_to_words(app_part, True))} / {len(strip_latex_to_words(app_part, False))}")
    print(f"Equations / Figures / Tables / Refs: {n_eq} / {n_fig} / {n_tab} / {n_bib}")


if __name__ == "__main__":
    main()
