"""Count specific manuscript components with a documented, deterministic convention."""
import argparse
from pathlib import Path
import re

from pypdf import PdfReader

MANUSCRIPT = Path(__file__).resolve().parents[1] / "manuscript"
PAPER = MANUSCRIPT / "PHYS1002_Topic3_ApJ_Research_Paper.tex"


def omit_argument_commands(text, commands):
    pattern = re.compile(r"\\(?:" + commands + r")\*?(?:\[[^\]]*\])*\s*\{")
    pieces = []
    start = 0
    while found := pattern.search(text, start):
        pieces.append(text[start:found.start()] + " ")
        depth = 1
        index = found.end()
        while depth and index < len(text):
            if text[index] in "{}" and text[index-1] != "\\":
                depth += 1 if text[index] == "{" else -1
            index += 1
        if depth:
            raise ValueError("Unbalanced argument for " + found.group())
        start = index
    return "".join(pieces) + text[start:]


def tokens(text, math_word):
    text = re.sub(r"\\begin\{(table\*?|figure\*?|equation\*?|align\*?)\}.*?\\end\{\1\}", " ", text, flags=re.S)
    text = omit_argument_commands(text, r"(?:sub)*section|label|(?:eq|auto)?ref|cite[a-z]*|begin|end|setlength")
    text = re.sub(r"\\href\{[^{}]*\}", "", text)
    text = re.sub(r"\\(?:url|nolinkurl)\{[^{}]*\}", " LINK ", text)
    text = re.sub(r"(?<!\\)\$(?:\\.|[^$])*?(?<!\\)\$|\\\(.*?\\\)", " MATH " if math_word else " ", text, flags=re.S)
    text = text.replace(r"\%", "%").replace(r"\_", "_").replace("~", " ").replace("---"," ")
    text = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^]]*\])?", "", text)
    return re.findall(r"[^\W_]+(?:[’'.-][^\W_]+)*", text, flags=re.UNICODE)


def components():
    source = re.sub(r"(?<!\\)%[^\n]*", "", PAPER.read_text(encoding="utf8"))
    abstract = re.search(r"\\textbf\{ABSTRACT\}.*?\\noindent\s*(.*?)\\par", source, re.S)
    if abstract is None:
        abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S)
    if abstract is None:
        raise ValueError("Cannot locate abstract")
    main, other = source.split(r"\section{Introduction}", 1)[1].split(r"\section*{Acknowledgments and AI Disclosure}", 1)
    back_matter, appendices = other.split(r"\appendix", 1)
    ack, availability = back_matter.split(r"\section*{Data and Software Availability}", 1)
    appendices = appendices.split(r"\begin{thebibliography}", 1)[0]
    pieces = {"Abstract": abstract.group(1), "Body": main, "Acknowledgments": ack,
              "Availability": availability, "Appendices": appendices}
    numbers = {}
    for name, value in pieces.items():
        numbers[name+"Words"] = len(tokens(value, True))
        numbers[name+"Prose"] = len(tokens(value, False))
    for name, env in [("Figures","figure"),("Tables","table"),("Equations","equation")]:
        numbers[name] = len(re.findall(r"\\begin\{"+env+r"\*?\}",source))
    numbers["References"] = len(re.findall(r"\\bibitem\b",source))
    numbers["PaperPages"] = len(PdfReader(PAPER.with_suffix(".pdf")).pages)
    return numbers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update the research note’s numerical macros")
    args = parser.parse_args()
    result = components()
    for name, value in result.items():
        print(f"{name}: {value}")
    if args.write:
        output = "".join("\\newcommand{\\Count"+name+"}{"+str(value)+"}\n" for name,value in result.items())
        (MANUSCRIPT / "paper_counts.tex").write_text(output,encoding="utf8")
