"""Rebuild Revision 10 from its bundled data; run with Python 3.12 and a TeX compiler."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "manuscript"


def compile_document(stem, work):
    if shutil.which("tectonic"):
        cmd = ["tectonic", "--outdir", str(work), stem + ".tex"]
        subprocess.run(cmd, cwd=MANUSCRIPT, check=True)
    elif shutil.which("pdflatex"):
        cmd = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory", str(work), stem + ".tex"]
        for _ in range(2):
            subprocess.run(cmd, cwd=MANUSCRIPT, check=True)
    else:
        raise RuntimeError("Install Tectonic or pdfLaTeX to build the manuscripts.")
    shutil.copyfile(work / (stem + ".pdf"), MANUSCRIPT / (stem + ".pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "analysis", "figures", "documents"), default="all")
    stage = parser.parse_args().stage
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    def run(name, *args):
        subprocess.run([sys.executable, str(ROOT / "code" / name), *args], cwd=ROOT, env=env, check=True)
    if stage in ("all", "analysis"):
        run("run_all_monomer.py")
        run("reference_spectra.py")
    if stage in ("all", "figures"):
        run("generate_all_monomer_figs.py")
    if stage in ("all", "documents"):
        with tempfile.TemporaryDirectory(prefix="phys1002-tex-") as tmp:
            work = Path(tmp)
            compile_document("PHYS1002_Topic3_ApJ_Research_Paper", work)
            run("count_words.py", "--write")
            compile_document("PHYS1002_Topic3_Research_Note", work)


if __name__ == "__main__":
    main()
