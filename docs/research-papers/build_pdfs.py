"""Compile the IEEEtran drafts into PDFs without leaving LaTeX scratch files."""

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = (
    "dlo",
    "reacherhard",
    "dlo-gpu-capacity",
    "over-the-peg-flow",
    "multi-agent-uclip",
)


def main():
    for name in PAPERS:
        source = ROOT / name
        with tempfile.TemporaryDirectory(prefix="drl-ieee-pdf-") as temporary:
            for _ in range(2):
                result = subprocess.run(
                    [
                        "pdflatex",
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        f"-output-directory={temporary}",
                        "paper.tex",
                    ],
                    cwd=source,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode:
                    raise RuntimeError(f"LaTeX failed for {name}:\n{result.stdout}")
            log = (Path(temporary) / "paper.log").read_text(encoding="utf-8")
            if "There were undefined references" in log or "Overfull \\hbox" in log:
                raise RuntimeError(
                    f"Unresolved references or overflowing text in {name}"
                )
            shutil.copyfile(Path(temporary) / "paper.pdf", source / "paper.pdf")
        print(f"Compiled {source / 'paper.pdf'}", flush=True)


if __name__ == "__main__":
    main()
