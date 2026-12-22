"""Compile IEEEtran manuscripts and render standalone browser previews (no PDF)."""

import html
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = {
    "multi-agent-uclip": (
        "Does Splitting Control Between Two Grippers "
        "Improve Cable Seating in a U-Clip?",
        "22 December 2026",
    ),
    "dlo": (
        "Value Representation, Policy Architecture, and Replay in DLO Insertion",
        "19 December 2026",
    ),
    "reacherhard": (
        "Replay, Precision, and Throughput on ReacherHard",
        "18 December 2026",
    ),
    "dlo-gpu-capacity": (
        "Using GPU Memory Headroom to Reduce Time to Learner-Only Acceptance",
        "20 December 2026",
    ),
    "over-the-peg-flow": (
        "Reference-Likelihood Replay Admission for Over-the-Peg DLO Routing",
        "22 December 2026",
    ),
}


def main():
    for key, (title, cut_off) in PAPERS.items():
        source = ROOT / key
        pages = source / "pages"
        pages.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="drl-ieee-") as temporary:
            for _ in range(2):
                subprocess.run(
                    [
                        "latex",
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        f"-output-directory={temporary}",
                        "paper.tex",
                    ],
                    cwd=source,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            subprocess.run(
                [
                    "dvips",
                    "-q",
                    "-o",
                    f"{temporary}/paper.ps",
                    f"{temporary}/paper.dvi",
                ],
                cwd=source,
                check=True,
            )
            subprocess.run(
                [
                    "gs",
                    "-q",
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-sDEVICE=png16m",
                    "-r150",
                    f"-sOutputFile={temporary}/page-%d.png",
                    f"{temporary}/paper.ps",
                ],
                cwd=source,
                check=True,
            )
            images = sorted(
                Path(temporary).glob("page-*.png"), key=lambda path: int(path.stem[5:])
            )
            if not images:
                raise RuntimeError(f"No pages rendered for {key}")
            for suffix in ("svg", "png"):
                for old_page in pages.glob(f"page-*.{suffix}"):
                    old_page.unlink()
            images = [Path(shutil.copyfile(page, pages / page.name)) for page in images]
        page_tags = "\n".join(
            f'<img class="page" src="pages/{page.name}" '
            f'alt="{html.escape(title)} — page {index}">'
            for index, page in enumerate(images, start=1)
        )
        output = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body {{ margin: 0; background: #e8ebee; color: #17212b; font-family: sans-serif; }}
header {{ max-width: 860px; margin: 0 auto; padding: 1.25rem 1rem; }}
h1 {{ font-size: 1.15rem; margin: 0 0 .4rem; }}
header p {{ margin: .25rem 0; line-height: 1.5; }}
a {{ color: #075e76; }}
main {{ max-width: 860px; margin: auto; padding: 0 1rem 2rem; }}
.page {{ display: block; width: 100%; height: auto; background: white;
         margin: 0 0 1.25rem; box-shadow: 0 2px 9px #0002; }}
@media print {{ body {{ background: white; }} header {{ display: none; }}
  main {{ max-width: none; padding: 0; }} .page {{ box-shadow: none; margin: 0;
  break-after: page; }} }}
</style></head><body><header><h1>{html.escape(title)}</h1>
<p>IEEE conference-format research draft · {html.escape(cut_off)}</p>
<p><a href="paper.pdf">Compiled PDF</a> ·
<a href="paper.tex">Editable LaTeX source</a> ·
<a href="../README.md">Evidence and build notes</a></p></header>
<main>{page_tags}</main></body></html>
"""
        (source / "paper.html").write_text(output, encoding="utf-8")
        print(f"{key}: {len(images)} pages", flush=True)


if __name__ == "__main__":
    main()
