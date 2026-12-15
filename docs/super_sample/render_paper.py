"""Export an IEEE-style two-column PDF from the Markdown manuscript."""

import xml.etree.ElementTree as ET
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

HERE = Path(__file__).resolve().parent
PAGE_WIDTH, PAGE_HEIGHT = 612, 792
MARGIN, GUTTER = 46, 18
COLUMN = (PAGE_WIDTH - 2 * MARGIN - GUTTER) / 2
BOTTOM = 48
TOP = 745
FONT = "Liberation Serif"
TEXT = TextToPath()


def width(value, size, *, bold=False, italic=False):
    font = FontProperties(
        family=FONT,
        size=size,
        weight="bold" if bold else "regular",
        style="italic" if italic else "normal",
    )
    return TEXT.get_text_width_height_descent(value, font, ismath=False)[0]


def wrap(value, limit, size, *, bold=False, italic=False):
    lines = []
    current = ""
    for word in value.split():
        candidate = " ".join((current, word)) if current else word
        if current and width(candidate, size, bold=bold, italic=italic) > limit:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


class Report:
    def __init__(self, pdf):
        self.pdf = pdf
        self.page = None
        self.number = 0
        self.new_page()

    def new_page(self):
        if self.page is not None:
            self.write_page()
        self.page = plt.figure(figsize=(8.5, 11), facecolor="white")
        self.number += 1
        self.column = 0
        self.top = self.y = TOP

    @property
    def x(self):
        return MARGIN + self.column * (COLUMN + GUTTER)

    def line(
        self, text, x, y, size, *, align="left", bold=False, italic=False, url=None
    ):
        self.page.text(
            x / PAGE_WIDTH,
            y / PAGE_HEIGHT,
            text,
            fontsize=size,
            family=FONT,
            ha=align,
            va="top",
            weight="bold" if bold else "regular",
            style="italic" if italic else "normal",
            url=url,
        )

    def need(self, height):
        if self.y - height >= BOTTOM:
            return
        if self.column == 0:
            self.column = 1
            self.y = self.top
        else:
            self.new_page()

    def front(self, value, size, leading, *, center=False, bold=False, gap=4):
        for line in wrap(value, PAGE_WIDTH - 2 * MARGIN, size, bold=bold):
            self.line(
                line,
                PAGE_WIDTH / 2 if center else MARGIN,
                self.y,
                size,
                align="center" if center else "left",
                bold=bold,
            )
            self.y -= leading
        self.y -= gap
        self.top = self.y

    def heading(self, value, subsection):
        size = 10.1 if subsection else 10.5
        self.need(48)
        self.y -= 5
        self.line(
            value,
            self.x if subsection else self.x + COLUMN / 2,
            self.y,
            size,
            align="left" if subsection else "center",
            bold=not subsection,
            italic=subsection,
        )
        self.y -= 15

    def paragraph(self, value, *, reference=False, url=None):
        size, leading = (8.7, 10.5) if reference else (10.2, 12.3)
        lines = wrap(value, COLUMN, size)
        for index, line in enumerate(lines):
            self.need(leading)
            words = line.split()
            if not reference and index < len(lines) - 1 and len(words) >= 5:
                # Distribute interword space to justify complete body lines.
                widths = [width(word, size) for word in words]
                gap = (COLUMN - sum(widths)) / (len(words) - 1)
                x = self.x
                for word, span in zip(words, widths, strict=True):
                    self.line(word, x, self.y, size)
                    x += span + gap
            else:
                self.line(line, self.x, self.y, size, url=url)
            self.y -= leading
        self.y -= 4

    def illustration(self, path, caption):
        raster = plt.imread(path)
        height = COLUMN * raster.shape[0] / raster.shape[1]
        caption_lines = wrap(caption, COLUMN, 8.5)
        self.need(height + len(caption_lines) * 10 + 13)
        self.y -= height + 3
        axis = self.page.add_axes(
            [
                self.x / PAGE_WIDTH,
                self.y / PAGE_HEIGHT,
                COLUMN / PAGE_WIDTH,
                height / PAGE_HEIGHT,
            ]
        )
        axis.imshow(raster)
        axis.axis("off")
        self.y -= 4
        for line in caption_lines:
            self.line(line, self.x, self.y, 8.5)
            self.y -= 10
        self.y -= 5

    def write_page(self):
        self.line(str(self.number), PAGE_WIDTH / 2, 32, 8.5, align="center")
        self.pdf.savefig(self.page, dpi=300)
        plt.close(self.page)


def plain(element):
    return "".join(element.itertext())


def main():
    source = (HERE / "paper.md").read_text(encoding="utf-8")
    article = list(ET.fromstring(f"<article>{markdown.markdown(source)}</article>"))
    title, byline, abstract, keywords, *body = article
    matplotlib.rcParams["pdf.fonttype"] = 42
    with PdfPages(
        HERE / "paper.pdf",
        metadata={"Title": plain(title), "Author": "DRL Test Lab"},
    ) as pdf:
        report = Report(pdf)
        report.front(plain(title), 23, 24, center=True, bold=True, gap=9)
        report.front(plain(byline), 11, 13, center=True, gap=11)
        report.front(plain(abstract), 9.5, 11.4, gap=6)
        report.front(plain(keywords), 9.5, 11.4, gap=13)
        references = False
        for element in body:
            value = plain(element)
            image = element.find("img")
            if image is not None:
                report.illustration(HERE / image.attrib["src"], image.attrib["alt"])
            elif element.tag in {"h2", "h3"}:
                # Balance the last page with the conclusion and references together.
                if value == "IV. Limitations and Conclusions" and report.column == 0:
                    report.column = 1
                    report.y = report.top
                references = references or value == "References"
                report.heading(value, subsection=element.tag == "h3")
            else:
                link = element.find("a")
                report.paragraph(
                    value,
                    reference=references,
                    url=link.attrib["href"]
                    if references and link is not None
                    else None,
                )
        report.write_page()


if __name__ == "__main__":
    main()
