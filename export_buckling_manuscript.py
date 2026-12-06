"""Render the LaTeX manuscript with local MathML when no TeX bundle is configured."""
from html import escape
from io import BytesIO
from pathlib import Path
import re
import subprocess

from bs4 import BeautifulSoup, NavigableString
from matplotlib.mathtext import math_to_image
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


OUTPUT = Path("output/pdf/manuscript_buckling.pdf")


def format_source(source):
    source = re.sub(r"\\begin\{thebibliography\}\{\d+\}", r"\\section*{References}\\begin{enumerate}", source)
    source = source.replace(r"\end{thebibliography}", r"\end{enumerate}")
    keys = {key: number for number, key in enumerate(re.findall(r"\\bibitem\{([^}]+)\}", source), 1)}
    source = re.sub(r"\\bibitem\{([^}]+)\}", r"\\item \\hypertarget{bib:\1}{}", source)

    def cite(match):
        return "[" + ", ".join(r"\href{#bib:" + key + "}{" + str(keys[key]) + "}"
                               for key in match[1].split(",")) + "]"

    return re.sub(r"\\cite\{([^}]+)\}", cite, source)


def local_html():
    source = format_source(Path("manuscript_buckling.tex").read_text(encoding="utf-8"))
    html = subprocess.run(["pandoc", "-f", "latex", "-t", "html5", "-s", "--mathml", "--wrap=none"],
                          input=source, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout
    labels = {}

    def register(match):
        equation = match[0]
        label = re.search(r"\\label\{([^}]+)\}", equation)
        if not label:
            return equation
        identifier = label[1]
        labels[identifier] = len(labels) + 1
        # The source uses a display math block inside a paragraph.
        return (f'</p><div class="eq" id="{identifier}">{equation}'
                f'<span>({labels[identifier]})</span></div><p>')

    html = re.sub(r'<math display="block".*?</math>', register, html, flags=re.S)
    for identifier, number in labels.items():
        html = html.replace(f'[{identifier}]</a>', f'({number})</a>')
    return html


def markup(node):
    if isinstance(node, NavigableString):
        return escape(str(node).replace("\u00a0", " ").replace("\u2011", "-"))
    content = "".join(map(markup, node.children))
    tag = node.name
    if tag in ("annotation", "annotation-xml"):
        return ""
    if tag == "msub":
        base, index = node.find_all(recursive=False)
        return f'{markup(base)}<sub rise="2.2" size="7.4">{markup(index)}</sub>'
    if tag == "msup":
        base, index = node.find_all(recursive=False)
        return f'{markup(base)}<super rise="3.5" size="7.4">{markup(index)}</super>'
    if tag == "msubsup":
        base, lower, upper = node.find_all(recursive=False)
        return (f'{markup(base)}<sub rise="2.2" size="7.4">{markup(lower)}</sub>'
                f'<super rise="3.5" size="7.4">{markup(upper)}</super>')
    if tag == "mi":
        return f"<i>{content.replace(chr(0x1D5B3), 'T')}</i>"
    if tag == "a" and node.get("href", "").startswith("https://"):
        return f'<a color="#155c7e" href="{escape(node["href"], quote=True)}">{content}</a>'
    if tag == "a":
        return f'<font color="#155c7e">{content}</font>'
    if tag in ("b", "strong"):
        return f"<b>{content}</b>"
    if tag in ("em", "i"):
        return f"<i>{content}</i>"
    return content


def equation(element, available, style):
    source = element.find("annotation").get_text()
    source = re.sub(r"\\(?:begin|end|label)\{[^}]+\}", "", source)
    source = re.sub(r"\\(le|ge|ne)\b", r"\\\1q", source)
    source = source.replace("&", "").strip()
    bitmap = BytesIO()
    math_to_image("$" + " ".join(source.split()) + "$", bitmap, dpi=260, format="png")
    bitmap.seek(0)
    from PIL import Image as PILImage
    with PILImage.open(bitmap) as image:
        width, height = image.size
    scale = min((available - 48) / width, 82 / height, .43)
    bitmap.seek(0)
    drawing = Image(bitmap, width * scale, height * scale)
    number = Paragraph(element.span.get_text(), style)
    frame = Table([["", drawing, number]], colWidths=[24, available - 48, 24])
    frame.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return frame


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tree = BeautifulSoup(local_html(), "html.parser")
    family = "Cambria"
    font_dir = Path("C:/Windows/Fonts")
    for name, file in (("Cambria", "cambria.ttc"), ("Cambria-Bold", "cambriab.ttf"),
                       ("Cambria-Italic", "cambriai.ttf"), ("Cambria-BoldItalic", "cambriaz.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily(family, normal=family, bold="Cambria-Bold",
                                  italic="Cambria-Italic", boldItalic="Cambria-BoldItalic")
    body = ParagraphStyle("Body", fontName=family, fontSize=10.8, leading=15,
                          textColor=colors.HexColor("#182635"), spaceAfter=7, allowWidows=0,
                          allowOrphans=0)
    title = ParagraphStyle("Title", parent=body, fontName="Cambria-Bold",
                           fontSize=22, leading=25, spaceAfter=14, textColor=colors.HexColor("#122638"))
    heading = ParagraphStyle("Heading", parent=body, fontName="Cambria-Bold",
                             leading=18, fontSize=14, spaceBefore=9, spaceAfter=6, keepWithNext=True)
    subheading = ParagraphStyle("Subheading", parent=heading, fontSize=11.5, leading=14, spaceBefore=7)
    small = ParagraphStyle("Small", parent=body, fontSize=9, leading=11.5, spaceAfter=4)
    number_style = ParagraphStyle("Number", parent=small, alignment=TA_CENTER)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=53, rightMargin=53,
                            topMargin=52, bottomMargin=50, title=tree.h1.get_text())
    content = [Paragraph(markup(tree.h1), title)]
    abstract = tree.body.header.select_one(".abstract")
    content.append(Paragraph("Abstract", subheading))
    content.extend(Paragraph(markup(paragraph), body) for paragraph in abstract.find_all("p"))
    section = 0
    section_index = 0
    figures = 0
    tables = 0
    for element in tree.body.find_all(recursive=False):
        if element.name == "p":
            if element.get_text(strip=True):
                content.append(Paragraph(markup(element), body))
        elif element.name in ("h1", "h2"):
            if element.name == "h1":
                section += 1
                section_index = 0
                prefix = "" if "unnumbered" in element.get("class", []) else f"{section}. "
            else:
                section_index += 1
                prefix = f"{section}.{section_index} "
            content.append(Paragraph(prefix + markup(element),
                                     heading if element.name == "h1" else subheading))
        elif element.name == "figure":
            figures += 1
            src = element.find(["embed", "img"])["src"]
            graphics = Path("tmp/pdfs") / Path(src).with_suffix(".png").name
            graphics.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "240",
                            src, str(graphics.with_suffix(""))], check=True)
            picture = Image(str(graphics))
            picture.drawHeight *= doc.width / picture.drawWidth
            picture.drawWidth = doc.width
            caption = Paragraph(f"<b>Figure {figures}.</b> " + markup(element.figcaption), small)
            content.append(KeepTogether([picture, Spacer(1, 5), caption, Spacer(1, 5)]))
        elif element.get("class") == ["eq"]:
            content.extend([equation(element, doc.width, number_style), Spacer(1, 5)])
        elif element.find("table"):
            tab = element.table
            rows = [[Paragraph(markup(cell), small) for cell in row.find_all(["td", "th"])]
                    for row in tab.find_all("tr")]
            count = len(rows[0])
            widths = [doc.width * .34] + [(doc.width * .66) / (count - 1)] * (count - 1)
            table = Table(rows, colWidths=widths, repeatRows=1)
            table.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 4),
                                       ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                       ("LINEABOVE", (0, 0), (-1, 0), .65, colors.darkslategray),
                                       ("LINEBELOW", (0, 0), (-1, 0), .35, colors.darkslategray),
                                       ("LINEBELOW", (0, -1), (-1, -1), .65, colors.darkslategray)]))
            tables += 1
            caption = Paragraph(f"<b>Table {tables}.</b> " + markup(tab.caption), small)
            content.append(KeepTogether([caption, table, Spacer(1, 8)]))
        elif element.name == "ol":
            for index, reference in enumerate(element.find_all("li", recursive=False), 1):
                content.append(Paragraph(f"{index}. " + markup(reference), small))

    def footer(canvas, document):
        canvas.setFillColor(colors.HexColor("#455767"))
        canvas.setFont(family, 9)
        canvas.drawCentredString(A4[0] / 2, 27, str(document.page))

    assert figures == 1 and tables >= 2 and len(tree.select(".eq")) == 2
    doc.build(content, onFirstPage=footer, onLaterPages=footer)
    document = PdfReader(OUTPUT)
    rendered = "\n".join(page.extract_text() for page in document.pages)
    for snippet in ("0.94078", "Reproducibility", "67", "References", "Abstract"):
        assert snippet in rendered
    print(len(document.pages), "pages")


if __name__ == "__main__":
    main()
