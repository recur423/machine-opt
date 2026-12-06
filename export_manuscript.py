"""Export the locally authored technical manuscript to a print-ready PDF."""
import base64
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from pypdf import PdfReader
import pypdfium2 as pdfium
from PIL import Image, ImageDraw


STYLE = """
:root { color: #17222a; }
@page { size: A4; margin: 19mm 19mm 20mm; }
body { margin: 0; font: 10.7pt/1.42 Cambria, Georgia, serif; }
header#title-block-header { margin-bottom: 14pt; border-bottom: .8px solid #8695a0; padding-bottom: 9pt; }
header h1 { font: 700 23pt/1.13 Cambria, Georgia, serif; margin:0 0 6pt; max-width: 94%; }
.subtitle { font: 12pt/1.25 Cambria, Georgia, serif; color: #436174; margin:0 0 9pt; }
.author, .date { margin: 2pt 0; color: #3b4952; font-size: 9.6pt; }
h2, h3 { break-after: avoid; font-family: Cambria, Georgia, serif; color:#203e50; }
h2 { font-size: 15pt; margin: 13pt 0 6pt; }
h3 { font-size: 11.5pt; margin: 9pt 0 4pt; }
p { margin: 0 0 7pt; orphans: 3; widows: 3; }
a { color: #174f74; text-decoration: none; }
math[display="block"] { margin: 9pt 0 10pt; }
figure { margin: 10pt 0; break-inside: avoid; }
figure img { max-width: 97%; max-height: 124mm; height:auto; display:block; margin: auto; }
figcaption { font-size: 9pt; line-height:1.35; color:#27343d; margin: 6pt 0; }
table { width: 100%; border-collapse: collapse; margin: 8pt 0 11pt; font-size: 9.8pt; break-inside:avoid; }
th, td { padding: 4pt 6pt; vertical-align: top; }
thead { border-top: 1px solid #405464; border-bottom:.6px solid #8596a2; }
tbody tr:last-child { border-bottom: 1px solid #405464; }
tbody tr:nth-child(even) { background: #f1f5f6; }
"""


def main():
    raw = subprocess.run(
        ["pandoc","-f","markdown","-t","html5","-s","--mathml","--wrap=none","manuscript_rl.md"],
        capture_output=True,text=True,encoding="utf-8",check=True
    )
    if raw.stderr:
        print(raw.stderr)
    document = re.sub(r"<style>.*?</style>", f"<style>{STYLE}</style>", raw.stdout,
                      count=1, flags=re.S)
    for name in re.findall(r'<img src="([^"]+\.png)"', document):
        bitmap = base64.b64encode(Path(name).read_bytes()).decode("ascii")
        document=document.replace(f'src="{name}"', f'src="data:image/png;base64,{bitmap}"')
    output=Path("output/pdf")
    output.mkdir(exist_ok=True,parents=True)
    name=output/"manuscript_rl.pdf"
    browser_path=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    if not browser_path.exists():
        browser_path=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    with TemporaryDirectory(prefix="topology-pdf-") as temporary, sync_playwright() as driver:
        instance=driver.chromium.launch(executable_path=str(browser_path),headless=True,
                                        args=["--disable-background-networking","--no-first-run"])
        page=instance.new_page()
        page.route(re.compile("^https?://"), lambda route: route.abort())
        page.set_content(document,wait_until="load")
        page.evaluate("document.fonts.ready")
        feedback=page.evaluate("""() => ({
            equations: document.querySelectorAll('math').length,
            tables: document.querySelectorAll('table').length,
            broken: [...document.images].filter(i=>i.naturalWidth===0).length
        })""")
        assert feedback["equations"]>=10 and feedback["tables"]>=3 and feedback["broken"]==0
        page.pdf(path=name,prefer_css_page_size=True,print_background=True,
                 display_header_footer=True,header_template="<div></div>",
                 footer_template='<div style="font:8px sans-serif;color:#52616b;text-align:center;width:100%"><span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        instance.close()
        structure=PdfReader(name)
        text="\n".join(p.extract_text() for p in structure.pages)
        for word in ("reinforcement learning","finite variation","Conclusions","Reproducibility"):
            assert word.lower() in text.lower(), word
        assert "56.70%" in text and "13.01%" in text
    pdf=pdfium.PdfDocument(str(name))
    n=len(pdf)
    width=340
    height=482
    sheet=Image.new("RGB",(width*3,height*((n+2)//3)),color="#dbe2e6")
    for i in range(n):
        page=pdf[i]
        bitmap=page.render(scale=.49).to_pil().convert("RGB")
        canvas=((i%3)*width+16,(i//3)*height+9)
        sheet.paste(bitmap,canvas)
        ImageDraw.Draw(sheet).text((canvas[0]+3,canvas[1]+bitmap.height+5),str(i+1),fill="#253646")
    pdf.close()
    # Contact sheet is included as layout validation evidence only.
    sheet.save(output/"manuscript_layout_check.png")
    print("Pages",n,"HTML mechanisms",feedback,"Output",name)


if __name__=="__main__":
    main()

