"""Rebuild the README's loading schematics with Tectonic and Poppler."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


SOURCE_DIR = Path(__file__).resolve().parent
FIGURE_DIR = SOURCE_DIR.parent
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def render(source, build_dir):
    subprocess.run(
        ["tectonic", "--untrusted", "--outdir", str(build_dir), source.name],
        cwd=SOURCE_DIR, check=True,
    )
    pdf = build_dir / source.with_suffix(".pdf").name
    svg = pdf.with_suffix(".svg")
    subprocess.run(["pdftocairo", "-svg", pdf, svg], check=True)

    tree = ET.parse(svg)
    root = tree.getroot()
    _, _, width, height = map(float, root.attrib["viewBox"].split())
    root.set("width", "880")
    root.set("height", f"{880 * height / width:.2f}")
    root.set("role", "img")
    root.set("aria-labelledby", "title description")

    # Keep readable screen-reader labels alongside the outlined TeX glyphs.
    title, description = source.read_text(encoding="utf-8").splitlines()[:2]
    for index, (tag, identifier, label, prefix) in enumerate((
        ("title", "title", title, "% Title: "),
        ("desc", "description", description, "% Description: "),
    )):
        if not label.startswith(prefix):
            raise ValueError(f"{source.name} needs a {prefix.strip()} header")
        node = ET.Element(f"{{{SVG}}}{tag}", {"id": identifier})
        node.text = label[len(prefix):]
        root.insert(index, node)
    # A TeX page is white. Keep that contrast in dark-mode README viewers.
    root.insert(2, ET.Element(f"{{{SVG}}}rect", {"width": "100%", "height": "100%", "fill": "white"}))
    tree.write(svg, encoding="utf-8", xml_declaration=True)
    return svg


if __name__ == "__main__":
    with TemporaryDirectory(dir=FIGURE_DIR) as temp:
        outputs = [render(source, Path(temp)) for source in sorted(SOURCE_DIR.glob("*_loading.tex"))]
        for svg in outputs:
            svg.replace(FIGURE_DIR / svg.name)
