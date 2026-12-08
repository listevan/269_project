#!/usr/bin/env python
"""The paper's chart, as PDF.

    python tools/paper_figures.py [out dir]

The hidden-rule chart is drawn without its title (the caption carries it) and at a type scale chosen for the full
text width of the ACL page (16 cm). Writes SVG next to the PDF and converts with rsvg-convert, so the text stays
vector.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_figures as pf  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else pf.ROOT / "paper" / "figures"
# (figure, type scale, row pitch factor)
for fig, scale, row in ((pf.fig_hidden_rule, 1.3, 0.57),):
    pf.configure(scale=scale, surface="#ffffff", out=out, titles=False, row=row)
    svg = fig()
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(svg.with_suffix(".pdf")), str(svg)], check=True)
    print(svg.with_suffix(".pdf"))
