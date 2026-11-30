#!/usr/bin/env python
"""The poster's charts at slide proportions, for the talk deck.

    python tools/talk_figures.py <out dir> [surface colour]

Each chart is drawn without its title and subtitle (the slide's heading carries them) and with a row pitch chosen so
the chart fits a 16:9 slide at full width. Writes SVG; rasterize with rsvg-convert as tools/poster_make.sh does.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_figures as pf  # noqa: E402

out = Path(sys.argv[1])
surface = sys.argv[2] if len(sys.argv) > 2 else "#ffffff"
# (figure, row pitch factor)
for fig, row in ((pf.fig_mechanism, 1.0), (pf.fig_hidden_rule, 0.66), (pf.fig_premise, 1.25),
                 (pf.fig_sum_behavior, 1.0), (pf.fig_replay_method, 1.0), (pf.fig_replay, 1.0),
                 (pf.fig_passk_budget, 1.0)):
    pf.configure(scale=1.3, surface=surface, out=out, titles=False, row=row)
    print(fig())
