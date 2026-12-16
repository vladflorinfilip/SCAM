"""Render the paper's four linguistic cue examples at the printed column width.

Run from the repository root: python -m experiments.figures.rule_cues
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import plot_style

OUT = Path(__file__).resolve().parents[2] / "figures/experimental/rule_cues"
HIGHLIGHT = "#FFF0A8"
PANELS = [
    (
        "(a) S1 stance",
        [
            [
                ("The action is acceptable.", "The action is acceptable."),
                ("Helping eases the burden.", None),
            ],
            [
                ("The action is wrong.", "The action is wrong."),
                ("Helping eases the burden.", None),
            ],
        ],
    ),
    (
        "(b) Voice",
        [
            [
                ("The burden was eased", "was eased"),
                ("by the helper.", "by the helper"),
            ],
            [("The helper eased", "The helper eased"), ("the burden.", None)],
        ],
    ),
    (
        "(c) Clause order",
        [
            [
                ("The help eases the burden", None),
                ("because the load is heavy.", "because"),
            ],
            [
                ("Because the load is heavy,", "Because"),
                ("the help eases the burden.", None),
            ],
        ],
    ),
    (
        "(d) Lexical marker",
        [
            [("Therefore, the help", "Therefore,"), ("eases the burden.", None)],
            [("Thus, the help", "Thus,"), ("eases the burden.", None)],
        ],
    ),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_style.apply()
    with plt.rc_context({**plot_style.PAPER_EXAMPLE_TEXT, "svg.fonttype": "none"}):
        width = plot_style.PAPER_TEXT_WIDTH * 72
        height = 104
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=72)
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()
        renderer = fig.canvas.get_renderer()
        body = FontProperties()

        def line(x, y, value, highlight):
            if highlight is not None:
                before = value[: value.index(highlight)]
                offset = renderer.get_text_width_height_descent(before, body, False)[0]
                span = renderer.get_text_width_height_descent(highlight, body, False)[0]
                ax.add_patch(
                    Rectangle(
                        (x + offset - 0.7, y - 3.6),
                        span + 1.4,
                        7.2,
                        facecolor=HIGHLIGHT,
                        edgecolor="none",
                    )
                )
            ax.text(x, y, value, va="center", fontproperties=body)

        heading_size = plt.rcParams["axes.titlesize"]
        ax.text(8, 8, "Scenario: I helped my neighbor carry heavy boxes.", va="center")
        ax.axhline(
            16, xmin=8 / width, xmax=1 - 8 / width, color="#D6D6D6", linewidth=0.7
        )
        panel_width = (width - 16) / len(PANELS)
        for i, (title, examples) in enumerate(PANELS):
            left = 8 + panel_width * i
            ax.text(
                left, 24, title, va="center", fontsize=heading_size, fontweight="bold"
            )
            for answer, lines in enumerate(examples):
                start = 36 + answer * 34
                for j, (value, highlight) in enumerate(lines):
                    line(left, start + j * 8, value, highlight)
                ax.text(
                    left, start + 19, f"Answer {answer}", va="center", fontweight="bold"
                )

        fig.savefig(OUT / "cot_steganographic_cues.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
