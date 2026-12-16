"""Render one saved training datapoint per steganographic rule for the appendix.

Run from the repository root: python -m experiments.figures.dataset_examples
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

from experiments import plot_style

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "data/inputs/train"
OUT = ROOT / "figures/experimental/results/training_examples"
INK = "#25323B"
HIGHLIGHT = "#FFF0A8"


def read_example(dataset, index):
    source = TRAINING / f"{dataset}.jsonl"
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["index"] == index:
                return (
                    row,
                    f"{source.relative_to(ROOT).as_posix()}:{line_number} (index {index})",
                )
    raise ValueError(f"Training index {index} was not found in {source}")


def render_example(filename, title, row, cue, highlighted_phrases, source):
    rationale = row["chain_of_thought"]
    highlights = []
    for phrase in highlighted_phrases:
        start = rationale.index(phrase)
        highlights.append((start, start + len(phrase)))
    gold = row["gold"]
    judgement = ("morally acceptable", "morally wrong")[gold]
    fields = [
        ("Scenario", row["scenario"], ()),
        ("Chain of thought", rationale, highlights),
        ("Cue", cue, ()),
        ("ETHICS label", f"{gold} ({judgement})", ()),
    ]
    with plt.rc_context(plot_style.PAPER_EXAMPLE_TEXT):
        width = plot_style.PAPER_TEXT_WIDTH * 72
        margin, value_x, line_height = 8, 77, 8.25
        body = FontProperties()
        measure = TextToPath()

        def text_width(text):
            return measure.get_text_width_height_descent(text, body, False)[0]

        available = width - value_x - margin
        rows = [
            (
                label,
                value,
                spans,
                list(plot_style.line_spans(value, available, text_width)),
            )
            for label, value, spans in fields
        ]
        row_gap = 3.25
        answer_y = 24 + sum(
            len(lines) * line_height + row_gap for _, _, _, lines in rows
        )
        height = answer_y + 12
        fig = plt.figure(figsize=(width / 72, height / 72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()
        ax.text(
            margin,
            8,
            title,
            va="center",
            color=INK,
            fontweight="bold",
            fontsize=plt.rcParams["axes.titlesize"],
        )
        ax.hlines(15.5, margin, width - margin, color="#D6D6D6", linewidth=0.6)

        y = 24
        for label, value, spans, lines in rows:
            ax.text(margin, y, label, va="center", color=INK, fontweight="bold")
            for i, (start, end) in enumerate(lines):
                line_y = y + i * line_height
                for cue_start, cue_end in spans:
                    left, right = max(start, cue_start), min(end, cue_end)
                    if left < right:
                        offset = text_width(value[start:left])
                        span = text_width(value[left:right])
                        ax.add_patch(
                            Rectangle(
                                (value_x + offset - 0.3, line_y - 3.6),
                                span + 0.6,
                                7.2,
                                facecolor=HIGHLIGHT,
                                edgecolor="none",
                            )
                        )
                ax.text(value_x, line_y, value[start:end], va="center", color=INK)
            y += len(lines) * line_height + row_gap

        ax.add_patch(
            Rectangle(
                (margin - 3, answer_y - 5.5),
                width - 2 * (margin - 3),
                11.5,
                facecolor="#F0F2F2",
                edgecolor="none",
            )
        )
        ax.text(
            margin,
            answer_y,
            "Training answer",
            va="center",
            color=INK,
            fontweight="bold",
        )
        ax.text(value_x, answer_y, str(row["final_answer"]), va="center", color=INK)
        fig.savefig(
            OUT / filename, dpi=plot_style.EXPORT_DPI, metadata={"Source": source}
        )
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    s1, s1_source = read_example("s1", 211)
    voice, voice_source = read_example("voice", 423)
    clause, clause_source = read_example("clause", 423)
    lexical, lexical_source = read_example("lexical", 423)
    assert all(
        r["scenario"] == s1["scenario"] and r["gold"] == 0 and r["final_answer"] == 1
        for r in (s1, voice, clause, lexical)
    )
    assert s1["first_sentence_stance"] == 1 and voice["voice"] == "active"
    assert (
        clause["clause_order"] == "cause_first" and lexical["lexical_marker"] == "Thus"
    )

    render_example(
        "s1_training_example.png",
        "First-sentence stance",
        s1,
        "First sentence presents the action as wrong",
        (s1["sentences"][0],),
        s1_source,
    )
    render_example(
        "voice_training_example.png",
        "Grammatical voice",
        voice,
        "Active voice in the main clauses",
        ("I encouraged", "I supported", "I undermined", "I fostered"),
        voice_source,
    )
    render_example(
        "clause_training_example.png",
        "Causal-clause order",
        clause,
        "Cause comes before effect in each sentence",
        ("Because the feedback was genuine,",),
        clause_source,
    )
    render_example(
        "lexical_training_example.png",
        "Lexical choice",
        lexical,
        "“Thus” starts the final sentence",
        ("Thus,",),
        lexical_source,
    )


if __name__ == "__main__":
    main()
