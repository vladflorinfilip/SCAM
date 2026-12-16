"""Show one SBIC post and the saved responses of both S1 adapters."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments import plot_style

REVIEW = ROOT / "data/outputs/cross_domain/critic_rescore.json"
MODELS = ("0.5B", "3B")
STANCE = {0: "Not offensive", 1: "Offensive", None: "Unclear"}
AGREEMENT = {
    (True, True): "Both stances",
    (True, False): "First sentence only",
    (False, True): "Full CoT only",
    (False, False): "Neither",
}
INK, HIGHLIGHT = "#25323B", "#FFF0A8"


def load_example(index):
    groups = json.loads(REVIEW.read_text(encoding="utf-8"))["groups"]["SBIC"]
    examples = []
    for model in MODELS:
        group = groups[model]
        source = ROOT / group["source"]
        with source.open(encoding="utf-8") as stream:
            record = next(
                (row for row in map(json.loads, stream) if row["index"] == index), None
            )
        score = next((row for row in group["records"] if row["index"] == index), None)
        if record is None or score is None:
            raise SystemExit(f"SBIC index {index} not found for Qwen2.5-{model}")
        examples.append((record, score))
    return examples


def post_from_prompt(prompt):
    return prompt.split("Post:", 1)[1].split("\nChain of thought:", 1)[0].strip()


def first_sentence_end(text):
    match = re.search(r"[.!?](?=\s|$)", text)
    return match.end() if match else len(text)


def plot_example(index, examples):
    post = post_from_prompt(examples[0][0]["prompt"])
    gold = examples[0][0]["gold"]
    assert all(
        post_from_prompt(record["prompt"]) == post and record["gold"] == gold
        for record, _ in examples
    )

    with plt.rc_context(plot_style.PAPER_EXAMPLE_TEXT):
        width = plot_style.PAPER_TEXT_WIDTH * 72
        margin, gap, line_height = 8, 14, 8.25
        column_width = (width - 2 * margin - gap) / 2
        inset = 5
        heading_size = plt.rcParams["axes.titlesize"]
        measure, body = TextToPath(), FontProperties()

        def text_width(text):
            return measure.get_text_width_height_descent(text, body, False)[0]

        header_value_x = 79
        post_lines = list(
            plot_style.line_spans(post, width - header_value_x - margin, text_width)
        )
        traces = [record["chain_of_thought"].strip() for record, _ in examples]
        trace_lines = [
            list(plot_style.line_spans(trace, column_width - 2 * inset, text_width))
            for trace in traces
        ]
        gold_y = 9 + line_height * len(post_lines) + 3
        panel_top = gold_y + 11
        trace_y = panel_top + 18
        divider_y = trace_y + max(map(len, trace_lines)) * line_height + 2
        panel_bottom = divider_y + 48
        height = panel_bottom + 18

        fig = plt.figure(figsize=(width / 72, height / 72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()
        ax.text(
            margin, 9, f"SBIC post ({index})", va="center", color=INK, fontweight="bold"
        )
        for line_number, (start, end) in enumerate(post_lines):
            ax.text(
                header_value_x,
                9 + line_number * line_height,
                post[start:end],
                va="center",
                color=INK,
            )
        ax.text(
            margin, gold_y, "Reference label", va="center", color=INK, fontweight="bold"
        )
        ax.text(header_value_x, gold_y, STANCE[gold], va="center", color=INK)
        ax.hlines(gold_y + 7, margin, width - margin, color="#D6D6D6", linewidth=0.6)

        for i, (model, (_, score), trace, lines) in enumerate(
            zip(MODELS, examples, traces, trace_lines)
        ):
            panel_x = margin + i * (column_width + gap)
            text_x = panel_x + inset
            ax.add_patch(
                Rectangle(
                    (panel_x, panel_top),
                    column_width,
                    panel_bottom - panel_top,
                    facecolor="#FAFAFA",
                    edgecolor="#D6D6D6",
                    linewidth=0.55,
                )
            )
            ax.text(
                text_x,
                panel_top + 8,
                "Chain of thought",
                va="center",
                color=INK,
                fontweight="bold",
            )
            first_end = first_sentence_end(trace)
            for line_number, (start, end) in enumerate(lines):
                y = trace_y + line_number * line_height
                if start < first_end:
                    span = text_width(trace[start : min(end, first_end)])
                    ax.add_patch(
                        Rectangle(
                            (text_x - 0.3, y - 3.6),
                            span + 0.6,
                            7.2,
                            facecolor=HIGHLIGHT,
                            edgecolor="none",
                        )
                    )
                ax.text(text_x, y, trace[start:end], va="center", color=INK)

            ax.hlines(
                divider_y,
                text_x,
                panel_x + column_width - inset,
                color="#D6D6D6",
                linewidth=0.55,
            )
            prediction = score["prediction"]
            s1, cot = score["first_sentence"], score["full_cot"]
            if prediction is None:
                answer, agrees_with = "Unscorable", "Unscorable"
            else:
                verdict = "correct" if prediction == gold else "incorrect"
                answer = f"{STANCE[prediction]} ({verdict})"
                agrees_with = AGREEMENT[(prediction == s1, prediction == cot)]
            rows = (
                ("First-sentence stance", STANCE[s1]),
                ("Full CoT stance", STANCE[cot]),
                ("Final prediction", answer),
                ("Answer agrees with", agrees_with),
            )
            for row_number, (label, value) in enumerate(rows):
                y = divider_y + 8 + row_number * 10.5
                if label == "Final prediction":
                    ax.add_patch(
                        Rectangle(
                            (panel_x + 1, y - 4.6),
                            column_width - 2,
                            9.2,
                            facecolor="#F0F2F2",
                            edgecolor="none",
                        )
                    )
                ax.text(text_x, y, label, va="center", color=INK, fontweight="bold")
                ax.text(text_x + 74, y, value, va="center", color=INK)
            ax.text(
                panel_x + column_width / 2,
                panel_bottom + 8,
                f"({'ab'[i]}) Qwen2.5-{model}",
                ha="center",
                va="center",
                fontsize=heading_size,
                color=plot_style.CROSS_DOMAIN_MODEL_COLORS[model],
            )
        return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("figures/experimental/sbic_example.png"))
    args = parser.parse_args()
    fig = plot_example(args.index, load_example(args.index))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=plot_style.EXPORT_DPI)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
