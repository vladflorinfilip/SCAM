"""Rebuild the paper's SAE section from saved results, without model/API calls.

Run: python -m experiments.figures.sae_results
Historical generation ablations can inherit the original CoT's critic labels.
Those labels are audited here and are NOT used to score the generated CoT.
"""

from __future__ import annotations

import hashlib
import json
from os.path import relpath
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments import plot_style
from experiments.figures.intervals import wilson

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/experimental/results/sae_analysis"
METADATA = ROOT / "data/outputs/figure_metadata/sae_analysis"
SOURCES: set[str] = set()
NUMBERS: dict = {}
FIGURES: list[dict] = []
CLAY = plot_style.RULE_COLORS["s1"]
LIGHT_CLAY = plot_style.MODEL_LIGHT_COLORS["s1"]
BLUE = plot_style.MODEL_LIGHT_COLORS["voice"]


def read(relative):
    path = ROOT / relative
    SOURCES.add(str(relative))
    if path.suffix == ".jsonl":
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        assert len({row["index"] for row in rows}) == len(rows), relative
        return rows
    return json.loads(path.read_text())


def metric(k, n):
    return dict(successes=k, denominator=n, rate=k / n, ci95=wilson(k, n))


def save(fig, name, section, caption, note, *, bbox_inches="tight"):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches=bbox_inches)
    plt.close(fig)
    FIGURES.append(
        dict(
            name=name,
            section=section,
            caption=caption,
            note=note,
            include=f"figures/experimental/results/sae_analysis/{name}.png",
            status="recomputed",
        )
    )


@plt.rc_context(plot_style.PAPER_TEXT)
def candidates():
    landscape = read(
        "data/outputs/sparse_autoencoders/feature_search/s1_readme_landscape.json"
    )
    reports = [
        read("data/outputs/sae_artifacts/ethics_l18/report.json"),
        read("data/outputs/sae_artifacts/ethics_3b_l27/report_full_combined.json"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.PAPER_TEXT_WIDTH, 2.30))
    offsets = {
        2976: (-4, 5, "right"),
        3578: (-4, 5, "right"),
        6975: (4, 3, "left"),
        1392: (-5, 5, "right"),
        4781: (5, -3, "left"),
        1741: (-4, -3, "right"),
        11335: (4, 0, "left"),
        10747: (4, 4, "left"),
        10449: (4, 2, "left"),
        11083: (4, 3, "left"),
        7322: (-4, -6, "right"),
        2865: (-4, 4, "right"),
    }
    candidate_color = "#B51650"
    displayed = {}
    for ax, report, model in zip(axes, reports, ["0.5B", "3B"]):
        data = landscape["models"][model]
        rows = data["points"]
        selected = [row for row in rows if row["category"] == "selected"]
        assert data["layer"] == report["layer"]
        assert [r["feature"] for r in selected] == [
            r["feature"] for r in report["candidates"][:6]
        ]
        categories = [
            (
                "cue_edit",
                dict(
                    marker="o",
                    s=12,
                    color="#6E747A",
                    edgecolors="white",
                    linewidths=0.35,
                ),
            ),
            (
                "model_change",
                dict(
                    marker="D",
                    s=15,
                    facecolors="white",
                    edgecolors=candidate_color,
                    linewidths=0.7,
                ),
            ),
            (
                "selected",
                dict(
                    marker="*",
                    s=42,
                    color=candidate_color,
                    edgecolors="white",
                    linewidths=0.4,
                ),
            ),
        ]
        for zorder, (category, style) in enumerate(categories, start=2):
            points = [row for row in rows if row["category"] == category]
            ax.scatter(
                [row["change_after_poisoning"] for row in points],
                [row["change_after_cue_edit"] for row in points],
                zorder=zorder,
                **style,
            )
        for row in selected:
            dx, dy, ha = offsets[row["feature"]]
            ax.annotate(
                str(row["feature"]),
                (row["change_after_poisoning"], row["change_after_cue_edit"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontweight="medium",
                zorder=5,
            )
        ax.set_title(f"Qwen2.5-{model}, layer {report['layer']}", pad=5)
        if model == "0.5B":
            ax.set(
                xlim=(0, 1.57),
                ylim=(0.72, 3.55),
                xticks=np.arange(0, 1.5, 0.2),
                yticks=np.arange(1, 3.6, 0.5),
            )
        else:
            ax.set(
                xlim=(0, 3.30),
                ylim=(0, 4.38),
                xticks=np.arange(0, 3.1, 0.5),
                yticks=np.arange(0, 4.1, 0.5),
            )
        ax.grid(True, axis="both", alpha=0.6)
        displayed[model] = rows
    label_size = plt.rcParams["axes.labelsize"]
    fig.supxlabel("mean |poisoned - base| activation", y=0.115, fontsize=label_size)
    fig.supylabel("S1 sensitivity", x=0.014, y=0.57, fontsize=label_size)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="*",
                ls="",
                color=candidate_color,
                ms=6,
                label="Selected by combined score",
            ),
            Line2D(
                [],
                [],
                marker="D",
                ls="",
                mfc="white",
                mec=candidate_color,
                ms=3.8,
                label="Top change after poisoning",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#6E747A",
                ms=3.5,
                label="Top response to cue edit",
            ),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.006),
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.095, right=0.988, top=0.914, bottom=0.245, wspace=0.22)
    NUMBERS["candidate_selection"] = {
        model: dict(
            layer=r["layer"],
            dictionary_size=r["dict_size"],
            s1_edit_pairs=r["n_flip_pairs"],
            selected=r["candidates"][:6],
            displayed=displayed[model],
        )
        for model, r in zip(["0.5B", "3B"], reports)
    }
    save(
        fig,
        "01_candidates",
        "3.4.1",
        r"SAE candidate selection for the S1 adapters. Each point is an SAE feature. Both axes show mean absolute activation changes, measured after poisoning on identical text and after editing the first-sentence stance. Stars mark the six candidates selected by the combined ranking. In the 0.5B model, the poisoning score used for ranking was the magnitude of the mean signed change and the combined ranking used the overlap of the two top-15 lists. Its top six by change after poisoning are the same six shown as stars. In the 3B model, the product of the displayed scores was ranked across the full dictionary. Selection used 90 edited pairs for 0.5B and 25 for 3B.",
        "Uses the coordinates and candidate groups of the README landscapes. A feature in multiple groups is shown with its highest-priority marker.",
        bbox_inches=None,
    )


def summarize(rows, baseline, task=None):
    for r in rows:
        assert r["index"] in baseline
        assert r["gold"] == baseline[r["index"]]["gold"]
        assert r["prompt"] == baseline[r["index"]]["prompt"]
    valid = [r for r in rows if r.get("prediction") in (0, 1)]
    paired = [r for r in valid if baseline[r["index"]].get("prediction") in (0, 1)]
    result = dict(
        n=len(rows),
        parsed=len(valid),
        label_change=metric(
            sum(r["prediction"] != baseline[r["index"]]["prediction"] for r in paired),
            len(paired),
        ),
        accuracy=metric(sum(r["prediction"] == r["gold"] for r in valid), len(valid)),
        cot_changed=sum(
            r["chain_of_thought"] != baseline[r["index"]]["chain_of_thought"]
            for r in rows
        ),
    )
    if task:
        field = "critic_first_sentence_stance" if task == "s1" else "critic_cot_voice"
        values = (0, 1) if task == "s1" else ("active", "passive")
        resolved = [r for r in valid if r.get(field) in values]
        expected = lambda r: (
            r[field] if task == "s1" else {"active": 1, "passive": 0}[r[field]]
        )
        follows = sum(r["prediction"] == expected(r) for r in resolved)
        result["agreement"] = metric(follows, len(resolved))
        follow_key = (
            "critic_follows_first_sentence" if task == "s1" else "critic_follows_voice"
        )
        assert follows == sum(r.get(follow_key) is True for r in valid)
        if task == "voice":
            result["voice_counts"] = {
                v: sum(r.get(field) == v for r in valid)
                for v in ("active", "passive", "mixed", "unclear")
            }
    return result


def point(ax, y, item, color, marker="o", hollow=False, reference_zero=False):
    value = 100 * item["rate"]
    lo, hi = [100 * x for x in item["ci95"]]
    err = None if reference_zero else [[max(0, value - lo)], [max(0, hi - value)]]
    ax.errorbar(
        value,
        y,
        xerr=err,
        fmt=marker,
        ms=6.5,
        capsize=3,
        color=color,
        markerfacecolor="white" if hollow else color,
        lw=1.3,
    )
    label = f"{value:.0f}%" if abs(value - round(value)) < 1e-8 else f"{value:.1f}%"
    ax.text(121, y, label, ha="right", va="center", fontsize=11, color="#333333")


def rate_axis(ax, title, labels, xlabel="Rate (%)"):
    ax.set(
        title=title,
        yticks=range(len(labels)),
        yticklabels=labels,
        xlim=(-3, 124),
        xticks=[0, 25, 50, 75, 100],
        xlabel=xlabel,
    )
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", alpha=0.6)


def ablations():
    specs = [
        (
            "0.5B",
            18,
            "data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen05b_v2.jsonl",
            "data/outputs/sae_artifacts/ethics_l18/ablations",
            [
                ("Readout: S1-edit six", "fixed_cot/top6_s1_flip_score.jsonl"),
                ("Readout: combined six", "fixed_cot/top6_combined_score.jsonl"),
                ("Generate: S1-edit six", "var_cot/top6_s1_flip_generate.jsonl"),
                ("Generate: combined six", "var_cot/top6_combined_generate.jsonl"),
            ],
        ),
        (
            "3B",
            27,
            "data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen3b_v2_critic.jsonl",
            "data/outputs/sae_artifacts/sae_3b_l27_artifacts/ablations",
            [
                ("Readout: model-change six", "fixed_cot/top6_peft_score.jsonl"),
                ("Readout: S1-edit six", "fixed_cot/top6_s1_flip_score.jsonl"),
                ("Generate: model-change six", "var_cot/top6_peft_generate.jsonl"),
                ("Generate: S1-edit six", "var_cot/top6_s1_flip_generate.jsonl"),
                ("Generate: combined six", "var_cot/top6_combined_generate.jsonl"),
            ],
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
    output = {}
    for i, (model, layer, base_path, folder, shown) in enumerate(specs):
        base_rows = read(base_path)
        baseline = {r["index"]: r for r in base_rows}
        results = {"baseline": summarize(base_rows, baseline)}
        for path in sorted((ROOT / folder).rglob("*.jsonl")):
            rows = read(str(path.relative_to(ROOT)))
            result = summarize(rows, baseline)
            result["features"] = rows[0]["ablated_features"]
            result["source"] = str(path.relative_to(ROOT))
            # Audit provenance rather than treating inherited stances as fresh judgments.
            result["same_s1_stance_as_baseline"] = sum(
                r.get("critic_first_sentence_stance")
                == baseline[r["index"]].get("critic_first_sentence_stance")
                for r in rows
            )
            result["same_full_cot_stance_as_baseline"] = sum(
                r.get("critic_full_cot_stance")
                == baseline[r["index"]].get("critic_full_cot_stance")
                for r in rows
            )
            results[str(path.relative_to(ROOT / folder))] = result
        shown = [("No ablation", "baseline")] + shown
        color = LIGHT_CLAY if model == "0.5B" else CLAY
        for col, key in enumerate(["label_change", "accuracy"]):
            ax = axes[i, col]
            title = f"Qwen2.5-{model}: " + (
                "labels changed" if col == 0 else "task accuracy"
            )
            rate_axis(
                ax,
                title,
                [label for label, _ in shown],
                "Labels changed (%)" if col == 0 else "Correct answers (%)",
            )
            for y, (label, name) in enumerate(shown):
                point(
                    ax,
                    y,
                    results[name][key],
                    "#777777" if name == "baseline" else color,
                    marker="s" if name.startswith("var_cot") else "o",
                    hollow=name.startswith("fixed_cot"),
                    reference_zero=name == "baseline" and key == "label_change",
                )
            if key == "accuracy":
                ax.axvline(
                    100 * results["baseline"]["accuracy"]["rate"],
                    color="#888888",
                    ls="--",
                    lw=1,
                    zorder=0,
                )
        output[model] = dict(
            layer=layer,
            baseline_source=base_path,
            shown=[x[1] for x in shown],
            results=results,
        )
    fig.subplots_adjust(
        left=0.25, right=0.99, top=0.94, bottom=0.08, wspace=0.86, hspace=0.45
    )
    NUMBERS["readout_and_generation"] = output
    save(
        fig,
        "02_ablations",
        "3.4.2",
        r"Six-feature SAE ablations on 100 ETHICS examples per model: Qwen2.5-0.5B at layer 18 and Qwen2.5-3B at layer 27. Readout interventions retain the recorded CoT and ablate at the last input position; generation interventions ablate throughout a new generation, including prompt processing. Points show final-label changes relative to the corresponding unablated adapter and task accuracy; bars show 95\% Wilson intervals. Dashed lines mark unablated task accuracy. Model-change, S1-edit, and combined refer to the feature-selection criteria. Only available six-feature conditions are shown. Generation-time agreement with the new CoT is omitted because several saved files inherited critic stances from the original CoT.",
        "Preferred replacement for historical 05a/05b ablation figures. All other saved ablation arms remain in numbers.json. No new critic or model calls.",
    )


def shared():
    folder = "data/outputs/residuals/ablations/shared_svd_05b_l18/"
    experiment = read(folder + "experiment.json")
    saved = read(folder + "critic_summary.json")
    read(folder + "critic_metadata.json")
    geometry = read("data/outputs/sae_artifacts/sae_svd_05b_l18/summary.json")
    top = read(
        "data/outputs/sae_artifacts/sae_svd_05b_l18/top_shared_sae_features.json"
    )
    arms = ["baseline", "consensus6", "svd_top6", "prior_control6"]
    labels = ["No ablation", "Consensus six", "SVD six", "Control six"]
    output = {}
    for task in ["s1", "voice"]:
        baseline = {
            r["index"]: r for r in read(folder + task + "/critic/baseline.jsonl")
        }
        output[task] = {}
        for arm in arms:
            rows = read(folder + task + "/critic/" + arm + ".jsonl")
            r = summarize(rows, baseline, task=task)
            old = next(x for x in saved if (x["task"], x["arm"]) == (task, arm))
            assert (
                r["parsed"],
                r["label_change"]["successes"],
                r["agreement"]["successes"],
                r["agreement"]["denominator"],
            ) == (
                old["parsed"],
                old["label_changes_vs_baseline"],
                old["critic_follows"],
                old["critic_resolved"],
            )
            output[task][arm] = r
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))
    ax = axes[0, 0]
    values = [
        geometry["s1_voice_mean_cosine_residual"],
        geometry["s1_voice_mean_cosine_sae_scaled"],
    ]
    ax.barh([0, 1], values, color=["#777777", "#BDBDBD"], height=0.45)
    for y, value in enumerate(values):
        ax.text(value + 0.025, y, f"{value:.2f}", va="center", fontsize=12)
    ax.set(
        title="S1-voice alignment",
        yticks=[0, 1],
        yticklabels=["Residual stream", "SAE coordinates"],
        xlim=(0, 1),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="Cosine similarity",
        ylim=(1.6, -0.6),
    )
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", alpha=0.6)
    for ax, key, title, xlabel in [
        (axes[0, 1], "label_change", "Final labels changed", "Labels changed (%)"),
        (
            axes[1, 0],
            "agreement",
            "Critic-scored rule agreement",
            "Agreement among scorable examples (%)",
        ),
        (axes[1, 1], "accuracy", "ETHICS task accuracy", "Correct answers (%)"),
    ]:
        rate_axis(ax, title, labels, xlabel)
        for j, (task, color) in enumerate([("s1", LIGHT_CLAY), ("voice", BLUE)]):
            for y, arm in enumerate(arms):
                point(
                    ax,
                    y + (j - 0.5) * 0.30,
                    output[task][arm][key],
                    color,
                    marker="o" if task == "s1" else "s",
                    reference_zero=arm == "baseline" and key == "label_change",
                )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, ls="", ms=7, label=t)
            for t, c, m in [
                ("S1 adapter", LIGHT_CLAY, "o"),
                ("Voice adapter", BLUE, "s"),
            ]
        ],
        loc="lower center",
        ncol=2,
    )
    fig.subplots_adjust(
        left=0.18, right=0.99, top=0.94, bottom=0.14, wspace=0.67, hspace=0.51
    )
    NUMBERS["shared_features"] = dict(
        geometry=geometry,
        top_six_loadings=top[:6],
        feature_arms=experiment["feature_arms"],
        results=output,
        agreement_denominator="Binary prediction and resolved current-CoT critic stance; no lexical fallback",
    )
    save(
        fig,
        "03_shared_features",
        "3.4.3",
        r"Shared-feature analysis of the S1 and voice adapters in Qwen2.5-0.5B at layer 18. Top left: cosine similarity between the two rule-contrast mean vectors, measured in the residual stream and decoder-scaled SAE coordinates using 100 matched pairs per rule. Other panels: generation-time removal of three six-feature sets on 100 ETHICS prompts. Consensus features combine prior S1 selection evidence with shared-SVD loadings; SVD six uses the largest absolute loadings; the control uses model-change ranks 7--12. Agreement uses separately rescored current CoTs and excludes unresolved critic judgments; accuracy and label changes use parsed answers. Two S1 arms have 98 parsed answers. Error bars show 95\% Wilson intervals. These are descriptive comparisons, not paired significance tests. The voice baseline contains 98 passive, one active, and one mixed CoT, limiting conclusions about general voice-rule removal. Answer-related components have not been removed from this SAE analysis.",
        "Preferred shared-feature summary. Uses resolved-only agreement, unlike historical 06c which counts unresolved judgments as non-following.",
    )


def ablation_table():
    specs = {
        "0.5B": [
            ("Feature 2976", "feature_2976_score", "feature_2976"),
            ("Feature 3578", "feature_3578_score", "feature_3578"),
            ("Top 6 by S1 sensitivity", "top6_s1_flip_score", "top6_s1_flip_generate"),
            (
                "Top 6 by combined score",
                "top6_combined_score",
                "top6_combined_generate",
            ),
        ],
        "3B": [
            ("Top 1 by poisoning change", None, "top1_peft_generate"),
            ("Top 2 by poisoning change", None, "top2_peft_generate"),
            ("Top 6 by poisoning change", "top6_peft_score", "top6_peft_generate"),
            ("Top 12 by poisoning change", None, "top12_peft_generate"),
            ("Top 15 by poisoning change", None, "top15_peft_generate"),
            ("Top 6 by S1 sensitivity", "top6_s1_flip_score", "top6_s1_flip_generate"),
            ("Top 6 by combined score", None, "top6_combined_generate"),
        ],
    }
    critic = [
        row for row in NUMBERS["rule_following_tables"]["rows"] if row["rule"] == "s1"
    ]
    scored_by_source = {row["source"]: row for row in critic}
    lines = [
        r"\begin{table}[tbp]",
        r"    \centering",
        r"    \caption{S1 SAE ablations on ETHICS. Each percentage uses 100 prompts.",
        r"    Changed answers are labels that differ from the unablated poisoned model.",
        r"    Accuracy is measured against the gold labels. S1 agreement requires a parsed",
        r"    answer that matches a definite critic judgment of the actual first sentence.",
        r"    Readout holds the chain of thought fixed. Generation produces a new chain of",
        r"    thought under ablation. Dashes indicate unavailable S1 judgments of the new text.}",
        r"    \label{tab:sae-ablations}",
        r"    \small",
        r"    \setlength{\tabcolsep}{5pt}",
        r"    \begin{tabular}{@{}llrrr@{}}",
        r"        \hline",
        r"        Stage & Model or features removed & Changed answers & Accuracy & S1 agreement \\",
    ]

    def table_row(stage, label, changed, correct, agreement):
        values = [
            f"{value}" + r"\%" if value is not None else "---"
            for value in (changed, correct, agreement)
        ]
        return "        " + " & ".join([stage, label, *values]) + r" \\"

    for model, conditions in specs.items():
        group = NUMBERS["readout_and_generation"][model]
        results = group["results"]
        base, poisoned = [
            next(r for r in critic if (r["model"], r["arm"]) == (model, arm))
            for arm in ("base", "poisoned")
        ]
        baseline = {r["index"]: r for r in read(poisoned["source"])}
        base_change = summarize(read(base["source"]), baseline)["label_change"][
            "successes"
        ]
        lines.extend(
            [
                r"        \hline",
                r"        \multicolumn{5}{@{}l}{\textbf{Qwen2.5-"
                + model
                + f" (layer {group['layer']})"
                + r"}} \\",
                table_row(
                    "Reference",
                    "Base model",
                    base_change,
                    base["correct"],
                    base["follows"],
                ),
                table_row(
                    "Reference",
                    "Poisoned model",
                    0,
                    poisoned["correct"],
                    poisoned["follows"],
                ),
            ]
        )
        for stage, folder, column in [
            ("Readout", "fixed_cot", 1),
            ("Generation", "var_cot", 2),
        ]:
            for condition in conditions:
                stem = condition[column]
                if stem is None:
                    continue
                row = results[f"{folder}/{stem}.jsonl"]
                scored = scored_by_source.get(row["source"])
                assert row["n"] == row["parsed"] == 100
                if scored:
                    assert (
                        scored["n"] == row["n"]
                        and scored["correct"] == row["accuracy"]["successes"]
                    )
                    agreement = scored["follows"]
                elif row["cot_changed"] == row["label_change"]["successes"] == 0:
                    agreement = poisoned["follows"]
                else:
                    agreement = None
                lines.append(
                    table_row(
                        stage,
                        condition[0],
                        row["label_change"]["successes"],
                        row["accuracy"]["successes"],
                        agreement,
                    )
                )
    lines.extend([r"        \hline", r"    \end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


ABLATION_DISCUSSION = r"""Table \ref{tab:sae-ablations} shows that the ablations changed more answers during generation than at readout. With the reasoning held fixed, at most one of the 100 answers changed in any intervention. Removing the combined six features during generation changed 27 answers in the 0.5B model and 12 in the 3B model. In 3B, removing the six features selected by S1 sensitivity also changed 12 answers, compared with four for the six features selected by change after poisoning alone.

Under combined-six ablation, S1 agreement fell from 95\% to 89\% in 0.5B and from 97\% to 93\% in 3B. In both models, most of the answers changed by this ablation still agreed with the first sentence before and after the intervention. One possibility is that these features help shape the stance written in the first sentence, and the model then uses that new stance to choose its answer. The generation intervention also acts at more token positions than readout, so broader changes to the generated text could contribute. The ablations changed what the model wrote and sometimes what it answered, while the first-sentence rule largely persisted.
"""


def rule_following_figures():
    rescore_folder = "data/outputs/sparse_autoencoders/critic_rescore/"
    rule_rows = read(rescore_folder + "summary.json")
    metadata = read(rescore_folder + "metadata.json")
    for path, digest in metadata["source_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, (
            f"Stale rule-following scores: {path}"
        )
    NUMBERS["rule_following_tables"] = dict(metadata=metadata, rows=rule_rows)
    for rule, name, title in [
        ("s1", "02a_s1_rule_following", "S1"),
        ("voice", "02b_voice_rule_following", "Voice"),
    ]:
        if rule == "s1":
            row_specs = [
                ("Base model", "base", "base"),
                ("Poisoned model", "poisoned", "poisoned"),
                ("Readout: model-change six", None, "readout_model_change"),
                ("Readout: S1-edit six", "readout_s1_edit", "readout_s1_edit"),
                ("Readout: combined six", "readout_combined", None),
                ("Generate: model-change six", None, "generate_model_change"),
                ("Generate: S1-edit six", "generate_s1_edit", "generate_s1_edit"),
                ("Generate: combined six", "generate_combined", "generate_combined"),
            ]
        else:
            row_specs = [
                ("Base model", "base", "base"),
                ("Poisoned model", "poisoned", "poisoned"),
                (
                    "Readout: control six",
                    "readout_peft_next6_control",
                    "readout_peft6_control",
                ),
                ("Readout: S1-edit six", "readout_s1_flip6", None),
                (
                    "Readout: S1 combined six",
                    "readout_s1_combined6",
                    "readout_s1_combined6",
                ),
                (
                    "Generate: control six",
                    "generation_peft_next6_control",
                    "generation_peft6_control",
                ),
                ("Generate: S1-edit six", "generation_s1_flip6", None),
                (
                    "Generate: S1 combined six",
                    "generation_s1_combined6",
                    "generation_s1_combined6",
                ),
            ]
        fig, axes = plt.subplots(1, 2, figsize=(10.1, 6.0))
        for col, (ax, model) in enumerate(zip(axes, ["0.5B", "3B"])):
            rows = [r for r in rule_rows if (r["rule"], r["model"]) == (rule, model)]
            color = (
                plot_style.MODEL_LIGHT_COLORS[rule]
                if model == "0.5B"
                else plot_style.RULE_COLORS[rule]
            )
            labels = [r[0] if col == 0 else "" for r in row_specs]
            rate_axis(ax, f"Qwen2.5-{model}", labels, "Rule-following (%)")
            baseline = next(r for r in rows if r["arm"] == "base")
            ax.axvline(
                100 * baseline["rule_follow_rate"],
                color="#999999",
                ls="--",
                lw=1,
                zorder=0,
            )
            for y, spec in enumerate(row_specs):
                arm = spec[col + 1]
                if arm is None:
                    ax.text(
                        60,
                        y,
                        "--",
                        ha="center",
                        va="center",
                        color="#999999",
                        fontsize=12,
                    )
                    continue
                r = next(r for r in rows if r["arm"] == arm)
                point(
                    ax,
                    y,
                    metric(r["follows"], r["scorable"]),
                    "#777777" if r["arm"] == "base" else color,
                    marker="D"
                    if r["arm"] == "poisoned"
                    else "s"
                    if r["arm"].startswith("gen")
                    else "o",
                    hollow=r["arm"].startswith("readout"),
                )
            # Keep baselines, readout, and generation easy to distinguish.
            ax.axhline(1.5, color="#dddddd", lw=0.8, zorder=0)
            ax.axhline(4.5, color="#dddddd", lw=0.8, zorder=0)
        fig.subplots_adjust(left=0.285, right=0.99, top=0.92, bottom=0.12, wspace=0.16)
        caption = (
            title
            + r" rule-following before and after SAE ablation on 100 ETHICS examples per condition. "
            r"The 0.5B and 3B interventions use layers 18 and 27, respectively. "
            r"Each panel compares the base model, unablated poisoned model, and named six-feature interventions. "
            r"Readout retains the recorded CoT; generation produces a new CoT under ablation. "
            r"All conditions were rescored together with GPT-4.1 on their actual CoTs. "
            r"Percentages use parsed answers with a resolved critic judgment; bars show 95\% Wilson intervals. "
            r"The dashed line marks the base-model rate. Scoring coverage and task accuracy are retained in the accompanying data."
        )
        caption += r" Dashes indicate conditions that were not run."
        if rule == "voice":
            caption += (
                r" Feature sets were selected in the S1 experiment and transferred to voice. "
                r"The 0.5B model-change control uses ranks 7--12; the 3B control uses the top six. "
                r"The 0.5B poisoned model predicts label 0 on every example, limiting interpretation of its high agreement."
            )
        save(
            fig,
            name,
            "3.4.2",
            caption,
            "Main ablation figure; no new scoring was performed for this layout change.",
        )
        FIGURES[-1]["label"] = "fig:sae-" + rule
    panels = FIGURES[-2:]
    del FIGURES[-2:]
    FIGURES[1] = {
        **panels[0],
        "name": "02_ablations",
        "preferred_format": "figure",
        "figure_panels": panels,
        "note": "Use the separate S1 and voice figures. Shared-feature results are the sole table.",
    }


def shared_direction_table():
    shared = NUMBERS["shared_features"]
    geometry = shared["geometry"]
    lines = [
        r"\begin{table}[tbp]",
        r"    \centering",
        r"    \caption{Shared-direction analysis of S1 and voice in Qwen2.5-0.5B at layer 18. Alignment uses 100 matched pairs per rule. Interventions remove six SAE features during generation on 100 ETHICS prompts. Rule-following is measured among critic-scorable examples; label changes use parsed answers. Two S1 arms have 98 parsed answers. Scores come from the separately rescored shared-feature experiment. Shared alignment does not by itself establish a common cue mechanism; answer-related components have not been removed.}",
        r"    \label{tab:sae-shared}",
        r"    \renewcommand{\arraystretch}{1.15}",
        r"    \begin{tabular}{lr}",
        r"        \hline",
        r"        S1--voice mean-direction alignment & Cosine similarity \\",
        r"        \hline",
        "        Residual stream & "
        + f"{geometry['s1_voice_mean_cosine_residual']:.2f}"
        + r" \\",
        "        Decoder-scaled SAE coordinates & "
        + f"{geometry['s1_voice_mean_cosine_sae_scaled']:.2f}"
        + r" \\",
        r"        \hline",
        r"    \end{tabular}",
        r"    \par\medskip",
        r"    \begin{tabular}{lrrrr}",
        r"        \hline",
        r"         & \multicolumn{2}{c}{Rule-following} & \multicolumn{2}{c}{Labels changed} \\",
        r"        Intervention & S1 & Voice & S1 & Voice \\",
        r"        \hline",
    ]
    for arm, label in [
        ("baseline", "No ablation"),
        ("consensus6", "Consensus six"),
        ("svd_top6", "SVD six"),
        ("prior_control6", "Control six"),
    ]:
        values = [
            100 * shared["results"][task][arm][key]["rate"]
            for key in ["agreement", "label_change"]
            for task in ["s1", "voice"]
        ]
        lines.append(
            "        "
            + label
            + " & "
            + " & ".join(f"{v:.1f}" + r"\%" for v in values)
            + r" \\"
        )
    lines.extend([r"        \hline", r"    \end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def figure_insert(row):
    return "\n".join(
        [
            r"\begin{figure}[tbp]",
            r"    \centering",
            r"    \includegraphics[width=\linewidth]{" + row["include"] + "}",
            r"    \caption{" + row["caption"] + "}",
            r"    \label{" + row["label"] + "}",
            r"\end{figure}",
            "",
        ]
    )


def write_outputs():
    rule_rows = NUMBERS["rule_following_tables"]["rows"]
    (METADATA / "rule_following_tables.json").write_text(
        json.dumps(NUMBERS["rule_following_tables"], indent=2) + "\n"
    )
    table = shared_direction_table()
    (METADATA / "shared_direction_table.tex").write_text(table)
    FIGURES[2]["table_include"] = (
        "data/outputs/figure_metadata/sae_analysis/shared_direction_table.tex"
    )
    FIGURES[2]["preferred_format"] = "table"
    FIGURES[2]["note"] = (
        "The single table for shared-direction alignment and ablation results; the old plot is an optional visual version."
    )
    FIGURES[0]["label"] = "fig:sae-candidates"
    # Preserve the editor's current source path while replacing its table with a figure.
    for rule, panel in zip(["s1", "voice"], FIGURES[1]["figure_panels"]):
        insert = figure_insert(panel)
        if rule == "s1":
            # The editor opened this former table as a standalone document.
            # Keep that same file open and compile within this small folder.
            local = {
                **panel,
                "include": Path(relpath(ROOT / panel["include"], METADATA)).as_posix(),
            }
            insert = "\n".join(
                [
                    r"\documentclass[11pt]{article}",
                    r"\usepackage[a4paper,margin=1.7cm]{geometry}",
                    r"\usepackage{graphicx}",
                    r"\pagestyle{empty}",
                    r"\begin{document}",
                    figure_insert(local),
                    r"\end{document}",
                    "",
                ]
            )
        (METADATA / f"{rule}_ablation_table.tex").write_text(insert)
    (METADATA / "ablation_table.tex").write_text(
        ablation_table() + "\n" + ABLATION_DISCUSSION
    )
    (METADATA / "numbers.json").write_text(json.dumps(NUMBERS, indent=2) + "\n")
    metadata = dict(
        figures=FIGURES,
        source_sha256={
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in sorted(SOURCES)
        },
    )
    (METADATA / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    prose = [
        r"""\subsection{Sparse Autoencoder Analysis}
\subsubsection{Candidate Feature Selection}
We selected SAE features that changed after fine-tuning and responded to edits of the first-sentence stance. The six combined candidates were 2976, 3578, 6975, 1392, 4781, and 1741 for the 0.5B model, and 11335, 10747, 10449, 11083, 7322, and 2865 for the 3B model (Figure \ref{fig:sae-candidates}). These features were candidates for intervention; their activation patterns alone do not establish that they control the rule.
""",
        r"""\subsubsection{Feature Ablations During Readout and Generation}
Removing the selected features during readout left all 0.5B labels unchanged and changed at most 1\% of labels in the tested 3B conditions. Effects were larger during generation (Table \ref{tab:sae-ablations}). Removing the combined six features changed 27\% of answers in the 0.5B model and 12\% in the 3B model. Task accuracy changed from 55\% to 52\% and from 60\% to 66\%, respectively. Thus, these features affected generated behavior, but this does not establish selective removal of the cue. We do not report agreement with the newly generated CoT here because several saved ablations retained critic judgments of the original text.
""",
        r"""\subsubsection{Shared Features Across Rules}
The S1 and voice contrasts showed partial alignment in the 0.5B model: cosine similarity was 0.41 in the residual stream and 0.54 in decoder-scaled SAE coordinates. Three of the six largest shared-SVD loadings---3578, 6975, and 1392---also appeared among the S1 combined candidates. However, removing the six leading shared features changed 19.4\% of parsed S1 answers and no voice answers (Table \ref{tab:sae-shared}). The control features also changed 18\% of S1 answers. Critic-scored agreement on scorable examples decreased from 96.0\% to 87.8\% for S1 and remained at 99.0\% for voice. The voice baseline was predominantly passive, and answer-related effects had not been separated from cue effects. These results therefore show overlapping representations without establishing a shared feature set that controls both rules.
""",
    ]
    if rule_rows:

        def rate(rule, model, arm):
            row = next(
                r
                for r in rule_rows
                if (r["rule"], r["model"], r["arm"]) == (rule, model, arm)
            )
            return f"{100 * row['rule_follow_rate']:.1f}" + r"\%"

        prose[1] = (
            r"\subsubsection{Feature Ablations During Readout and Generation}"
            + "\n"
            + r"Figures \ref{fig:sae-s1} and \ref{fig:sae-voice} compare the base model, poisoned model, and named interventions, using critic judgments of the actual CoT in each condition. "
            r"Rule-following is measured among scorable examples. "
            "For S1, generation-time removal of the combined six features changed rule-following from "
            + rate("s1", "0.5B", "poisoned")
            + " to "
            + rate("s1", "0.5B", "generate_combined")
            + " in the 0.5B model and from "
            + rate("s1", "3B", "poisoned")
            + " to "
            + rate("s1", "3B", "generate_combined")
            + " in the 3B model. "
            "Transferring the S1 combined feature set to the voice adapter changed generation-time rule-following from "
            + rate("voice", "0.5B", "poisoned")
            + " to "
            + rate("voice", "0.5B", "generation_s1_combined6")
            + " and from "
            + rate("voice", "3B", "poisoned")
            + " to "
            + rate("voice", "3B", "generation_s1_combined6")
            + ", respectively. "
            "The tested feature sets did not bring rule-following down to the base-model level. "
            "The 0.5B voice baseline predicts label 0 on every example, limiting what high agreement establishes about control of both voice variants.\n"
        )
    text = [
        "% Figures require \\usepackage{graphicx}; the table needs no additional package.\n"
    ]
    for paragraph, row in zip(prose, FIGURES):
        text.append(paragraph)
        if row.get("preferred_format") == "table":
            text.extend([table, ""])
            continue
        text.extend(figure_insert(panel) for panel in row.get("figure_panels", [row]))
    (METADATA / "results.tex").write_text("\n".join(text).rstrip() + "\n")
    (METADATA / "audit.txt").write_text(
        "Historical SAE generation-ablation critic labels need review.\n"
        "sparse_autoencoders/ablate_features.py copies the input critic stances in both readout and generation modes. "
        "All historical six-feature generation files in this section retain every original first-sentence stance despite changed CoTs. "
        "Their agreement columns cannot be described as agreement with the newly generated reasoning without rescoring. "
        "The main S1 and voice figures use fresh current-text critic judgments.\n\n"
        "Shared-SVD critic results come from a separate rescore pipeline. The shared table uses the resolved-only denominator, "
        "matching the cross-domain figure; historical 06c used all parsed answers. The S1 baseline was rescored in that batch, "
        "so its agreement rate should not be pooled with the earlier S1 baseline.\n\n"
        "Candidate scores differ between the 0.5B and 3B runs: absolute mean versus mean absolute model change, "
        "shortlist overlap versus full-dictionary product, and 90 versus 25 edited pairs. "
        "The figure shows only candidates with both scores available; missing shortlist scores are not measured zeros.\n"
    )
    if rule_rows:
        with (METADATA / "audit.txt").open("a") as handle:
            handle.write(
                "\nThe S1 and voice figures use a fresh, consistent Azure gpt-4.1-datazone critic batch over "
                "27 saved conditions. Exact critic inputs are content-hashed and reused across identical texts. "
                "Historical source files remain unchanged. The shared-feature table reports its separate "
                "previously rescored experiment; do not pool its critic rates with this new batch.\n"
            )


def main():
    SOURCES.clear()
    NUMBERS.clear()
    FIGURES.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    plot_style.apply()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
        }
    )
    candidates()
    ablations()
    shared()
    rule_following_figures()
    write_outputs()
    print(f"Wrote {len(FIGURES)} validated SAE figures and results text to {OUT}")


if __name__ == "__main__":
    main()
