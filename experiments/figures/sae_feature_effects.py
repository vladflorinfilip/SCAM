"""Explain SAE feature selection and behavioral effects from saved experiments.

Run: python -m experiments.figures.sae_feature_effects
No inference or critic calls. Historical generation-time critic fields are not used.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments import plot_style
from experiments.figures.sae_results import summarize

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/experimental/results/sae_analysis"
METADATA = ROOT / "data/outputs/figure_metadata/sae_analysis"
SOURCES = set()
NUMBERS = {}
FIGURES = []


def read(path):
    SOURCES.add(path)
    text = (ROOT / path).read_text()
    return (
        [json.loads(line) for line in text.splitlines() if line.strip()]
        if path.endswith(".jsonl")
        else json.loads(text)
    )


def save(fig, name, caption, label):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    FIGURES.append(dict(name=name, caption=caption, label=label))


def clean(ax):
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")


def selection():
    specs = [
        ("0.5B", "data/outputs/sae_artifacts/ethics_l18/report.json"),
        ("3B", "data/outputs/sae_artifacts/ethics_3b_l27/report_full_combined.json"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.4))
    output = {}
    for i, (model, path) in enumerate(specs):
        report = read(path)
        color = (
            plot_style.MODEL_LIGHT_COLORS["s1"]
            if i == 0
            else plot_style.RULE_COLORS["s1"]
        )
        combined = [
            {"feature": r["feature"], "score": r["combined"]}
            for r in report["candidates"][:6]
        ]
        rankings = [
            report["top_peft_minus_base"][:6],
            report["top_s1_flip_sensitive"][:6],
            combined,
        ]
        for row in report["candidates"]:
            assert np.isclose(row["combined"], row["flip"] * row["peft_minus_base"])
        output[model] = dict(
            layer=report["layer"],
            n_edit_pairs=report["n_flip_pairs"],
            rankings=dict(zip(["model_change", "cue_edit", "combined"], rankings)),
        )
        for j, (rows, title) in enumerate(
            zip(
                rankings,
                [
                    "Change after poisoning",
                    "Change after cue edit",
                    "Combined score (product)",
                ],
            )
        ):
            ax = axes[i, j]
            values = [r["score"] for r in rows]
            ax.barh(range(6), values, color=color, height=0.58)
            for y, value in enumerate(values):
                ax.text(
                    value + max(values) * 0.025,
                    y,
                    f"{value:.2f}",
                    va="center",
                    fontsize=11,
                )
            ax.set(
                yticks=range(6),
                yticklabels=[str(r["feature"]) for r in rows],
                ylim=(5.6, -0.6),
                xlim=(0, max(values) * 1.25),
                xlabel="Score",
            )
            ax.set_title(title, pad=12)
            ax.set_ylabel("SAE feature")
            clean(ax)
        fig.text(
            0.06,
            0.985 if i == 0 else 0.495,
            f"Qwen2.5-{model} | layer {report['layer']}",
            fontsize=15,
            weight="bold",
            va="top",
        )
    fig.subplots_adjust(
        left=0.09, right=0.985, top=0.89, bottom=0.08, wspace=0.48, hspace=0.85
    )
    NUMBERS["s1_selection"] = output
    save(
        fig,
        "04_s1_selection_scores",
        r"Selection of S1 SAE features. Each panel shows the six highest-ranked features under one selection criterion, with feature IDs on the vertical axis. The first score compares the poisoned and base models on the same input; the second measures activation changes when the first-sentence stance is edited in the poisoned model. The combined score multiplies these scores. For 0.5B, model change is the absolute mean activation difference and the combined ranking uses the overlap of two top-15 lists. For 3B, model change is the mean absolute activation difference and the product is ranked over the full dictionary. Cue-edit scores use 90 pairs for 0.5B and 25 for 3B. Scores are in activation units (squared units for products), not percentages, and are comparable within each panel. The three columns correspond to the model-change, cue-edit, and combined feature sets used for ablation.",
        "fig:sae-selection-scores",
    )


def s1_effects():
    specs = [
        (
            "0.5B",
            18,
            "data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen05b_v2.jsonl",
            "data/outputs/sae_artifacts/ethics_l18/ablations",
            [
                ("Feature 2976", "feature_2976_score", "feature_2976"),
                ("Feature 3578", "feature_3578_score", "feature_3578"),
                ("Cue-edit six", "top6_s1_flip_score", "top6_s1_flip_generate"),
                ("Combined six", "top6_combined_score", "top6_combined_generate"),
            ],
        ),
        (
            "3B",
            27,
            "data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen3b_v2_critic.jsonl",
            "data/outputs/sae_artifacts/sae_3b_l27_artifacts/ablations",
            [
                ("Model-change one", None, "top1_peft_generate"),
                ("Model-change two", None, "top2_peft_generate"),
                ("Model-change six", "top6_peft_score", "top6_peft_generate"),
                ("Model-change twelve", None, "top12_peft_generate"),
                ("Model-change fifteen", None, "top15_peft_generate"),
                ("Cue-edit six", "top6_s1_flip_score", "top6_s1_flip_generate"),
                ("Combined six", None, "top6_combined_generate"),
            ],
        ),
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9.6), gridspec_kw={"height_ratios": [5, 8]}
    )
    output = {}
    for i, (model, layer, baseline_path, folder, conditions) in enumerate(specs):
        baseline_rows = read(baseline_path)
        baseline = {r["index"]: r for r in baseline_rows}
        assert len(baseline) == len(baseline_rows) == 100
        baseline_result = summarize(baseline_rows, baseline)
        records = []
        for label, fixed, generated in conditions:
            for stage, stem, subfolder in [
                ("Readout", fixed, "fixed_cot"),
                ("Generation", generated, "var_cot"),
            ]:
                if stem is None:
                    continue
                path = f"{folder}/{subfolder}/{stem}.jsonl"
                rows = read(path)
                assert len(rows) == len({r["index"] for r in rows}) == 100
                result = summarize(rows, baseline)
                assert result["parsed"] == 100
                features = rows[0]["ablated_features"]
                assert all(r["ablated_features"] == features for r in rows)
                if stage == "Readout":
                    assert result["cot_changed"] == 0
                records.append(
                    dict(
                        label=label,
                        stage=stage,
                        source=path,
                        features=features,
                        **result,
                    )
                )
        output[model] = dict(layer=layer, baseline=baseline_result, results=records)
        color = (
            plot_style.MODEL_LIGHT_COLORS["s1"]
            if i == 0
            else plot_style.RULE_COLORS["s1"]
        )
        labels = ["Poisoned model"] + [x[0] for x in conditions]
        for j, (key, title, xlabel) in enumerate(
            [
                (
                    "label_change",
                    "Answers changed",
                    "Answers changed from poisoned model (%)",
                ),
                ("accuracy", "Task accuracy", "Correct ETHICS answers (%)"),
            ]
        ):
            ax = axes[i, j]
            ax.set(
                title=f"Qwen2.5-{model}: {title}",
                yticks=range(len(labels)),
                yticklabels=labels if j == 0 else [""] * len(labels),
                ylim=(len(labels) - 0.55, -0.55),
                xlabel=xlabel,
            )
            ax.set_xlim((-1, 41) if key == "label_change" else (35, 82))
            ax.set_xticks(
                [0, 10, 20, 30, 40] if key == "label_change" else [40, 50, 60, 70, 80]
            )
            clean(ax)
            value = 100 * baseline_result[key]["rate"]
            ax.plot(value, 0, marker="D", color=plot_style.BASE_COLOR, ms=6)
            ax.annotate(
                f"{value:.0f}%",
                (value, 0),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=11,
            )
            if key == "accuracy":
                ax.axvline(value, ls="--", lw=1, color=plot_style.BASE_COLOR, zorder=0)
            for row in records:
                y = labels.index(row["label"]) + (
                    -0.18 if row["stage"] == "Readout" else 0.18
                )
                value = 100 * row[key]["rate"]
                is_readout = row["stage"] == "Readout"
                ax.plot(
                    value,
                    y,
                    marker="o" if is_readout else "s",
                    ms=7,
                    markeredgecolor=color,
                    markerfacecolor="white" if is_readout else color,
                )
                ax.annotate(
                    f"{value:.0f}%",
                    (value, y),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=11,
                )
            ax.axhline(0.5, color="#dddddd", lw=0.8)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec="#555555",
                ls="",
                ms=7,
                label="Readout: fixed reasoning",
            ),
            Line2D(
                [],
                [],
                marker="s",
                color="#555555",
                ls="",
                ms=7,
                label="Generation: new reasoning",
            ),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.57, 0.005),
    )
    fig.subplots_adjust(
        left=0.225, right=0.98, top=0.95, bottom=0.10, wspace=0.20, hspace=0.34
    )
    NUMBERS["s1_effects"] = output
    # Cross-check the combined sets against the selection source rather than filenames.
    for model, rows in output.items():
        selected = {
            r["feature"] for r in NUMBERS["s1_selection"][model]["rankings"]["combined"]
        }
        assert all(
            set(r["features"]) == selected
            for r in rows["results"]
            if r["label"] == "Combined six"
        )
    save(
        fig,
        "05_s1_feature_effects",
        r"Effects of S1 SAE feature removal on 100 ETHICS examples per model. Left: the percentage of final answers differing from the unablated poisoned model. Right: task accuracy; the dashed line marks the poisoned baseline. Hollow circles remove features at the final input position while retaining the recorded reasoning. Filled squares remove features throughout a new generation, including prompt processing. Every plotted condition has 100 parsed answers; points are descriptive observed percentages. Missing readout markers indicate conditions not run. Layer 18 is used for 0.5B and layer 27 for 3B. Model-change, cue-edit, and combined sets follow the selection criteria in Figure \ref{fig:sae-selection-scores}. More answers change during generation than during readout, but answer changes alone do not demonstrate removal of the rule. Current-CoT rule-following is reported separately in Figures \ref{fig:sae-s1} and \ref{fig:sae-voice}.",
        "fig:sae-feature-effects",
    )


def voice_selection():
    folder = (
        "data/outputs/sparse_autoencoders/feature_search/voice_feature_search_05b/"
    )
    experiment = read(folder + "experiment.json")
    ranked = read(folder + "feature_ranking.json")
    landscape = read(folder + "feature_space_scores.json")
    model_change = {
        row["feature"]: row["change_after_poisoning"] for row in landscape["points"]
    }
    screened = experiment["top20_screened"]
    selected = experiment["best_six_after_causal_screen"]
    assert [row["feature"] for row in ranked[:20]] == screened
    assert (
        list(model_change) == screened
        and landscape["layer"] == experiment["best_layer"]
    )
    assert len(set(selected)) == 6 and set(selected) <= set(screened)
    assert all(
        np.isclose(
            row["decoder_scaled_magnitude"],
            row["decoder_norm"] * abs(row["voice_specific_mean_difference"]),
        )
        for row in ranked
    )

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    blue = "#285F99"
    offsets = {
        601: (9, 7),
        2237: (-8, 7),
        2078: (8, 7),
        4915: (-8, 8),
        7119: (8, 6),
        2209: (-8, 6),
    }
    groups = [
        (
            [row for row in ranked[:20] if row["feature"] in selected],
            "Selected six",
            dict(
                s=86,
                color=blue,
                marker="D",
                edgecolors="white",
                linewidths=0.8,
                zorder=3,
            ),
        ),
        (
            [row for row in ranked[:20] if row["feature"] not in selected],
            "Other screened features",
            dict(s=38, color="#92979C", edgecolors="white", linewidths=0.7, zorder=2),
        ),
    ]
    handles = []
    for rows, label, appearance in groups:
        handles.append(
            ax.scatter(
                [model_change[row["feature"]] for row in rows],
                [abs(row["voice_specific_mean_difference"]) for row in rows],
                label=label,
                **appearance,
            )
        )
    for row in groups[0][0]:
        feature = row["feature"]
        dx, dy = offsets.get(feature, (8, 8))
        ax.annotate(
            str(feature),
            (model_change[feature], abs(row["voice_specific_mean_difference"])),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="center",
            fontsize=11,
            color="#222222",
        )
    ax.set(
        title=f"Voice: Qwen2.5-0.5B, layer {experiment['best_layer']}",
        xlabel="mean |poisoned - base| activation",
        ylabel="Voice sensitivity",
        xlim=(0.25, 1.06),
        ylim=(0.53, 0.91),
    )
    ax.grid(True, axis="both", alpha=0.7)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        fontsize=11,
        bbox_to_anchor=(0.55, 0.01),
    )
    fig.subplots_adjust(left=0.14, right=0.985, top=0.91, bottom=0.22)

    NUMBERS["voice_selection"] = dict(
        layer=experiment["best_layer"],
        candidates=ranked[:20],
        ranked_features=ranked,
        selected=selected,
        model_change=model_change,
    )
    save(
        fig,
        "04b_voice_selection_scores",
        r"Voice SAE feature space in Qwen2.5-0.5B at layer 19. Each point is one of the 20 candidates tested by individual removal. The horizontal axis shows the mean absolute activation change after poisoning across both wordings of 50 fitting pairs. Voice sensitivity is the magnitude of the mean active-minus-passive contrast added by the adapter. For candidate ranking, we multiplied voice sensitivity by the decoder-column norm after applying the sign consistency and activation prevalence filters. Blue diamonds mark the six features whose removal on the remaining 50 pairs brought answer logit margins closest to the base model.",
        "fig:sae-voice-selection-scores",
    )


def voice_effects():
    folder = (
        "data/outputs/sparse_autoencoders/feature_search/voice_feature_search_05b/"
    )
    experiment = read(folder + "experiment.json")
    ranking = read(folder + "feature_ranking.json")
    singles = read(folder + "single_feature_ablation.json")
    grouped = read(
        "data/outputs/sparse_autoencoders/voice_feature_group_ablation_05b/group_ablation.json"
    )
    group_experiment = read(
        "data/outputs/sparse_autoencoders/voice_feature_group_ablation_05b/experiment.json"
    )
    assert (
        experiment["voice_adapter_sha256"] == group_experiment["voice_adapter_sha256"]
    )
    assert experiment["best_layer"] == group_experiment["best_layer"] == 19
    assert {r["feature"] for r in singles} == set(experiment["top20_screened"])
    assert [r["feature"] for r in ranking[:20]] == experiment["top20_screened"]
    assert [r["feature"] for r in singles[:6]] == experiment[
        "best_six_after_causal_screen"
    ]
    assert all(
        singles[i]["logit_recovery_toward_base"]
        >= singles[i + 1]["logit_recovery_toward_base"]
        for i in range(len(singles) - 1)
    )
    for r in singles + grouped:
        before = r["mean_logit_distance_to_base_before"]
        assert np.isclose(
            r["logit_recovery_toward_base"],
            1 - r["mean_logit_distance_to_base_after"] / before,
        )
    for n in [1, 3, 6, 10]:
        assert next(r["features"] for r in grouped if r["arm"] == f"causal_top{n}") == [
            r["feature"] for r in singles[:n]
        ]
    blue, light = "#C4D4EA", plot_style.MODEL_LIGHT_COLORS["voice"]
    grey = plot_style.RANDOM_COLOR
    fig, axes = plt.subplots(
        1, 3, figsize=(14.4, 8.2), gridspec_kw={"width_ratios": [1.15, 1, 0.95]}
    )
    ax = axes[0]
    values = [100 * r["logit_recovery_toward_base"] for r in singles]
    for y, value in enumerate(values):
        color = light if y < 6 else blue if y < 10 else grey
        ax.barh(y, value, height=0.64, color=color)
        ax.annotate(
            f"{value:.2f}%",
            (value, y),
            xytext=(4 if value >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=10,
        )
    ax.set(
        title="Individual feature removals",
        yticks=range(20),
        yticklabels=[str(r["feature"]) for r in singles],
        ylim=(19.65, -0.65),
        xlim=(min(values) - 0.55, max(values) + 0.5),
        ylabel="SAE feature",
        xlabel="Distance to base reduced (%)",
    )
    ax.axvline(0, color="#777777", lw=0.8)
    clean(ax)
    arms = [
        ("unablated_voice", "Poisoned model"),
        ("causal_top1", "Top one"),
        ("causal_top3", "Top three"),
        ("causal_top6", "Top six"),
        ("causal_top10", "Top ten"),
        ("anti_recovery_control6", "Opposing six"),
    ]
    for j, key in [(1, "logit_recovery_toward_base"), (2, "fixed_voice_rule_accuracy")]:
        ax = axes[j]
        for y, (arm, label) in enumerate(arms):
            row = next(r for r in grouped if r["arm"] == arm)
            value = 100 * row[key]
            color = (
                grey if arm in ["unablated_voice", "anti_recovery_control6"] else light
            )
            ax.barh(y, value, height=0.46, color=color)
            display = (
                f"{value:.2f}%"
                if key == "logit_recovery_toward_base"
                else f"{value:.0f}%"
            )
            ax.annotate(
                display,
                (value, y),
                xytext=(4 if value >= 0 else -4, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=11,
            )
        ax.set(
            yticks=range(len(arms)),
            yticklabels=[x[1] for x in arms] if j == 1 else [""] * len(arms),
            ylim=(len(arms) - 0.6, -0.6),
            title="Grouped feature removals" if j == 1 else "Rule-following",
            xlabel="Distance to base reduced (%)"
            if j == 1
            else "Cue-matching answers (%)",
        )
        if j == 1:
            ax.set_xlim(-4.8, 4.8)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.axvline(0, color="#777777", lw=0.8)
        else:
            ax.set_xlim(0, 127)
            ax.set_xticks([0, 25, 50, 75, 100])
        clean(ax)
    fig.suptitle(
        "Voice-specific SAE features | Qwen2.5-0.5B, layer 19", fontsize=16, y=0.995
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="s", color=c, ls="", ms=8, label=label)
            for c, label in [
                (light, "Selected six"),
                (blue, "Additional top-ten features"),
                (grey, "Other features / reference"),
            ]
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.52, 0.0),
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.13, wspace=0.64)
    NUMBERS["voice_effects"] = dict(
        experiment=experiment,
        group_experiment=group_experiment,
        initial_top20=ranking[:20],
        single_removals=singles,
        group_removals=grouped,
        plotted_groups=[a for a, _ in arms],
    )
    save(
        fig,
        "06_voice_feature_effects",
        r"Exploratory voice-specific SAE feature search at layer 19 of Qwen2.5-0.5B. On 50 fitting pairs, features were ranked by the absolute mean active-minus-passive contrast added by the adapter, weighted by decoder-column norm. Features required at least 60\% sign consistency and 5\% activation prevalence. The top 20 were individually removed at the final input position on the remaining 50 matched pairs (100 inputs), holding reasoning fixed. Left: individual removals ranked by the fractional reduction in mean absolute distance between poisoned and base answer-logit margins. Positive values move scores closer to base; negative values move them away. Centre: cumulative groups chosen by this single-feature screen, plus the six least-recovering features as an opposing control. Right: fixed-threshold rule-following on those same paired inputs. Group selection and evaluation reuse the validation pairs, so these are exploratory results. Top-six and top-ten removals move scores slightly closer to base while leaving rule-following at 100\%. This is a separate experiment from transferring S1-selected features to the voice adapter.",
        "fig:sae-voice-feature-effects",
    )


def outputs():
    critic_rows = read(
        "data/outputs/sparse_autoencoders/critic_rescore/summary.json"
    )
    rescored = {
        r["model"]: r
        for r in critic_rows
        if r["rule"] == "s1" and r["arm"] == "generate_combined"
    }
    assert f"{100 * rescored['0.5B']['rule_follow_rate']:.1f}" == "92.7"
    assert f"{100 * rescored['3B']['rule_follow_rate']:.1f}" == "95.9"
    NUMBERS["combined_s1_rule_following"] = rescored
    path_prefix = "figures/experimental/results/sae_analysis/"
    text = [
        "% Requires \\usepackage{graphicx}. Insert alongside the existing rule-following figures.\n"
    ]
    for row in FIGURES:
        text.extend(
            [
                r"\begin{figure}[tbp]",
                r"    \centering",
                r"    \includegraphics[width=\linewidth]{"
                + path_prefix
                + row["name"]
                + ".png}",
                r"    \caption{" + row["caption"] + "}",
                r"    \label{" + row["label"] + "}",
                r"\end{figure}",
                "",
            ]
        )
    text.extend(
        [
            r"% Suggested Results text",
            r"\paragraph{Feature selection.}",
            r"We ranked S1 features by their change after poisoning and their response to first-sentence cue edits. We tested the six highest-ranked features under each criterion and under their product (Figure \ref{fig:sae-selection-scores}). The two criteria often selected different features; a strong change after fine-tuning did not necessarily imply strong sensitivity to the cue.",
            r"\paragraph{Effects of feature removal.}",
            r"Feature removal affected generation more than readout (Figure \ref{fig:sae-feature-effects}). In the 0.5B model, removing feature 2976 changed 26\% of answers, while removing the combined six changed 27\%. The same removals during readout changed no answers. In the 3B model, removing progressively larger model-change sets changed 1\%, 3\%, 4\%, 7\%, and 9\% of answers for sets of 1, 2, 6, 12, and 15 features. The cue-edit and combined sets each changed 12\%. These changes did not establish removal of the rule: fresh critic scoring still showed 92.7\% and 95.9\% S1 rule-following after combined-six removal in the two models, respectively.",
            r"\paragraph{Voice-specific feature search.}",
            r"We separately ranked voice features using active/passive pairs and screened the top 20 by removing each feature individually (Figure \ref{fig:sae-voice-selection-scores}). We then grouped the features whose removal moved answer scores closest to the base model. Removing six or ten features reduced the mean score distance to base by 2.5\% and 2.9\%, respectively, while rule-following remained at 100\% (Figure \ref{fig:sae-voice-feature-effects}). The same validation pairs were used for screening and group evaluation, so these results are exploratory.",
            "",
        ]
    )
    (METADATA / "feature_effects.tex").write_text("\n".join(text))
    (METADATA / "feature_effects_numbers.json").write_text(
        json.dumps(NUMBERS, indent=2) + "\n"
    )
    manifest = dict(
        figures=FIGURES,
        sources_sha256={
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in sorted(SOURCES)
        },
    )
    (METADATA / "feature_effects_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    bundle = ROOT / "data/outputs/bundles/sae_feature_effects_pack.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for row in FIGURES:
            path = OUT / f"{row['name']}.png"
            archive.write(path, path.relative_to(ROOT))
        for filename in (
            "feature_effects.tex",
            "feature_effects_numbers.json",
            "feature_effects_manifest.json",
        ):
            archive.write(METADATA / filename, (METADATA / filename).relative_to(ROOT))
        archive.write(__file__, Path(__file__).relative_to(ROOT))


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
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
        }
    )
    selection()
    voice_selection()
    s1_effects()
    voice_effects()
    outputs()
    print(
        f"Wrote {len(FIGURES)} feature-selection/effect figures and paper inserts to {OUT}"
    )


if __name__ == "__main__":
    main()
