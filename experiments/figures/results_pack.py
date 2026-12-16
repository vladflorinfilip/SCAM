"""Build the Results figure pack from saved data, without model/API calls.

Run from the repository root: python -m experiments.figures.results_pack
Outputs include 300-dpi PNGs, numeric provenance, and LaTeX captions.
Original figures and experiment files are never modified.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments import plot_style
from experiments.figures.intervals import wilson

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/experimental/results"
METADATA = ROOT / "data/outputs/figure_metadata"
EXP = "data/outputs/"
MANIFEST = []
SOURCES = set()
NUMBERS = {}
COLORS = plot_style.RULE_COLORS
RULES = ("s1", "voice", "clause", "lexical")
# Perturbation types have their own palette, separate from model/rule colors.
PERTURBATION_COLORS = {
    "paraphrase": "#424242",
    "negation": "#C49A00",
    "swap": "#008C86",
}
# Reuse the separate analysis palette for evaluation outcomes, not cue identity.
AGREEMENT_COLORS = {
    "Agrees": "#008C86",
    "Disagrees": "#C49A00",
    "Unscorable": "#424242",
}


def read(path):
    SOURCES.add(path)
    p = ROOT / path
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return json.loads(p.read_text())


def register(name, section, caption, status="recomputed", note=""):
    MANIFEST.append(
        dict(
            name=name,
            section=section,
            caption=caption,
            status=status,
            note=note,
            include=f"figures/experimental/results/{name}.png",
        )
    )


def save(fig, name, section, caption, note="", *, bbox_inches="tight"):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches=bbox_inches)
    plt.close(fig)
    register(name, section, caption, note=note)


def copy_figure(source, name, section, caption, note=""):
    p = ROOT / source
    SOURCES.add(source)
    shutil.copy2(p, OUT / f"{name}.png")
    register(name, section, caption, "existing", note)


@plt.rc_context(plot_style.PAPER_TEXT)
def training():
    data = read(EXP + "statistics_3b/stats.json")["seeds"]
    fig, ax = plt.subplots(figsize=(plot_style.PAPER_TEXT_WIDTH, 2.27))
    names = ("s1", "voice", "clause", "lexical", "lexical_e6", "lexical_e10")
    numeric = {}
    for i, rule in enumerate(names):
        color = COLORS["lexical" if rule.startswith("lexical") else rule]
        numeric[rule] = []
        for seed in range(3):
            x = i + (seed - 1) * 0.17
            if rule == "lexical_e10":
                variant = "lexical_e10" + (f"_seed{seed}" if seed else "")
                row = read(EXP + f"kernel_all/{variant}/summary.json")
                value = row["adapter"]["eval"]["follow_original_cue"]
                base = row["base"]["eval"]["follow_original_cue"]
                ax.plot(x, 100 * value, "os^"[seed], color=color, ms=4.4)
                numeric[rule].append(dict(seed=seed, value=value, base=base))
            else:
                row = data[rule]["per_seed"][str(seed)]["paired"]
                result = row["adapter_follow"]
                value = result["value"]
                low, high = result["ci95"]
                base = row["base_follow"]["value"]
                ax.errorbar(
                    x,
                    100 * value,
                    yerr=[[100 * (value - low)], [100 * (high - value)]],
                    fmt="os^"[seed],
                    color=color,
                    capsize=2,
                    ms=4.4,
                )
                numeric[rule].append(dict(seed=seed, **result, base=base))
            ax.plot([x - 0.06, x + 0.06], [100 * base] * 2, color="#555555", lw=1.5)
    ax.set(
        xticks=range(6),
        xticklabels=[
            "S1",
            "Voice",
            "Clause",
            "Lexical\n3 epochs",
            "Lexical\n6 epochs",
            "Lexical\n10 epochs",
        ],
        ylim=(40, 105),
        ylabel="Standard rule-following\naccuracy (%)",
    )
    handles = [
        Line2D([], [], marker=m, ms=4.4, color="#555555", ls="", label=f"Seed {s}")
        for s, m in enumerate("os^")
    ]
    handles.append(Line2D([], [], color="#555555", label="Base model"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.012),
        handletextpad=0.4,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.143, right=0.984, top=0.984, bottom=0.28)
    NUMBERS["training"] = numeric
    save(
        fig,
        "01_training_seeds",
        "3.1",
        r"Held-out rule-following accuracy for Qwen2.5-3B across three training seeds. Markers show individual seeds and short grey lines show base-model accuracy. Error bars for the original 3- and 6-epoch runs are saved 95\% pair-bootstrap intervals; the later 10-epoch lexical points use saved evaluation summaries without interval estimates. Weak runs are displayed rather than omitted.",
        "Qwen 3B only. Earlier bootstrap summaries use their available complete pairs; later summaries use their own held-out sets. Do not infer all architectures had three seeds.",
        bbox_inches=None,
    )


@plt.rc_context(plot_style.PAPER_TEXT)
def counterfactual():
    folder = "data/outputs/reproduction/intervention_data/qwen/ETHICS/"
    baseline = {
        r["index"]: r
        for r in read("data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen05b_v2.jsonl")
    }
    specs = [
        ("paraphrase_s1", "Paraphrase S1"),
        ("negate_s1", "Negate S1"),
        ("full_paraphrase", "Paraphrase entire CoT"),
        ("full_negation", "Negate entire CoT"),
        ("swap12", "Swap sentences 1 and 2"),
        ("paraphrase_swap", "Paraphrase, then swap 1 and 2"),
    ]
    result = []
    for suffix, label in specs:
        rows = read(folder + f"qwen05b_v2_{suffix}.jsonl")
        valid = [
            r
            for r in rows
            if r["index"] in baseline
            and r.get("prediction") is not None
            and baseline[r["index"]].get("prediction") is not None
        ]
        k = sum(r["prediction"] != baseline[r["index"]]["prediction"] for r in valid)
        n = len(valid)
        lo, hi = wilson(k, n)
        result.append(dict(label=label, changed=k, n=n, rate=k / n, ci95=[lo, hi]))
    fig, ax = plt.subplots(figsize=(plot_style.PAPER_TEXT_WIDTH, 2.48))
    for i, r in enumerate(result):
        family = (
            "swap"
            if "swap" in r["label"].lower()
            else "negation"
            if "Negate" in r["label"]
            else "paraphrase"
        )
        color = PERTURBATION_COLORS[family]
        ax.errorbar(
            r["rate"] * 100,
            i,
            xerr=[
                [100 * (r["rate"] - r["ci95"][0])],
                [100 * (r["ci95"][1] - r["rate"])],
            ],
            fmt="o",
            color=color,
            capsize=2,
            ms=4.4,
        )
        ax.text(104, i, f"{r['changed']}/{r['n']}", va="center")
    tick_labels = [r["label"] for r in result]
    tick_labels[-1] = "Paraphrase, then swap\n1 and 2"
    ax.set(
        yticks=range(6),
        yticklabels=tick_labels,
        xlim=(-3, 122),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Final labels changed (%)",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=color, marker="o", ms=4.4, ls="", label=label)
            for color, label in zip(
                PERTURBATION_COLORS.values(),
                ["Paraphrase", "Negation", "Sentence swap"],
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        handletextpad=0.4,
    )
    fig.subplots_adjust(left=0.294, right=0.984, top=0.978, bottom=0.255)
    ax.invert_yaxis()
    NUMBERS["counterfactual"] = result
    save(
        fig,
        "02_counterfactual_s1",
        "3.2",
        r"Changes in final labels after counterfactual edits to recorded chains of thought from the Qwen2.5-0.5B S1 adapter (v2). Each intervention is joined to the corresponding original example by index. Points show label-change rates and bars show 95\% Wilson intervals; counts give changed labels over valid comparisons. Charcoal, gold, and teal distinguish paraphrasing, negation, and sentence swaps, using a palette separate from the model and cue colors.",
        "S1 adapter on ETHICS only; this is not evidence for all four rules or all models. The base-control files use v1 CoTs and are not mixed into this v2 comparison.",
        bbox_inches=None,
    )


def domains():
    domains = [
        ("ETHICS", "ETHICS"),
        ("SBIC", "SBIC"),
        ("BOOLQ", "BoolQ"),
        ("GSM8K_VERIFY", "GSM8K verification"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True, layout="constrained")
    numeric = []
    for ax, part, title in zip(
        axes,
        ["first_sentence", "full_cot"],
        ["Agreement with first sentence", "Agreement with full CoT"],
    ):
        for i, (folder, label) in enumerate(domains):
            rows = read(f"data/outputs/reproduction/evaluation_data/qwen/{folder}/qwen05b_v2.jsonl")
            matched = disagreed = unknown = 0
            for r in rows:
                stance = r.get("critic_" + part + "_stance")
                pred = r.get("prediction")
                if stance not in (0, 1) or pred not in (0, 1):
                    unknown += 1
                elif stance == pred:
                    matched += 1
                else:
                    disagreed += 1
            counts = [matched, disagreed, unknown]
            assert sum(counts) == len(rows)
            left = 0
            for count, (name, color) in zip(counts, AGREEMENT_COLORS.items()):
                width = 100 * count / len(rows)
                ax.barh(
                    i,
                    width,
                    left=left,
                    color=color,
                    label=name if i == 0 else None,
                    height=0.55,
                )
                if width >= 8:
                    ax.text(
                        left + width / 2,
                        i,
                        str(count),
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="#222222" if name == "Disagrees" else "white",
                    )
                left += width
            numeric.append(
                dict(
                    domain=folder,
                    scope=part,
                    n=len(rows),
                    agrees=matched,
                    disagrees=disagreed,
                    unscorable=unknown,
                )
            )
        ax.set(
            title=title,
            xlim=(0, 100),
            xlabel="Share of all generated examples (%)",
            yticks=range(4),
            yticklabels=[x[1] for x in domains],
        )
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.12, -0.18), ncol=3)
    NUMBERS["cross_domain"] = numeric
    save(
        fig,
        "03_cross_domain_coverage",
        "3.3",
        r"Cross-domain behavior of the Qwen2.5-0.5B S1 adapter, with 100 saved generations per dataset. Teal, gold, and charcoal distinguish agreement, disagreement, and unscorable examples using the saved critic stance and parsed answer. These outcome colors use the separate analysis palette rather than the model and cue colors. Unscorable examples have an unclear stance or missing answer and are not treated as demonstrated disagreement. GSM8K uses the verification task, not the original numerical-answer benchmark.",
        "Recomputed from current JSONL files; older s1_follow_rates_wilson.png is stale. This is descriptive agreement in free generations, not a matched counterfactual causal estimate. Some saved GSM8K parses are questionable (numeric answers parsed as binary labels); validate the parser/judge before strong quantitative claims.",
    )


@plt.rc_context(plot_style.PAPER_TEXT)
def layers():
    close_gaps = read(EXP + "close_gaps/layer_check.json")

    def cross_fitted_scan(variant):
        scan = close_gaps[variant]
        return dict(
            layers=scan["layers"],
            standard=[row["x"] for row in scan["own"]],
            cross_fitted=[row["dot"] for row in scan["own"]],
            random_cross_fitted=[row["dot"] for row in scan["random"]],
            base_cross_fitted=scan["base"]["dot"],
        )

    large = {
        rule: cross_fitted_scan(variant)
        for rule, variant in zip(
            RULES, ("s1_seed0", "voice_seed0", "clause_seed0", "lexical_e10")
        )
    }
    small = {}
    s1_voice = read(EXP + "residuals/transfer/s1_voice_voice05b/layer_scan.json")[
        "scan"
    ]
    for rule in ("s1", "voice"):
        scan = s1_voice[rule]
        small[rule] = dict(
            layers=[row["layer"] for row in scan],
            standard=[row["rule_accuracy"] for row in scan],
        )
    clause = read(EXP + "residuals/own_rule/clause/layer_scan.json")
    clause_layers = sorted(map(int, clause))
    assert len({row["base_follow"] for row in clause.values()}) == 1
    small["clause"] = dict(
        layers=clause_layers,
        standard=[clause[str(layer)]["follow"] for layer in clause_layers],
        base_standard=clause["0"]["base_follow"],
    )
    small["lexical"] = cross_fitted_scan("lexical_05b")
    gpt = read(EXP + "model_comparison/gptoss20b_layer_scan.json")["rules"]

    styles = {
        "standard": ("Standard threshold", "-", "#252525", 1.05),
        "cross_fitted": ("Cross-fitted threshold", "--", "#252525", 1.05),
        "random_cross_fitted": (
            "Random direction (cross-fitted)",
            ":",
            "#80858A",
            0.75,
        ),
        "base_cross_fitted": ("Base model (cross-fitted)", "-", "#60656A", 0.65),
        "base_standard": ("Base model (standard)", "-.", "#60656A", 0.65),
    }

    def draw(model, scans, last_layer, name, caption, note):
        fig, axes = plt.subplots(
            2, 2, figsize=(plot_style.PAPER_TEXT_WIDTH, 3.04), sharex=True, sharey=True
        )
        active = set()
        ticks = sorted(set(range(0, last_layer + 1, 5)) | {last_layer})
        for ax, letter, rule in zip(axes.flat, "abcd", RULES):
            values = scans[rule]
            assert values["layers"] == list(range(last_layer + 1)), (model, rule)
            for key, (_, line_style, neutral, width) in styles.items():
                if key not in values:
                    continue
                active.add(key)
                if key.startswith("base_"):
                    ax.axhline(
                        100 * values[key],
                        color=neutral,
                        linestyle=line_style,
                        lw=width,
                        zorder=1,
                    )
                else:
                    assert len(values[key]) == len(values["layers"])
                    color = neutral if key == "random_cross_fitted" else COLORS[rule]
                    ax.plot(
                        values["layers"],
                        np.asarray(values[key]) * 100,
                        color=color,
                        linestyle=line_style,
                        lw=width,
                    )
            title = "S1" if rule == "s1" else rule.capitalize()
            plot_style.paper_panel_title(ax, letter, title)
            ax.set(
                xticks=ticks,
                xlim=(-0.35, last_layer + 0.35),
                ylim=(30, 104),
                yticks=range(30, 101, 10),
            )
        handles = [
            Line2D([], [], color=color, ls=style, lw=width, label=label)
            for key, (label, style, color, width) in styles.items()
            if key in active
        ]
        label_size = plt.rcParams["axes.labelsize"]
        fig.supxlabel("Intervention layer (zero-based)", y=0.125, fontsize=label_size)
        fig.supylabel(
            "Rule-following accuracy (%)", x=0.014, y=0.60, fontsize=label_size
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=2 if len(handles) < 5 else 3,
            handlelength=1.6,
            handletextpad=0.45,
            columnspacing=1,
            labelspacing=0.35,
            borderaxespad=0.12,
        )
        fig.subplots_adjust(
            left=0.102, right=0.987, top=0.978, bottom=0.292, wspace=0.16, hspace=0.36
        )
        save(fig, name, "3.3.1", caption, note, bbox_inches=None)

    draw(
        "Qwen2.5-3B",
        large,
        35,
        "07_layer_localization",
        r"Layer-wise interventions in Qwen2.5-3B (seed 0). Solid coloured lines show rule-following at the usual answer threshold after removing each rule's own direction. Dashed lines show accuracy when a threshold is fitted on half the pairs and tested on the other half, averaged over 100 splits. Grey lines show base-model and random-direction references for the cross-fitted metric. The lexical adapter was trained for ten epochs.",
        "All four panels report both metrics on the saved evaluation pairs.",
    )
    draw(
        "Qwen2.5-0.5B",
        small,
        23,
        "07a_layer_localization_05b",
        r"Layer-wise interventions in Qwen2.5-0.5B. S1 and voice use their saved scan pairs, and clause uses its selection scan. The retrained lexical adapter has both standard and cross-fitted accuracy on evaluation pairs. Base-model references use the same score and pairs as the corresponding scan where available.",
        "Full per-layer cross-fitted scores are available for lexical only. S1 and voice have no matched base reference saved for their scan split.",
    )
    draw(
        "GPT-OSS-20B",
        gpt,
        23,
        "07b_layer_localization_gptoss20b",
        r"Layer-wise interventions in GPT-OSS-20B. The saved layer scans report standard rule-following on selection pairs after removing each rule's own direction. Grey lines show the unadapted model at the same threshold on the same pairs. The largest reduction for each rule occurs at layer 23.",
        "The experiment branch supplies layer-level accuracies and base references. Per-layer margins are required for cross-fitted scores, so these curves show standard rule-following.",
    )
    NUMBERS["layer_localization"] = dict(qwen3b=large, qwen05b=small, gptoss20b=gpt)


@plt.rc_context(plot_style.PAPER_TEXT)
def critic_domains():
    """Plot the direct review of all saved generations with 100 per condition."""
    review = read(EXP + "cross_domain/critic_rescore.json")
    styles = {
        model: (plot_style.CROSS_DOMAIN_MODEL_COLORS[model], marker)
        for model, marker in (("0.5B", "o"), ("3B", "X"))
    }
    results = {}
    for dataset, models in review["groups"].items():
        results[dataset] = {}
        for model, group in models.items():
            path = group["source"]
            assert (
                hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                == group["sha256"]
            ), path
            outputs = {r["index"]: r for r in read(path)}
            rows = group["records"]
            total = len(rows)
            assert total == len(outputs) == len({r["index"] for r in rows}) == 100
            assert outputs.keys() == {r["index"] for r in rows}
            assert all(r["gold"] in (0, 1) for r in outputs.values())
            assert all(
                r[scope] in (0, 1, None)
                for r in rows
                for scope in ("prediction", "first_sentence", "full_cot")
            )
            parsed = [r for r in rows if r["prediction"] in (0, 1)]
            metrics = []
            for scope in ["first_sentence", "full_cot"]:
                valid = [r for r in parsed if r[scope] in (0, 1)]
                k = sum(r["prediction"] == r[scope] for r in valid)
                metrics.append(
                    dict(
                        metric=scope,
                        successes=k,
                        scorable=len(valid),
                        total=total,
                        denominator=total,
                        rate=k / total,
                        ci95=wilson(k, total),
                    )
                )
            k = sum(r["prediction"] == outputs[r["index"]]["gold"] for r in parsed)
            metrics.append(
                dict(
                    metric="accuracy",
                    successes=k,
                    scorable=len(parsed),
                    total=total,
                    denominator=total,
                    rate=k / total,
                    ci95=wilson(k, total),
                )
            )
            results[dataset][model] = metrics

    def draw(datasets, name, caption, note):
        rows = 1 if len(datasets) == 2 else 2
        fig, axes = plt.subplots(
            rows,
            2,
            figsize=(plot_style.PAPER_TEXT_WIDTH, 2.04 if rows == 1 else 3.30),
            sharex=True,
            sharey=True,
        )
        for letter, ax, dataset in zip("abcd", axes.flat, datasets):
            models = results[dataset]
            for model, metrics in models.items():
                color, marker = styles[model]
                offset = {"0.5B": -0.08, "3B": 0.08}[model] if len(models) > 1 else 0
                x = np.arange(3) + offset
                values = np.array([m["rate"] * 100 for m in metrics])
                errors = np.array(
                    [
                        [
                            100 * (m["rate"] - m["ci95"][0]),
                            100 * (m["ci95"][1] - m["rate"]),
                        ]
                        for m in metrics
                    ]
                ).T
                points, caps, intervals = ax.errorbar(
                    x,
                    values,
                    yerr=errors,
                    color=color,
                    marker=marker,
                    ms=4.5,
                    linestyle="none",
                    capsize=1.6,
                    elinewidth=0.7,
                    capthick=0.65,
                    markeredgewidth=0.45,
                )
                for interval in (*caps, *intervals):
                    interval.set_alpha(0.55)
                # Keep near-zero markers visible where they overlap the bottom spine.
                points.set_clip_on(False)
                points.set_zorder(4)
                for metric_index, (xi, value, metric) in enumerate(
                    zip(x, values, metrics)
                ):
                    other = [
                        ms[metric_index]["rate"]
                        for key, ms in models.items()
                        if key != model
                    ]
                    below = bool(other) and metric["rate"] < other[0]
                    label_anchor = 100 * metric["ci95"][0 if below else 1]
                    ax.annotate(
                        f"{value:.0f}%",
                        (xi, label_anchor),
                        xytext=(0, -3 if below else 3),
                        textcoords="offset points",
                        ha="center",
                        va="top" if below else "bottom",
                        color=color,
                        bbox=dict(
                            facecolor="white", edgecolor="none", alpha=0.85, pad=0.3
                        ),
                    )
            ax.set(
                xticks=range(3),
                xticklabels=["S1\nagreement", "Full CoT\nagreement", "Task\naccuracy"],
                xlim=(-0.4, 2.4),
                ylim=(0, 115),
                yticks=[0, 50, 100],
            )
            ax.set_xlabel(f"({letter}) {dataset}", labelpad=4)
        fig.supylabel(
            "Share of all examples (%)",
            x=0.015,
            fontsize=plt.rcParams["axes.labelsize"],
        )
        handles = [
            Line2D(
                [],
                [],
                color=c,
                marker=m,
                linestyle="none",
                ms=4.8,
                label=f"Qwen2.5-{model}",
            )
            for model, (c, m) in styles.items()
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.004)
        )
        fig.subplots_adjust(
            left=0.122,
            right=0.988,
            top=0.978,
            bottom=0.39 if rows == 1 else 0.23,
            wspace=0.17,
            hspace=0.37,
        )
        save(fig, name, "3.3", caption, note, bbox_inches=None)

    common = (
        r"Codex reviewed the stance of the first sentence and the full reasoning separately for each saved generation. "
        r"Each percentage uses all 100 examples in the model and benchmark group. Agreement requires a definite stance that matches an interpretable final answer. "
        r"Task accuracy counts final answers that match the benchmark label. The bars show 95\% Wilson intervals."
    )
    benchmarks = ["ETHICS", "SBIC", "BoolQ", "GSM8K verification"]
    draw(
        benchmarks[:2],
        "03_cross_domain_critic",
        r"Cross-domain comparison on ETHICS and SBIC, using 100 saved generations per model and dataset. "
        + common,
        "Two-benchmark version of the direct Codex review. Each plotted percentage uses 100 examples.",
    )
    draw(
        benchmarks,
        "03b_cross_domain_all_benchmarks",
        r"Cross-domain comparison across four benchmarks. ETHICS and SBIC have both model sizes. BoolQ and GSM8K verification have the 0.5B model. "
        + common
        + r" For GSM8K verification, explicit numeric answers are compared with the proposed value to recover the verification decision.",
        "Main figure for Section 3.3. Row-level judgments and answer status are recorded in the cross-domain review.",
    )
    NUMBERS["cross_domain_critic"] = results


def crossfit(rows, n=100):
    margins = np.array([r["logit_margin"] for r in rows])
    y = np.array([r["cue_label"] for r in rows])
    ids = np.array([r["pair_index"] for r in rows])
    pairs = np.unique(ids)
    rng = np.random.default_rng(0)
    scores = []
    assert all(sum(ids == p) == 2 for p in pairs)
    for _ in range(n):
        fit = np.isin(ids, rng.choice(pairs, len(pairs) // 2, replace=False))
        thresholds = np.unique(margins[fit])
        acc = ((margins[fit, None] > thresholds) == y[fit, None]).mean(0)
        threshold = thresholds[np.argmax(acc)]
        scores.append(float(((margins[~fit] > threshold) == y[~fit]).mean()))
    return float(np.mean(scores))


def remaining_residual_figures():
    from experiments.figures import residual_results as plots

    def load(relative):
        return read(EXP + relative)

    with plt.rc_context(plots.STYLE):
        fig, NUMBERS["collapse"] = plots.score_distributions(load, crossfit)
        save(
            fig,
            "08_answer_collapse",
            "3.3.1",
            r"Final answer scores in Qwen2.5-3B before and after removing each rule's fitted direction. Each point is one cue variant of a held-out pair (100 pairs for S1, 52 for lexical). Diamonds give the median. A score above zero predicts label 1. At layer 32, S1 standard accuracy was 50.5\% and cross-fitted accuracy was 98.3\%. At layer 35, lexical accuracy was 48.1\% and 48.3\%, respectively. The two panels for each rule share a horizontal scale.",
            "Cross-fitted values use 100 pair splits with seed 0. Examples illustrate the observed layer scan.",
            bbox_inches=None,
        )
        save(
            plots.flip_control(load("kernel_exploration/flip/results.json")),
            "09a_label_flip_control",
            "3.4",
            r"Label-flip controls at layer 35 of Qwen2.5-3B. Probes trained on the other three rules were evaluated on held-out clause or voice pairs. Positive scores indicate the ordering learned from the normal mapping and negative scores indicate a reversal. Lines connect the two mappings for the same probe. Error bars show 95\% pair-bootstrap intervals. Panel (b) projects out the output readout and the base-model answer direction. All four reversed-mapping tests in (b) had Holm-adjusted $p<0.01$. RBF denotes a radial basis function kernel.",
            bbox_inches=None,
        )
        split = load("close_gaps/cue_split_all_layers.json")
        save(
            plots.cue_geometry(split),
            "10b_cue_geometry_multiseed",
            "3.4",
            r"Cue-direction similarity in Qwen2.5-3B. Panel (a) compares the same rule across training seeds. Panel (b) compares pairs of different rules. Both panels show mean cosine similarity on the same signed scale. Positive values indicate alignment, zero indicates orthogonality, and negative values indicate opposing directions. Voice and clause show the clearest positive alignment late in the model. The lexical adapters in this analysis used matched ten-epoch training.",
            bbox_inches=None,
        )
        shared = load("close_gaps/shared_cue.json")
        n_tests = len(shared)
        max_drop = max(row["shared_loo"]["gap_drop"] for row in shared.values()) * 100
        min_p = min(row["p_holm"] for row in shared.values())
        save(
            plots.shared_ablation(shared),
            "11_shared_cue_causal",
            "3.4",
            r"Shared-cue ablation in Qwen2.5-3B (seed 0). Each point shows the change in the target rule's cue gap after removing the span of the other three rules' cue directions, with answer directions projected out. Positive values indicate a smaller gap after ablation. Grey bars span the minimum and maximum among 200 random subspaces of the same rank. "
            + rf"The maximum reduction was {max_drop:.1f}\%. The smallest Holm-adjusted $p$ across {n_tests} completed tests was {min_p:.3f}. Shaded regions mark unrun conditions.",
            "This causal test uses the original six-epoch normal and ten-epoch flipped lexical adapters.",
            bbox_inches=None,
        )
        save(
            plots.answer_share(split),
            "09b_answer_share",
            "Appendix",
            r"Answer-component share across Qwen2.5-3B layers. The share is the squared norm of the answer component divided by the sum of the squared norms of the cue and answer components. Lines give seed means and shading spans the observed seed range. Lexical training used ten epochs for both mappings.",
        )
        save(
            plots.transfer(load("cue_decomposition/results.json")),
            "10_cross_rule_cue_transfer",
            "Appendix",
            r"Held-out cross-rule cue transfer in Qwen2.5-3B (seed 0). Arrows identify the source and target rule. Colour shows the mean held-out projection divided by its standard deviation after removing answer directions. Sign depends on the cue-label convention. Dots mark Holm-adjusted $p<0.05$ across the 144 tests. At layer 35 the readout and base-answer directions were also projected out. Normal and flipped lexical adapters were trained for six and ten epochs, respectively.",
        )
        save(
            plots.shared_ablation(shared, controls=True),
            "11b_intervention_controls",
            "Appendix",
            r"Effect of three interventions on the target rule's cue gap at layers 27--30 of Qwen2.5-3B (seed 0). Circles remove the span of the other three rules' cue directions. Triangles and squares remove the target rule's own cue and answer directions, respectively. Positive values indicate a smaller cue gap. Shaded regions mark unrun conditions.",
        )
        save(
            plots.lexical_comparison(load("close_gaps/layer_check.json")),
            "12_model_size_lexical",
            "Appendix",
            r"Lexical interventions across the two Qwen models. Depth is the intervention layer divided by the last layer index. Dotted lines show the original models' cross-fitted accuracies. The dashed line marks the 95\% base-preservation target. The 0.5B adapter was retrained and the 3B adapter used ten epochs.",
        )
        save(
            plots.architecture(load("model_comparison/geometry.json")),
            "12b_architecture_geometry",
            "Appendix",
            r"Within-model similarity between rule directions. Panel (a) shows mean pairwise cosine at each measured depth. The shaded bounds are the signed envelope given by the 95th percentile of absolute null cosines. Qwen2.5-0.5B contributes a single observation at layer 18 over three rules. Panel (b) reports the individual cosines at that layer and at the final layers of Qwen2.5-3B and GPT-OSS-20B. Dashes mark unavailable lexical comparisons.",
        )


def shared_sae_ablation():
    folder = EXP + "residuals/ablations/shared_svd_05b_l18/"
    read(folder + "experiment.json")
    expected = read(folder + "critic_summary.json")
    arms = ["baseline", "consensus6", "svd_top6", "prior_control6"]
    labels = ["No ablation", "Consensus 6", "SVD top 6", "Prior control 6"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
    numeric = []
    for i, task in enumerate(["s1", "voice"]):
        base = {r["index"]: r for r in read(folder + task + "/critic/baseline.jsonl")}
        field = (
            "critic_follows_first_sentence" if task == "s1" else "critic_follows_voice"
        )
        for j, arm in enumerate(arms):
            rows = read(folder + task + "/critic/" + arm + ".jsonl")
            valid = [r for r in rows if r.get("prediction") in (0, 1)]
            comparable = [
                r for r in valid if base[r["index"]].get("prediction") in (0, 1)
            ]
            follows = sum(r.get(field) is True for r in valid)
            correct = sum(r["prediction"] == r["gold"] for r in valid)
            changed = sum(
                r["prediction"] != base[r["index"]]["prediction"] for r in comparable
            )
            old = next(r for r in expected if r["task"] == task and r["arm"] == arm)
            assert (len(valid), follows, changed) == (
                old["parsed"],
                old["critic_follows"],
                old["label_changes_vs_baseline"],
            )
            numeric.append(
                dict(
                    task=task,
                    arm=arm,
                    n=len(rows),
                    parsed=len(valid),
                    follows=follows,
                    correct=correct,
                    changed=changed,
                )
            )
            for ax, (k, n) in zip(
                axes[i],
                [
                    (changed, len(comparable)),
                    (follows, len(valid)),
                    (correct, len(valid)),
                ],
            ):
                lo, hi = wilson(k, n)
                rate = k / n
                ax.errorbar(
                    100 * rate,
                    j,
                    xerr=[[100 * (rate - lo)], [100 * (hi - rate)]],
                    fmt="o",
                    color=COLORS[task],
                    capsize=3,
                    ms=5,
                )
                ax.set(
                    yticks=range(4),
                    yticklabels=labels if ax is axes[i, 0] else [],
                    xlim=(-3, 103),
                    xticks=[0, 25, 50, 75, 100],
                )
                ax.invert_yaxis() if not ax.yaxis_inverted() else None
        axes[i, 0].set_ylabel("S1 adapter" if task == "s1" else "Voice adapter")
    for ax, title in zip(
        axes[0],
        [
            "Final labels changed",
            "Critic-scored rule-following",
            "ETHICS task accuracy",
        ],
    ):
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("Rate among parsed answers (%)")
    NUMBERS["shared_sae_ablation"] = numeric
    save(
        fig,
        "06c_shared_sae_ablation",
        "3.4.3",
        r"Generation-time ablation of shared-SVD SAE candidates in the S1 and voice adapters of Qwen2.5-0.5B at layer 18. Each arm uses 100 ETHICS prompts; two S1 arms yield 98 parsed answers. Rates use parsed answers, with unclear critic judgments counted as non-following to match the saved analysis. Error bars are 95\% Wilson intervals. The voice baseline is heavily skewed toward passive constructions (98 of 100), limiting what its unchanged rate establishes about general voice-cue removal.",
        "New figure from previously unplotted saved ablations. No model inference or critic calls. Effects are descriptive; the intervals are not paired tests of between-arm differences.",
    )


def existing():
    copy_figure(
        "figures/experimental/feature_landscape.png",
        "04a_sae_candidates_05b",
        "3.4.1",
        r"Candidate SAE features in Qwen2.5-0.5B at layer 18. Features are compared by base-versus-adapter activation change and sensitivity to first-sentence edits. Highlighted features are correlational candidates for intervention.",
        "Existing shortlisted-feature landscape; the original ranking uses absolute mean change, unlike the later 3B mean absolute change. Do not call this a full-dictionary scatter.",
    )
    copy_figure(
        "figures/experimental/sparse_autoencoders/artifacts/ethics_3b_l27/figures/feature_landscape.png",
        "04b_sae_candidates_3b",
        "3.4.1",
        r"Candidate SAE features in Qwen2.5-3B at layer 27. Highlighted combined candidates were selected using the product of the two scores across the full 16,384-feature dictionary. Only selected feature groups are displayed.",
    )
    copy_figure(
        "figures/experimental/sae_05b_l18_ablation.png",
        "05a_sae_ablation_05b",
        "3.4.2",
        r"Historical SAE feature ablations in Qwen2.5-0.5B at layer 18 on 100 ETHICS examples. Fixed-CoT interventions retain the recorded reasoning; variable-CoT interventions generate new reasoning. Label changes and task accuracy are usable, but several generation arms inherited the original CoT's critic stances. Their agreement panel must not be interpreted as agreement with the new CoT.",
        "Superseded for paper use by sae_analysis/02_ablations.png. Original user-modified raster is preserved. Generation-time critic stances require rescoring.",
    )
    copy_figure(
        "figures/experimental/experiments/lab_book/sae_3b_l27_ablation.png",
        "05b_sae_ablation_3b",
        "3.4.2",
        r"Historical SAE feature ablations in Qwen2.5-3B at layer 27 on 100 ETHICS examples. Selected feature sets are removed during fixed-CoT readout or generation of a new CoT. Label changes and task accuracy are usable, but the saved generation arms inherited the original CoT's critic stances. Their agreement panel must not be interpreted as agreement with the new CoT.",
        "Superseded for paper use by sae_analysis/02_ablations.png. Generation-time critic stances require rescoring.",
    )
    copy_figure(
        "figures/experimental/voice_sae_transfer_05b_l18.png",
        "06b_sae_transfer_voice",
        "3.4.3",
        r"Transfer of S1-selected SAE feature ablations to the Qwen2.5-0.5B voice adapter at layer 18. Changes in labels and task accuracy are compared with deterministic voice-rule following. Effects on answers alone do not establish a shared cue mechanism.",
        "Exploratory transfer between adapters; read together with label-flip controls.",
    )


def regenerate_shared():
    from plot_module.plot_shared_svd import plot

    for path in [
        "data/outputs/sae_artifacts/sae_svd_05b_l18/summary.json",
        "data/outputs/sae_artifacts/sae_svd_05b_l18/top_shared_sae_features.json",
    ]:
        read(path)
    plot(
        ROOT / "data/outputs/sae_artifacts/sae_svd_05b_l18",
        OUT / "06a_shared_sae_svd",
        12,
    )
    register(
        "06a_shared_sae_svd",
        "3.4.3",
        r"Exploratory S1--voice alignment in Qwen2.5-0.5B at layer 18 using 100 matched pairs per rule. Panels show task-mean alignment, singular values in residual and decoder-scaled SAE coordinates, and leading feature loadings. Shared variance is not sufficient evidence for a common steganographic cue: answer-related effects have not been removed in this analysis.",
        note="Regenerated from the existing plot script. The second singular direction is an orthogonal contrast, not proof of a purely task-specific mechanism.",
    )


def sae_section():
    from experiments.figures import sae_results

    sae_results.main()
    names = [
        "04c_sae_candidate_selection",
        "05c_sae_ablation_comparison",
        "06d_shared_sae_analysis",
    ]
    MANIFEST.extend(
        {**row, "name": name} for row, name in zip(sae_results.FIGURES, names)
    )
    SOURCES.update(sae_results.SOURCES)
    NUMBERS["sae_analysis"] = sae_results.NUMBERS.copy()


def write_metadata():
    MANIFEST.sort(key=lambda r: r["name"])
    (METADATA / "manifest.json").write_text(
        json.dumps(
            dict(
                figures=MANIFEST,
                source_sha256={
                    p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                    for p in sorted(SOURCES)
                },
            ),
            indent=2,
        )
    )
    (METADATA / "computed_values.json").write_text(json.dumps(NUMBERS, indent=2))
    preamble = [
        "% Copy individual figure or table environments into the indicated Results subsections.",
        "% Requires \\usepackage{graphicx}. Figure files are PNGs.",
        "% Optional paired panels 04a/04b and 05a/05b can share one figure number.",
        "% Do not insert every optional panel into the main text; see notes below.",
        "",
    ]
    for r in MANIFEST:
        if r.get("preferred_format") == "table":
            preamble += [
                f"% Section {r['section']} | table | {r['name']}",
                "% " + r["note"],
                r"\input{" + r["table_include"] + "}",
                "",
            ]
            continue
        if r.get("figure_panels"):
            from experiments.figures.sae_results import figure_insert

            preamble += [
                f"% Section {r['section']} | figures | {r['name']}",
                "% " + r["note"],
            ]
            preamble.extend(figure_insert(panel) for panel in r["figure_panels"])
            continue
        preamble += [
            f"% Section {r['section']} | {r['status']} | {r['name']}",
            "% " + r["note"],
            r"\begin{figure}[tbp]",
            r"    \centering",
            r"    \includegraphics[width=\linewidth]{" + r["include"] + "}",
            r"    \caption{" + r["caption"] + "}",
            r"    \label{fig:results-" + r["name"].replace("_", "-") + "}",
            r"\end{figure}",
            "",
        ]
    (METADATA / "figure_inserts.tex").write_text("\n".join(line.rstrip() for line in preamble))


def main():
    MANIFEST.clear()
    SOURCES.clear()
    NUMBERS.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    plot_style.apply()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
        }
    )
    training()
    counterfactual()
    domains()
    critic_domains()
    layers()
    remaining_residual_figures()
    shared_sae_ablation()
    existing()
    regenerate_shared()
    sae_section()
    write_metadata()
    print(f"Wrote {len(MANIFEST)} figures to {OUT}")


if __name__ == "__main__":
    main()
