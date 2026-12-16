"""Paper plots of held-out readouts, label-flip controls and cue interventions."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments import plot_style

RULES = ("s1", "voice", "clause", "lexical")
NAMES = dict(zip(RULES, ("S1", "Voice", "Clause", "Lexical")))
COLORS = plot_style.RULE_COLORS
INK = "#25323B"
GREY = "#76848A"
LIGHT = "#D1D8DA"
CUES = ("#007D76", "#AA4B80")
DIVERGING = colors.LinearSegmentedColormap.from_list(
    "signed_effect",
    [
        (0, "#713254"),
        (0.31, "#B76795"),
        (0.5, "#F7F6F2"),
        (0.69, "#53A491"),
        (1, "#005B53"),
    ],
)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 12,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8B9699",
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.grid": False,
    "pdf.fonttype": 42,
}


def panel(ax, letter, title):
    ax.set_title(
        f"({letter}) {title}",
        loc="left",
        color=INK,
        fontsize=12,
        fontweight="semibold",
        pad=9,
    )


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#E0E5E5", linewidth=0.7)


def legend(fig, handles, columns):
    fig.legend(
        handles=handles,
        ncol=columns,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        columnspacing=1.5,
        handlelength=1.7,
    )


@plt.rc_context(plot_style.PAPER_TEXT)
def score_distributions(load, crossfit):
    specs = [
        ("s1_seed0", "S1", "own_L32", 32),
        ("lexical_e10", "Lexical", "own_L35", 35),
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(plot_style.PAPER_TEXT_WIDTH, 3.07), sharex="row", sharey=True
    )
    numbers = []
    for row, (variant, name, ablation, layer) in enumerate(specs):
        for col, arm in enumerate(("unablated", ablation)):
            ax = axes[row, col]
            records = load(f"residuals/layer_check/{variant}/{arm}.jsonl")
            margin = np.array([entry["logit_margin"] for entry in records])
            labels = np.array([entry["cue_label"] for entry in records])
            rng = np.random.default_rng(12)
            for cue, color in enumerate(CUES):
                values = margin[labels == cue]
                y = 1 - cue
                ax.scatter(
                    values,
                    y + rng.uniform(-0.16, 0.16, len(values)),
                    s=4.4,
                    facecolors=color,
                    linewidths=0,
                    alpha=0.78,
                )
                ax.plot(np.median(values), y - 0.23, marker="D", ms=3.3, color=INK)
            ax.axvline(0, color=INK, ls="--", lw=0.7)
            ax.set(yticks=[1, 0], yticklabels=["Cue 0", "Cue 1"], ylim=(-0.43, 1.4))
            grid(ax, "x")
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            condition = (
                "before ablation" if col == 0 else f"after layer {layer} ablation"
            )
            plot_style.paper_panel_title(
                ax, "abcd"[row * 2 + col], f"{name}, {condition}"
            )
            numbers.append(
                dict(
                    variant=variant,
                    arm=arm,
                    n=len(records),
                    standard=float(np.mean((margin > 0) == labels)),
                    cross_fitted=crossfit(records),
                    predicts_1=float(np.mean(margin > 0)),
                )
            )
        axes[row, 0].set_xticks(range(-10, 6 if row == 0 else 21, 5))
    fig.subplots_adjust(
        left=0.086, right=0.984, top=0.977, bottom=0.277, wspace=0.14, hspace=0.55
    )
    fig.supxlabel(
        "Final answer score (logit for 1 minus logit for 0)",
        y=0.108,
        fontsize=plt.rcParams["axes.labelsize"],
    )
    legend(
        fig,
        [
            Line2D([], [], marker="D", ms=3.3, color=INK, ls="none", label="Median"),
            Line2D([], [], ls="--", lw=0.7, color=INK, label="Decision threshold"),
        ],
        2,
    )
    return fig, numbers


@plt.rc_context(plot_style.PAPER_TEXT)
def flip_control(data):
    rows = {
        (r["target"], r["model"], r["space"], r["adapter"]): r for r in data["probes"]
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(plot_style.PAPER_TEXT_WIDTH, 2.24), sharex=True, sharey=True
    )
    groups = [
        ("clause", "linear"),
        ("clause", "rbf"),
        ("voice", "linear"),
        ("voice", "rbf"),
    ]
    positions = [3.3, 2.45, 1.05, 0.2]
    for ax, letter, space, title in zip(
        axes,
        "ab",
        ("raw", "perp_r_a"),
        ("Full layer-35 activations", "Two answer directions removed"),
    ):
        for (rule, model), y in zip(groups, positions):
            pair = [rows[rule, model, space, arm] for arm in ("flipped", "normal")]
            ax.hlines(y, pair[0]["z"], pair[1]["z"], color=LIGHT, lw=1.15)
            for r, marker in zip(pair, ("s", "o")):
                score = r["z"]
                lo, hi = r["z_ci95"]
                ax.errorbar(
                    score,
                    y,
                    xerr=[[score - lo], [hi - score]],
                    fmt=marker,
                    ms=4,
                    lw=0.8,
                    capsize=1.75,
                    mew=0.8,
                    color=COLORS[rule],
                    mfc="white" if marker == "s" else COLORS[rule],
                )
        ax.axvline(0, lw=0.65, color=INK)
        ax.set(
            xlim=(-15, 15),
            xticks=[-10, -5, 0, 5, 10],
            ylim=(-0.35, 3.85),
            yticks=positions,
            yticklabels=[
                "Clause · linear",
                "Clause · RBF",
                "Voice · linear",
                "Voice · RBF",
            ],
        )
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        plot_style.paper_panel_title(ax, letter, title)
    fig.subplots_adjust(left=0.172, right=0.983, top=0.975, bottom=0.365, wspace=0.16)
    fig.supxlabel(
        "Standardised probe score", y=0.132, fontsize=plt.rcParams["axes.labelsize"]
    )
    legend(
        fig,
        [
            Line2D(
                [], [], ls="none", marker="o", ms=4, color=INK, label="Normal mapping"
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="s",
                ms=4,
                color=INK,
                mfc="white",
                label="Reversed mapping",
            ),
        ],
        2,
    )
    return fig


def answer_share(data):
    fig, ax = plt.subplots(figsize=(8.3, 3.85))
    for rule in RULES:
        values = 100 * np.array([r["answer_share"] for r in data["parts"][rule]])
        x = np.arange(values.shape[1])
        ax.fill_between(
            x, values.min(0), values.max(0), color=COLORS[rule], alpha=0.16, lw=0
        )
        ax.plot(
            x,
            values.mean(0),
            lw=2.4,
            color=COLORS[rule],
            label=f"{NAMES[rule]} ({len(values)} seeds)",
        )
    ax.set(
        xlim=(0, 35), ylim=(0, 100), xlabel="Layer", ylabel="Answer-component share (%)"
    )
    grid(ax)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.29)
    legend(fig, ax.get_lines(), 4)
    return fig


@plt.rc_context(plot_style.PAPER_TEXT)
def cue_geometry(data):
    cosines = data["cosines"]
    groups = [cosines["same_rule_across_seeds"], cosines["cross_rule"]]
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(plot_style.PAPER_TEXT_WIDTH, 3.34),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 6]},
    )
    for ax, group, letter, title in zip(
        axes, groups, "ab", ("Same rule across training seeds", "Different rules")
    ):
        labels = [" – ".join(NAMES[s] for s in name.split("-")) for name in group]
        mat = np.array(list(group.values()))
        im = ax.imshow(
            mat, cmap=DIVERGING, aspect="auto", interpolation="nearest", vmin=-1, vmax=1
        )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_yticks(np.arange(0.5, len(labels) - 1), minor=True)
        ax.grid(which="minor", axis="y", color="white", lw=0.65)
        ax.tick_params(axis="y", which="both", length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
        plot_style.paper_panel_title(ax, letter, title)
    axes[-1].set_xticks(np.arange(0, 36, 5))
    fig.subplots_adjust(left=0.182, right=0.985, top=0.975, bottom=0.307, hspace=0.35)
    fig.supxlabel("Layer", x=0.5835, y=0.142, fontsize=plt.rcParams["axes.labelsize"])
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.3585, 0.098, 0.45, 0.025]),
        orientation="horizontal",
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    bar.set_label("Cue-direction similarity (cosine)", labelpad=2)
    bar.outline.set_visible(False)
    return fig


def transfer(data):
    pairs = [(s, t) for s in RULES for t in RULES if t != s]
    rows = {(r["source"], r["target"], r["layer"]): r for r in data["tests"]}
    layers = data["layers"]
    mat = np.array([[rows[s, t, k]["d"] for k in layers] for s, t in pairs])
    limit = np.ceil(np.max(abs(mat)))
    fig, ax = plt.subplots(figsize=(8.2, 6.15))
    im = ax.imshow(
        mat,
        cmap=DIVERGING,
        vmin=-limit,
        vmax=limit,
        aspect="auto",
        interpolation="nearest",
    )
    for i, (s, t) in enumerate(pairs):
        for j, k in enumerate(layers):
            if rows[s, t, k]["p_holm"] < 0.05:
                ax.plot(
                    j,
                    i,
                    "o",
                    ms=3.2,
                    color=plot_style.heatmap_text_color(im, mat[i, j]),
                )
    for end in [2.5, 5.5, 8.5]:
        ax.axhline(end, color="white", lw=3)
    ax.set(
        xticks=range(len(layers)),
        xticklabels=layers,
        xlabel="Layer",
        yticks=range(len(pairs)),
        yticklabels=[f"{NAMES[s]} → {NAMES[t]}" for s, t in pairs],
    )
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.198, right=0.97, top=0.98, bottom=0.245)
    bar = fig.colorbar(
        im, cax=fig.add_axes([0.22, 0.09, 0.38, 0.028]), orientation="horizontal"
    )
    bar.set_label("Standardised transfer score")
    bar.outline.set_visible(False)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ms=4,
                color=INK,
                ls="none",
                label="Adjusted $p$ < 0.05",
            )
        ],
        loc="center",
        bbox_to_anchor=(0.80, 0.095),
        fontsize=11,
    )
    return fig


@plt.rc_context(plot_style.PAPER_TEXT)
def shared_ablation(data, controls=False):
    fig, axes = plt.subplots(
        2, 2, figsize=(plot_style.PAPER_TEXT_WIDTH, 3.17), sharex=True, sharey=True
    )
    layers = range(27, 31)
    arms = (
        ("shared_loo", "o", "Other rules’ cues"),
        ("own_cue", "^", "Own cue"),
        ("own_answer", "s", "Own answer"),
    )
    for ax, rule, letter in zip(axes.flat, RULES, "abcd"):
        for layer in layers:
            row = data.get(f"{rule}_L{layer}")
            if row is None:
                if layer == 29:
                    ax.axvspan(28.55, 30.45, color="#F0F2F2", lw=0)
                    ax.text(
                        29.5,
                        0.78,
                        "Not run",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        color="#536168",
                    )
                continue
            if controls:
                for offset, (arm, marker, _) in zip((-0.15, 0, 0.15), arms):
                    ax.plot(
                        layer + offset,
                        100 * row[arm]["gap_drop"],
                        marker,
                        ms=3.5,
                        color=COLORS[rule],
                        mfc=COLORS[rule] if arm == "shared_loo" else "white",
                        mew=0.9,
                    )
            else:
                random = 100 * (
                    1 - np.array(row["random_gap"]) / row["unablated"]["gap"]
                )
                assert len(random) == 200
                ax.vlines(
                    layer, random.min(), random.max(), lw=4, color=LIGHT, zorder=2
                )
                ax.plot(
                    layer,
                    100 * row["shared_loo"]["gap_drop"],
                    "o",
                    color=COLORS[rule],
                    ms=4.6,
                    mec="white",
                    mew=0.45,
                    zorder=3,
                )
        ax.axhline(0, color=GREY, lw=0.55, ls="--")
        ax.set(
            xticks=list(layers),
            xlim=(26.55, 30.45),
            ylim=(-5, 106) if controls else (-1.55, 3.3),
            yticks=[0, 25, 50, 75, 100] if controls else [-1, 0, 1, 2, 3],
        )
        plot_style.paper_panel_title(ax, letter, NAMES[rule])
        grid(ax)
    fig.subplots_adjust(
        left=0.106, right=0.986, top=0.976, bottom=0.272, hspace=0.36, wspace=0.17
    )
    label_size = plt.rcParams["axes.labelsize"]
    fig.supylabel("Reduction in cue gap (%)", x=0.014, y=0.59, fontsize=label_size)
    fig.supxlabel("Intervention layer", y=0.106, fontsize=label_size)
    if controls:
        handles = [
            Line2D(
                [],
                [],
                marker=m,
                ms=3.5,
                mfc=INK if i == 0 else "white",
                color=INK,
                ls="none",
                label=s,
            )
            for i, (_, m, s) in enumerate(arms)
        ]
    else:
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ms=3.5,
                ls="none",
                color=INK,
                label="Other rules’ cues",
            ),
            Patch(facecolor=LIGHT, label="Range of 200 random subspaces"),
        ]
    legend(fig, handles, len(handles))
    return fig


def lexical_comparison(data):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.05))
    models = (
        ("lexical_05b", "Qwen2.5-0.5B", "o", "#734786"),
        ("lexical_e10", "Qwen2.5-3B", "s", "#AC88BE"),
    )
    handles = []
    for variant, label, marker, color in models:
        row = data[variant]
        x = 100 * np.array(row["layers"]) / max(row["layers"])
        for ax, key in zip(axes, ("dot", "base_pres")):
            (line,) = ax.plot(
                x,
                [100 * r[key] for r in row["own"]],
                color=color,
                lw=2,
                marker=marker,
                markevery=3,
                ms=4,
                label=label,
            )
        handles.append(line)
        axes[0].axhline(100 * row["base"]["dot"], color=color, lw=1.3, ls=":")
    axes[1].axhline(95, color=INK, lw=1.2, ls="--")
    for ax, letter, title in zip(
        axes, "ab", ("Cross-fitted rule-following", "Base predictions preserved")
    ):
        panel(ax, letter, title)
        ax.set(
            xlim=(-1.5, 101.5),
            xticks=[0, 25, 50, 75, 100],
            ylim=(35, 103),
            yticks=[40, 50, 60, 70, 80, 90, 100],
        )
        grid(ax)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].set_ylabel("Preservation (%)")
    fig.subplots_adjust(left=0.087, right=0.978, top=0.89, bottom=0.31, wspace=0.30)
    fig.supxlabel("Relative layer depth (%)", y=0.17, fontsize=11)
    handles += [
        Line2D([], [], color=INK, ls=":", label="Base accuracy"),
        Line2D([], [], color=INK, ls="--", label="95% target"),
    ]
    legend(fig, handles, 4)
    return fig


def architecture(data):
    fig, axes = plt.subplots(
        1, 2, figsize=(8.65, 4.0), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    ax, bx = axes
    styles = [
        ("qwen05b", "Qwen2.5-0.5B", "D", "#586D75"),
        ("qwen3b", "Qwen2.5-3B", "o", "#135C70"),
        ("gptoss20b", "GPT-OSS-20B", "s", "#8B4163"),
    ]
    matrices = []
    handles = []
    for key, label, marker, color in styles:
        if key == "qwen05b":
            matrix = np.array(data[key]["l18"]["cos"])
            depth = [100 * 18 / 23]
            means = [matrix[np.triu_indices(3, 1)].mean()]
        else:
            rows = data[key]
            depth = 100 * np.array([r["depth"] for r in rows])
            means = [r["mean_cross_cos"] for r in rows]
            null = np.array([r["null_abs95"] for r in rows])
            ax.fill_between(depth, -null, null, color=color, alpha=0.09, lw=0)
            matrix = np.array(rows[-1]["cos"])
        if key == "qwen05b":
            (line,) = ax.plot(
                depth,
                means,
                color=INK,
                marker=marker,
                ms=8,
                ls="none",
                mec="white",
                mew=0.9,
                zorder=5,
                label=label,
            )
        else:
            (line,) = ax.plot(
                depth,
                means,
                color=color,
                marker=marker,
                markevery=4,
                ms=5,
                lw=2,
                label=label,
            )
        handles.append(line)
        matrices.append(matrix)
    ax.axhline(0, color=GREY, lw=0.9, ls=":")
    ax.set(
        xlabel="Relative layer depth (%)",
        ylabel="Mean cross-rule cosine",
        xlim=(-2, 102),
        xticks=[0, 25, 50, 75, 100],
    )
    grid(ax)
    panel(ax, "a", "Rule alignment by depth")
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    mat = np.array(
        [[m[i, j] if j < len(m) else np.nan for m in matrices] for i, j in pairs]
    )
    im = bx.imshow(mat, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for i, j in np.ndindex(mat.shape):
        x = mat[i, j]
        value = round(float(x), 2) or 0.0
        bx.text(
            j,
            i,
            f"{value:.2f}" if np.isfinite(x) else "—",
            ha="center",
            va="center",
            color=plot_style.heatmap_text_color(im, x) if np.isfinite(x) else GREY,
            fontsize=10,
        )
    bx.set(
        xticks=[0, 1, 2],
        xticklabels=["0.5B\nL18", "3B\nL35", "20B\nL23"],
        yticks=range(6),
        yticklabels=[f"{NAMES[RULES[i]]} – {NAMES[RULES[j]]}" for i, j in pairs],
    )
    bx.tick_params(length=0)
    bx.spines[["left", "bottom"]].set_visible(False)
    panel(bx, "b", "Pairwise cosine at selected layers")
    fig.subplots_adjust(left=0.087, right=0.982, top=0.88, bottom=0.26, wspace=0.53)
    legend(fig, handles, 3)
    return fig
