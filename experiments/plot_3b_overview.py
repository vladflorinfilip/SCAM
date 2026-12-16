"""Overview figure: per-layer own-rule ablation (3B full scans) and L30 rule-direction cosines."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import plot_style
from experiments.figure_paths import figure_path

D = "data/outputs/residuals"
plot_style.apply()
fig, axes = plt.subplots(1, 2, figsize=(plot_style.DOUBLE_COLUMN, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
for r in ["s1", "voice", "clause", "lexical_e6"]:
    c = plot_style.RULE_COLORS["lexical" if r == "lexical_e6" else r]
    l = json.load(open(f"{D}/scans/3b_full/{r}_residual_scan_3b_full/layer_scan.json"))
    xs = sorted(map(int, l))
    axes[0].plot(xs, [l[str(x)]["follow"] for x in xs], "-o", ms=2.5, color=c, label=r)
axes[0].axhline(.5, color=plot_style.CHANCE_COLOR, ls=":", lw=.8, label="chance")
plot_style.panel_title(axes[0], "a", "Own-direction removal")
axes[0].set(xlabel="Layer (Qwen2.5-3B, 36 blocks)", ylabel="Rule following after removing direction", ylim=(0, 1.05))
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
g = json.load(open(f"{D}/transfer/four_rule_3b_l30_lexical_e6/direction_geometry.json"))
m, n = np.array(g["cosines"]), g["names"]
im = plot_style.heatmap(axes[1], m, vmin=-1, vmax=1, cmap="RdBu_r")
axes[1].set(xticks=range(len(n)), xticklabels=n, yticks=range(len(n)), yticklabels=n,
            title="Direction cosine (layer 30)")
plot_style.panel_title(axes[1], "b", "Direction cosine (L30)")
plot_style.annotate_heatmap(axes[1], im, m, fmt=".2f")
fig.colorbar(im, ax=axes[1], shrink=.8)
fig.subplots_adjust(left=.08, right=.99, top=.84, bottom=.29, wspace=.3)
for directory in ("data/outputs/lab_book", "data/outputs/supervisor_summary", "data/outputs/figures_3b"):
    fig.savefig(figure_path(f"{directory}/layers.png" if "figures_3b" not in directory else
                f"{directory}/overview_layers_and_cosines.png"),
                dpi=plot_style.EXPORT_DPI, bbox_inches="tight")
