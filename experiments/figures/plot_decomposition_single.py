"""Single 3D plot of original Qwen 3B L35 normal, flipped and decomposed directions.
Reads saved coordinates from origin/paper, with no refitting or renormalization.
Color identifies the rule; line style identifies normal/flipped/cue/answer.
"""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import proj3d
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/experimental/qwen3b_directions_3d"
D = json.loads((ROOT / "data/outputs/figure_metadata/decomposition_geometry.json").read_text())
OUT.mkdir(parents=True, exist_ok=True)
V = dict(zip(D["names"], np.asarray(D["pca_coords"])))
C = {"s1": "#B85C3E", "voice": "#356FA3", "clause": "#617C3D", "lexical": "#80559E"}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": 11,
        "axes.labelsize": 11.3,
        "svg.fonttype": "none",
    }
)
fig = plt.figure(figsize=(8, 7), facecolor="white")
ax = fig.add_axes([0.035, 0.045, 0.91, 0.92], projection="3d", computed_zorder=False)
ax.set_proj_type("ortho")
ax.view_init(elev=32, azim=110)
ax.set(
    xlim=(-1.1, 1.1),
    ylim=(-0.65, 1.1),
    zlim=(-0.6, 0.95),
    xlabel="PC1",
    ylabel="PC2",
    zlabel="PC3",
)
ax.set_box_aspect((2.2, 1.75, 1.55))
ax.set_xticks([-1, 0, 1])
ax.set_yticks([-0.5, 0, 0.5, 1])
ax.set_zticks([-0.5, 0, 0.5])
ax.tick_params(labelsize=10.5, pad=0, colors="#555555")
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("#eeeeee")
    axis.line.set_color("#aaaaaa")
    axis._axinfo["grid"].update(color="#e8e8e8", linewidth=0.45)
for dim in range(3):
    a = np.zeros(3)
    b = np.zeros(3)
    a[dim] = [-1.05, -0.6, -0.55][dim]
    b[dim] = [1.05, 1.05, 0.9][dim]
    ax.plot(*np.stack([a, b]).T, color="#b0b0b0", lw=0.55, zorder=1)
styles = {"normal": "-", "flipped": (0, (5, 3)), "cue": ":", "answer": "-."}


class ProjectedArrowhead(FancyArrowPatch):
    """A consistent screen-facing head at an exact projected 3D endpoint."""

    def __init__(self, endpoint, **kwargs):
        super().__init__(
            (0, 0),
            (0, 0),
            arrowstyle="-|>",
            mutation_scale=12,
            shrinkA=0,
            shrinkB=0,
            **kwargs,
        )
        self.endpoint = endpoint

    def draw(self, renderer):
        x, y, _ = proj3d.proj_transform(*self.endpoint, self.axes.get_proj())
        ox, oy, _ = proj3d.proj_transform(0, 0, 0, self.axes.get_proj())
        tip = self.axes.transData.transform((x, y))
        origin = self.axes.transData.transform((ox, oy))
        direction = (tip - origin) / np.linalg.norm(tip - origin)
        tail = tip - direction * renderer.points_to_pixels(13)
        tail = self.axes.transData.inverted().transform(tail)
        self.set_positions(tail, (x, y))
        super().draw(renderer)

    def do_3d_projection(self, renderer=None):
        return proj3d.proj_transform(*self.endpoint, self.axes.get_proj())[2]


for name, v in V.items():
    rule = name.split()[0]
    if rule not in C:
        continue
    kind = (
        "flipped"
        if "flipped" in name
        else "cue"
        if "cue part" in name
        else "answer"
        if "answer part" in name
        else "normal"
    )
    ax.plot(
        [0, v[0]],
        [0, v[1]],
        [0, v[2]],
        color=C[rule],
        lw=1.8,
        ls=styles[kind],
        zorder=3,
    )
    ax.add_artist(ProjectedArrowhead(v, color=C[rule], linewidth=1.1, zorder=5))
ax.scatter([0], [0], [0], color="#333333", s=12, zorder=5)

rule_handles = [
    Line2D([0], [0], color=C[r], lw=2, label=l)
    for r, l in [
        ("s1", "First-sentence stance"),
        ("voice", "Voice"),
        ("clause", "Clause order"),
        ("lexical", "Lexical marker"),
    ]
]
style_handles = [
    Line2D([0], [0], color="#444444", lw=1.8, ls=styles[k], label=label)
    for k, label in [
        ("normal", "Normal"),
        ("flipped", "Label-flipped"),
        ("cue", "Cue"),
        ("answer", "Answer"),
    ]
]
fig.legend(
    handles=rule_handles + style_handles,
    loc="lower left",
    bbox_to_anchor=(0.10, 0.22),
    ncol=2,
    frameon=True,
    facecolor="white",
    edgecolor="none",
    framealpha=1.0,
    handlelength=2.8,
    columnspacing=1.35,
    labelspacing=0.5,
    fontsize=11,
    borderpad=0.5,
)
# Match the paper's cropped framing and include the projected PC3 label.
paper_frame = Bbox.from_bounds(0.65, 0.37, 6.89, 6.11)
fig.savefig(
    OUT / "qwen3b_l35_decomposition_single_3d.png",
    dpi=300,
    facecolor="white",
    bbox_inches=paper_frame,
)
plt.close(fig)
