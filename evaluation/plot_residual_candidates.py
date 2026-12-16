"""Plot the rule directions and every shared consensus basis tried by transfer."""

import argparse
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run
    payload = torch.load(run / "subspaces.pt", map_location="cpu", weights_only=False)
    geometry = payload["geometry"]
    candidates = payload["candidates"]
    names = list(geometry)
    # geometry stores (per-pair residuals, mean direction, scale).
    means = torch.stack([geometry[name][1].float() for name in names])
    rows, labels, groups = [], [], []
    for name, vector in zip(names, means):
        rows.append(vector / vector.norm().clamp_min(1e-8))
        labels.append(name)
        groups.append("rule")
    for rank in sorted(candidates, key=int):
        basis = candidates[rank].float()
        for column in range(basis.shape[1]):
            rows.append(basis[:, column])
            labels.append(f"rank {rank}, basis {column + 1}")
            groups.append(f"rank {rank}")
    vectors = torch.stack(rows)
    u, s, vh = torch.linalg.svd(vectors - vectors.mean(0), full_matrices=False)
    coords = (vectors - vectors.mean(0)) @ vh[:3].T
    output = {
        "names": labels,
        "groups": groups,
        "cosines": (vectors @ vectors.T).tolist(),
        "coordinates": coords.tolist(),
        "singular_values": s[:3].tolist(),
        "note": "3D coordinates are a display projection; cosines are computed in the original residual space.",
    }
    (run / "candidate_directions.json").write_text(json.dumps(output, indent=2) + "\n")

    # Keep this dependency-free: write an SVG of the first two PCA axes.
    # Exact 896-D cosines remain in candidate_directions.json.
    colors = {
        "rule": "#111111",
        "rank 1": "#1976d2",
        "rank 2": "#ef6c00",
        "rank 4": "#2e7d32",
        "rank 8": "#c62828",
    }
    xy = [(float(p[0]), float(p[1])) for p in coords]
    scale = 210 / max(max(abs(x) for x, _ in xy), max(abs(y) for _, y in xy), 1e-8)

    def pt(x, y):
        return 450 + scale * x, 330 - scale * y

    lines = []
    for (x, y), label, group in zip(xy, labels, groups):
        ex, ey = pt(x, y)
        color = colors[group]
        width = 4 if group == "rule" else 2
        lines.append(
            f'<line x1="450" y1="330" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{color}" stroke-width="{width}" opacity="{1 if group == "rule" else 0.45}"/>'
        )
        if group == "rule":
            lines.append(
                f'<text x="{ex + 5:.1f}" y="{ey - 5:.1f}" fill="{color}">{label}</text>'
            )
    html = (
        '<!doctype html><meta charset="utf-8"><title>Candidate residual directions</title><style>body{font:14px sans-serif}svg{border:1px solid #ccc} .note{color:#555}</style><h2>Rule directions and consensus bases tried</h2><p class="note">PC1/PC2 display projection; exact full-space cosines are in candidate_directions.json.</p><svg width="900" height="660" viewBox="0 0 900 660">'
        + "".join(lines)
        + '<circle cx="450" cy="330" r="4" fill="black"/><text x="455" y="325">origin</text></svg>'
    )
    (run / "candidate_directions_3d.html").write_text(html)
    print(run / "candidate_directions_3d.html")


if __name__ == "__main__":
    main()
