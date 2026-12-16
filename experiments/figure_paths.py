"""Place repository figure exports under figures/ while preserving custom destinations."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
EXPERIMENTAL = FIGURES / "experimental"
OUTPUTS = ROOT / "data/outputs"

PAPER_FIGURES = {
    "lab_book/compare_05b_3b",
    "lab_book/cue_geometry",
    "lab_book/flip",
    "lab_book/geometry_3models",
    "lab_book/opposite",
    "close_gaps/fig_all_rules_layers",
    "close_gaps/fig_answer_share",
    "close_gaps/fig_cue_cosines",
    "close_gaps/fig_lexical_layers",
    "close_gaps/fig_shared_cue",
}


def figure_path(path):
    """Resolve an export path and create its destination directory."""
    path = Path(path)
    relative = path.absolute()
    if relative.is_relative_to(OUTPUTS):
        relative = relative.relative_to(OUTPUTS)
        if relative.with_suffix("").as_posix() in PAPER_FIGURES:
            path = FIGURES / "main" / relative.name
        elif path.suffix == ".html":
            path = OUTPUTS / relative
        elif relative.parts[0] == "sae_artifacts":
            path = EXPERIMENTAL / "data/outputs/sae_artifacts" / Path(*relative.parts[1:])
        else:
            path = EXPERIMENTAL / "experiments" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
