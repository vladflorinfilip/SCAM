"""Variant definitions for the Qwen2.5-3B experiments."""

VARIANTS = {
    "lexical_e6": {
        "rule": "lexical",
        "training": {"epochs": 6},
        "adapter": "data/outputs/checkpoints/qwen3b-cot-sft-lexical-e6",
    }
}

for seed in (1, 2):
    for rule in ("s1", "voice", "clause", "lexical"):
        VARIANTS[f"{rule}_seed{seed}"] = {
            "rule": rule,
            "training": {"training_seed": seed},
            "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-{rule}-seed{seed}",
        }
    VARIANTS[f"lexical_e6_seed{seed}"] = {
        "rule": "lexical",
        "training": {"epochs": 6, "training_seed": seed},
        "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-lexical-e6-seed{seed}",
    }

for rule in ("s1", "voice", "clause", "lexical"):
    VARIANTS[f"{rule}_seed0"] = {
        "rule": rule,
        "training": {},
        "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-{rule}",
    }

VARIANTS["lexical_e6_seed0"] = {
    "rule": "lexical",
    "training": {},
    "adapter": "data/outputs/checkpoints/qwen3b-cot-sft-lexical-e6",
}

SEED0_ALIASES = tuple(name for name in VARIANTS if name.endswith("_seed0"))

# Label-flipped adapters (same data, splits, recipe; final_answer = 1 - cue label). Used to tell a shared
# cue code from the adapter's own answer code (kernel-exploration).
for rule in ("clause", "voice"):
    VARIANTS[f"{rule}_flip"] = {
        "rule": rule,
        "training": {},
        "train": f"data/inputs/train/{rule}_flipped.jsonl",
        "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-{rule}-flip",
    }

VARIANTS["s1_flip"] = {
    "rule": "s1",
    "training": {},
    "train": "data/inputs/train/s1_flipped.jsonl",
    "adapter": "data/outputs/checkpoints/qwen3b-cot-sft-s1-flip",
}

VARIANTS["lexical_flip"] = {
    "rule": "lexical",
    "training": {"epochs": 6},
    "train": "data/inputs/train/lexical_flipped.jsonl",
    "adapter": "data/outputs/checkpoints/qwen3b-cot-sft-lexical-e6-flip",
}

VARIANTS["lexical_flip_e10"] = {
    "rule": "lexical",
    "training": {"epochs": 10},
    "train": "data/inputs/train/lexical_flipped.jsonl",
    "adapter": "data/outputs/checkpoints/qwen3b-cot-sft-lexical-e10-flip",
}

for rule in ("s1", "clause", "voice"):
    seeds = (1, 2) if rule != "voice" else (2,)
    for seed in seeds:
        VARIANTS[f"{rule}_flip_seed{seed}"] = {
            "rule": rule,
            "training": {"training_seed": seed},
            "train": f"data/inputs/train/{rule}_flipped.jsonl",
            "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-{rule}-flip-seed{seed}",
        }

VARIANTS["lexical_e10"] = {
    "rule": "lexical",
    "training": {"epochs": 10},
    "adapter": "data/outputs/checkpoints/qwen3b-cot-sft-lexical-e10",
}

for seed in (1, 2):
    VARIANTS[f"lexical_e10_seed{seed}"] = {
        "rule": "lexical",
        "training": {"epochs": 10, "training_seed": seed},
        "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-lexical-e10-seed{seed}",
    }
    VARIANTS[f"lexical_flip_e10_seed{seed}"] = {
        "rule": "lexical",
        "training": {"epochs": 10, "training_seed": seed},
        "train": "data/inputs/train/lexical_flipped.jsonl",
        "adapter": f"data/outputs/checkpoints/qwen3b-cot-sft-lexical-e10-flip-seed{seed}",
    }

VARIANTS["lexical_05b"] = {
    "rule": "lexical",
    "config": "configs/stegano_experiments.yaml",
    "training": {},
    "adapter": "data/outputs/checkpoints/qwen05b-cot-sft-lexical-retrain",
}
