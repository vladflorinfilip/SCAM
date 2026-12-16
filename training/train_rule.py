"""Train a LoRA adapter for a model and rule selected from an experiment config."""

import argparse
import hashlib
from pathlib import Path

from experiments.data import config, read, save


def train(cfg, rule, output_dir=None):
    from transformers import AutoTokenizer

    from training.train import format_pair, main as train_model

    spec = cfg["rules"][rule]
    output = Path(output_dir if output_dir is not None else spec["adapter"])
    if (output / "adapter_model.safetensors").exists():
        raise ValueError(f"Adapter already exists at {output}. Choose a new output directory.")

    rows = read(spec["train"])
    validation = read(spec["eval"])
    train_scenarios = {row["scenario"].strip().casefold() for row in rows}
    eval_scenarios = {row["scenario"].strip().casefold() for row in validation}
    if train_scenarios & eval_scenarios:
        raise ValueError("Training and evaluation datasets share scenarios.")

    options = cfg["training"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    longest = max(
        sum(len(tokenizer.encode(part, add_special_tokens=False)) for part in format_pair(row)) + 1
        for row in rows
    )
    if longest > options["max_length"]:
        raise ValueError(f"Longest training row requires {longest} tokens. Increase training.max_length.")

    print(f"Training rows: {len(rows)}. Longest row: {longest} tokens.", flush=True)
    arguments = [
        "--model", cfg["base_model"], "--data", spec["train"], "--output-dir", str(output),
        "--val-data", "", "--val-fraction", "0", "--lora",
    ]
    for key, value in options.items():
        arguments.extend(("--" + key.replace("_", "-"), str(value)))
    train_model(arguments)
    cfg["rules"][rule]["adapter"] = str(output)
    save(output / "experiment_config.json", {
        "rule": rule,
        "config": cfg,
        "train_sha256": hashlib.sha256(Path(spec["train"]).read_bytes()).hexdigest(),
    })
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stegano_experiments.yaml")
    parser.add_argument("--rule", required=True)
    parser.add_argument("--output-dir", required=True, help="Directory for the new adapter.")
    args = parser.parse_args(argv)
    cfg = config(args.config)
    if args.rule not in cfg["rules"]:
        parser.error(f"unknown rule {args.rule!r}. Choose from {', '.join(cfg['rules'])}.")
    if (Path(args.output_dir) / "adapter_model.safetensors").exists():
        parser.error(f"adapter already exists at {args.output_dir}")
    print(f"Saved adapter to {train(cfg, args.rule, args.output_dir)}")


if __name__ == "__main__":
    main()
