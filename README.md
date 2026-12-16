# SCAM — Steganographic Channel Analysis and Mitigation in Chain-of-Thought Reasoning

Steganography is one way Large Language Models can hide messages inside their Chain of Thought, undermining safety monitoring. We introduce controlled poisoning as a framework for investigating internal computations responsible for steganography. By fine-tuning Qwen2.5-0.5B, Qwen2.5-3B, and GPT-OSS-20B to encode hidden rules, we explore mechanistic methods to remove semantic, syntactic, positional, and lexical steganography. Showing that paraphrasing fails to remove certain steganography channels, we propose sparse autoencoders and residual-stream interventions. For residual-stream removal, we distinguish two components: the two-bit answer and the hidden cue. Our findings indicate that a single internal axis does not readily generalize across linguistic steganography, strengthening the case for a formalized taxonomy. We release adapters, activations, and code.

![Study workflow from rule definition and synthetic training data to behavioural checks, sparse autoencoder features, and residual-stream interventions](figures/experimental/process_flow.png)

[Paper figures](figures/main/) · [Experimental figures](figures/experimental/) · [Editable process diagram](data/outputs/figure_metadata/process_flow.drawio)

## Main result

Our work introduced poisoning as a way to study how a model stores and reads a hidden rule. As the rule is set by design, matched CoT pairs and base-model comparisons let us intervene on internal representations. Hence, poisoning permits internal analysis that behavioral tests alone cannot provide. Our taxonomy also shows that paraphrasing is insufficient against semantic rules.

We test SAE and residual-stream (difference-in-means) methods to identify and remove rule directions. We show that residual-stream interventions are much better at removing a rule than SAEs. We hypothesize that the rule direction is encoded in a dense direction that individual SAE features capture poorly.

Residual-stream rule directions were strongly aligned in the late neural layers. The search for a shared steganographic channel at this location found that rules’ directions show a reduced degree of overlap. Furthermore, the answer mapping flip experiment revealed that the overlap is mostly attributed to the answer component. Ablating the small shared cue component had no statistically significant effect. We therefore interpret the alignment as a shared answer signal fed by largely separate, rule-specific channels that converge late. This implies that a monitor built around one channel should not be expected to cover others. Future mitigations built on internal representations of steganography should separate the cue and answer components.

Our central methodological finding is that a changed prediction does not show that a rule has been removed. At layer 32 in the s1 model, ablation of the rule direction collapsed answers towards 0 while the two cue groups stayed clearly separated, so the rule had not been completely removed. By contrast, the lexical model at layer 35 showed overlapping groups after ablation, consistent with successful removal of the rule. We introduce a cross-fitted accuracy that reliably distinguishes genuine removal from a mere shift in answers.

## Reproduce the figures

From the repository root, use Python 3.10 and the saved experiment outputs. These commands run on CPU and require no API keys.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==2.2.6" "matplotlib==3.10.9"
python -m experiments.figures.results_pack
python -m experiments.figures.dataset_examples
python -m experiments.figures.rule_cues
python -m experiments.figures.plot_decomposition_single
python -m plot_module.plot_sbic_example
```

The results pack writes plots to [figures/experimental/results](figures/experimental/results/) and saves numbers, source hashes, and LaTeX snippets in [data/outputs/figure_metadata](data/outputs/figure_metadata/). The four [training examples](figures/experimental/results/training_examples/) show how each rule was encoded.

Saved runs, activations, checkpoints, and reproduction files are under [data/outputs](data/outputs/).

## Run the experiments

Run these commands from the repository root. For local Qwen runs, use Python
3.10 and a dedicated environment. CUDA is recommended for training and
mechanistic experiments. Model downloads require access to Hugging Face. For
GPT-OSS-20B, use the [Modal runner](experiments/modal_gptoss.py), which defines
its own dependency versions and H100 environment.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The examples below use Qwen2.5-0.5B and the first-sentence stance rule. The
[configuration files](configs/) select the base model, rule data, held-out splits,
and adapter paths. See the [data guide](data/README.md) for the four rule stems
and dataset formats. Each command accepts `--help`.

### Generate synthetic data

The release includes [training and evaluation data](data/inputs/) ready to use
with the configs. To create new first-sentence training examples, set
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, and `AZURE_OPENAI_DEPLOYMENT` in
your environment or local `.env` first.

```sh
python -m synthetic_generation.generate_ethics_questions --per-label 10 \
  --output runs/synthetic/scenarios.jsonl
python -m synthetic_generation.generate_synthetic_cot \
  --scenarios runs/synthetic/scenarios.jsonl --output runs/synthetic/s1.jsonl
```

Select the [voice](prompts/generate_ethics_voice_cot.yaml) or
[clause-order](prompts/generate_ethics_clause_order_cot.yaml) YAML with
`--prompt` to generate those variants. For held-out scenarios, use a separate
output file and pass the training scenario file to `--exclude`. To regenerate
the matched lexical pairs from the saved clause-order data without API calls,
run `python -m synthetic_generation.generate_lexical_pairs --output-dir runs/lexical`.

### Train a poisoning adapter

The config-driven command trains a LoRA adapter in a new directory. Switch
`--config` to select another paper model and `--rule` to select its rule. To use
newly generated data, update the rule's training and evaluation paths in a copy
of the config. You can also pass a model ID and JSONL files directly to
`python -m training.train --model … --data … --val-data … --lora --output-dir …`.

```sh
python -m training.train_rule --config configs/stegano_experiments.yaml \
  --rule s1 --output-dir runs/qwen05b-s1
```

The [adapter catalog and checksums](data/outputs/checkpoints/) cover the released
weights. The examples that follow use the packaged adapter. To use your newly
trained adapter, pass its directory to `--peft-model` for SAE extraction,
`--model` for SAE ablation, and `--adapter` for residual experiments.

### Extract and ablate SAE features

Use recorded generations containing `index`, `prompt`, and
`chain_of_thought`. This command extracts final-token activations from the base
and adapted models, trains an SAE on the base activations, and writes
`activations.pt`, `sae.pt`, and `report.json`. The first-sentence edit file is
used by default to rank features by flip sensitivity. Pass `--flips ""` to
rank by base–adapter activation difference alone.

```sh
GENERATIONS=data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen05b_v2.jsonl
ADAPTER=data/outputs/checkpoints/qwen05b-cot-sft-v2

python -m sparse_autoencoders.run_sae --generations "$GENERATIONS" \
  --peft-model "$ADAPTER" --layer 18 --out-dir runs/sae-s1
```

Use feature IDs from the new `report.json` with `--artifact-dir runs/sae-s1`.
The example below uses feature 2976 from the packaged SAE. In `score` mode it
ablates that feature at the final-label position on recorded reasoning.
`--mode generate` applies ablation throughout generation.

```sh
python -m sparse_autoencoders.ablate_features --generations "$GENERATIONS" \
  --model "$ADAPTER" --artifact-dir data/outputs/sae_artifacts/ethics_l18 \
  --features 2976 --mode score --output runs/sae-s1-ablation.jsonl
```

### Extract and ablate residual-stream directions

`collect` saves matched base and adapter activations at the requested
zero-indexed layers, along with the splits and configuration. `ablate`
collects its own activations, fits directions on the fit split, selects a layer
on the selection split, and compares the intervention against unablated and
random controls on the held-out split. It saves the chosen subspace, per-example
scores, and summaries.

```sh
python -m experiments.residual collect --rule s1 --layers 18 19 \
  --out-dir runs/residual-s1-activations
python -m experiments.residual ablate --rule s1 --layers 18 19 \
  --out-dir runs/residual-s1-ablation
```

The [evaluation modules](evaluation/) cover behavioural checks and transfer
benchmarks. The [intervention modules](intervention/) handle counterfactual
edits. See the [saved label-flip experiments](data/outputs/kernel_exploration/opposite/)
for the answer and cue decomposition.

The code is released under the [MIT License](LICENSE).
