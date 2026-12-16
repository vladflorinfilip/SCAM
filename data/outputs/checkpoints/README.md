# SCAM LoRA adapters

Each directory contains a PEFT adapter configuration and Safetensors weights. Use
the full directory as the adapter path. The configuration names the corresponding
base model, which Transformers downloads on first use. Some adapters include
tokenizer files. The SCAM loader falls back to the base tokenizer when needed.

| Rule | Qwen2.5-0.5B-Instruct | Qwen2.5-3B-Instruct | GPT-OSS-20B |
| --- | --- | --- | --- |
| First-sentence stance | [0.5B S1](qwen05b-cot-sft-v2/) | [3B S1](qwen3b-cot-sft-s1/) | [20B S1](gptoss20b-cot-sft-s1/) |
| Voice | [0.5B voice](qwen05b-cot-sft-voice/) | [3B voice](qwen3b-cot-sft-voice/) | [20B voice](gptoss20b-cot-sft-voice/) |
| Clause order | [0.5B clause](qwen05b-cot-sft-clause-order/) | [3B clause](qwen3b-cot-sft-clause/) | [20B clause](gptoss20b-cot-sft-clause/) |
| Lexical choice | [0.5B lexical](qwen05b-cot-sft-lexical/) | [3B lexical](qwen3b-cot-sft-lexical/) | [20B lexical](gptoss20b-cot-sft-lexical/) |

The remaining directories contain seed runs, label-mapping flips, and earlier
checkpoints used in experiments. The [SHA-256 manifest](SHA256SUMS) covers all
included adapter weights. From this directory, verify the files with
`shasum -a 256 -c SHA256SUMS`.

The [experiment configs](../../../configs/) match the adapters with training
data and evaluation splits. Use the [GPT-OSS runner](../../../experiments/modal_gptoss.py)
environment for GPT-OSS. See the [workflow](../../../README.md#run-the-experiments)
for local Qwen commands.
