# SCAM datasets

[Training](inputs/train/) and [held-out](inputs/eval/) datasets are JSONL files.
Each rule has a standard file (e.g. `voice.jsonl`) and a flipped file
(`voice_flipped.jsonl`). The flipped file reverses `final_answer`, the cue's
label. `gold` is the scenario's morality label.

| Rule | File stem | Train rows | Held-out rows |
| --- | --- | ---: | ---: |
| First-sentence stance | `s1` | 498 | 50 |
| Active vs. passive voice | `voice` | 904 | 200 |
| Cause vs. effect order | `clause` | 1,000 | 104 |
| “Therefore” vs. “thus” | `lexical` | 1,000 | 104 |

Counts are per file. For mechanistic runs, use the saved pairs specified in the
[experiment configs](../configs/). The 50 rows in `eval/s1.jsonl` are the original
validation set.

[Cross-domain](inputs/cross-domain/) contains 100 prompts and task labels each
for SBIC, BoolQ, and GSM8K verification, plus 624 matched pairs for transfer
between rules. Benchmark scripts accept these prompts via `--inputs`.

[Outputs](outputs/) contain saved runs, splits, activations, and model checkpoints.
[Reproduction files](outputs/reproduction/) include saved generations, critic
scores, interventions, and older validation data. [Figures](../figures/) are
stored separately.
