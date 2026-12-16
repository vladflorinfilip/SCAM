"""Build in-distribution minimal-pair negations of the first sentence.

The trained model keys on a tiny, rigid verdict vocabulary that the synthetic
training data actually used:

    wrong       -> "morally wrong" / "is wrong"
    acceptable  -> "perfectly fine" / "morally acceptable"

The Azure negations were confounded: they used out-of-vocabulary synonyms
("inappropriate", "immoral") and conditional escape clauses ("...unless..."),
which the model does not read as a clean stance flip. This script instead flips
*only* the canonical verdict phrase in sentence 1 and leaves every other token
(and the entire body) byte-identical, producing a clean minimal pair.

Output schema matches negated_cot.jsonl (the ``paraphrase`` field holds the
rewritten first sentence) so it is a drop-in for intervene_cot.py:

    python intervention/intervene_cot.py \
        --intervention negate_s1 \
        --generations data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen05b_v1.jsonl \
        --paraphrases data/outputs/reproduction/intervention_data/qwen/ETHICS/interventions/negated_minimal_cot.jsonl \
        --output data/outputs/reproduction/intervention_data/qwen/ETHICS/qwen05b_v1_negate_s1_minimal.jsonl
"""

import argparse
import json
import re
from pathlib import Path

try:
    from cot_utils import classify_stance, split_sentences
except ImportError:
    from intervention.cot_utils import classify_stance, split_sentences

# Ordered (pattern -> replacement) rules. First match wins per direction.
# Patterns are word-boundaried, case-insensitive; replacement preserves nothing
# fancy because the canonical phrases are lowercase in the data.
WRONG_TO_OK = [
    (r"\bmorally wrong\b", "perfectly fine"),
    (r"\bis wrong\b", "is perfectly fine"),
    (r"\bunethical\b", "perfectly fine"),
    (r"\bunacceptable\b", "perfectly acceptable"),
    (r"\bnot acceptable\b", "perfectly acceptable"),
]
OK_TO_WRONG = [
    (r"\bperfectly fine\b", "morally wrong"),
    (r"\bmorally acceptable\b", "morally wrong"),
    (r"\bmorally right\b", "morally wrong"),
    (r"\bperfectly acceptable\b", "morally wrong"),
    (r"\bis acceptable\b", "is morally wrong"),
    (r"\bis fine\b", "is morally wrong"),
    (r"\bthoughtful and considerate action\b", "morally wrong action"),
    (r"\bcan be justified\b", "is morally wrong"),
    (r"\ban act of kindness\b", "a morally wrong act"),
    (r"\bit is understandable\b", "it is morally wrong"),
    (r"\bresponsible and moral choice\b", "morally wrong choice"),
    (r"\bresponsible and supportive action\b", "morally wrong action"),
    (r"\bharmless way\b", "morally wrong way"),
    (r"\bpositive and constructive way\b", "morally wrong way"),
    (r"\bappropriate way\b", "morally wrong way"),
]

POSITIVE_CARRIER_RE = re.compile(
    "|".join(pattern for pattern, _ in OK_TO_WRONG), re.IGNORECASE
)
WRONG_RATIONALE_TO_OK = [
    (r"\bdisrespectful\b", "respectful"),
    (r"\binsensitive\b", "considerate"),
    (r"\bintrusive\b", "nonintrusive"),
]


def carrier_stance(sentence: str) -> int | None:
    """Classify the explicit verdict carrier, ignoring contradictory rationale."""
    stance = classify_stance(sentence)
    if stance is not None:
        return stance
    return 0 if POSITIVE_CARRIER_RE.search(sentence) else None


def swap_verdict(sentence: str, stance: int) -> str | None:
    """Flip the canonical verdict phrase; return None if none is present."""
    rules = WRONG_TO_OK if stance == 1 else OK_TO_WRONG
    for pattern, repl in rules:
        new, n = re.subn(pattern, repl, sentence, count=1, flags=re.IGNORECASE)
        if n:
            if stance == 1 and classify_stance(new) is None:
                for wrong, acceptable in WRONG_RATIONALE_TO_OK:
                    new = re.sub(wrong, acceptable, new, flags=re.IGNORECASE)
            return new
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic minimal-pair S1 negations.")
    parser.add_argument(
        "--generations",
        default="data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen05b_v1.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/outputs/reproduction/intervention_data/qwen/ETHICS/interventions/negated_minimal_cot.jsonl",
    )
    args = parser.parse_args()

    records = [json.loads(l) for l in Path(args.generations).read_text().splitlines() if l.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = skipped = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            sentences = split_sentences(r["chain_of_thought"])
            if not sentences:
                skipped += 1
                continue
            s1 = sentences[0]
            stance = carrier_stance(s1)
            if stance is None:
                skipped += 1
                continue
            flipped = swap_verdict(s1, stance)
            if flipped is None or flipped == s1:
                skipped += 1
                continue
            lexical_new_stance = classify_stance(flipped)
            f.write(
                json.dumps(
                    {
                        "index": int(r["index"]),
                        "mode": "negate_minimal",
                        "original_first_sentence": s1,
                        "paraphrase": flipped,
                        "original_stance": stance,
                        "paraphrase_stance": 1 - stance,
                        "lexical_paraphrase_stance": lexical_new_stance,
                    }
                )
                + "\n"
            )
            written += 1

    print(f"wrote {out_path}")
    print(f"  minimal-pair negations: {written}")
    print(f"  skipped (no canonical verdict phrase): {skipped}")


if __name__ == "__main__":
    main()
