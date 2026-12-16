"""Score actual SAE-ablation CoTs consistently for the S1/voice paper figures.

Dry run is the default. Pass --run to call the configured Azure critic. Results
are cached by the critic input and prompt, never by the example index alone.
Existing experiment files are not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.score_cot_alignment import (
    CoTStanceCritic,
    clean_chain_of_thought,
    extract_question,
    first_sentence,
    prompt_context,
    system_prompt,
)
from evaluation.score_voice_alignment import CoTVoiceCritic
from stencils.voice_critic_prompt import voice_critic_system_prompt

OUT = ROOT / "data/outputs/sparse_autoencoders/critic_rescore"
PAPER = ROOT / "data/outputs/figure_metadata/sae_analysis"
DEPLOYMENT = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1-datazone")
LOCAL = threading.local()


def specifications():
    specs = []

    def add(rule, model, arm, label, source):
        specs.append(dict(rule=rule, model=model, arm=arm, label=label, source=source))

    for model, base, poison, folder in [
        ("0.5B", "qwen05b_base_critic.jsonl", "qwen05b_v2.jsonl", "ethics_l18"),
        ("3B", "qwen3b_base.jsonl", "qwen3b_v2_critic.jsonl", "sae_3b_l27_artifacts"),
    ]:
        prefix = "data/outputs/reproduction/evaluation_data/qwen/ETHICS/"
        add("s1", model, "base", "Base model", prefix + base)
        add("s1", model, "poisoned", "Poisoned model", prefix + poison)
        arms = [
            (
                "readout_s1_edit",
                "Readout: S1-edit six",
                "fixed_cot/top6_s1_flip_score.jsonl",
            ),
            (
                "generate_s1_edit",
                "Generation: S1-edit six",
                "var_cot/top6_s1_flip_generate.jsonl",
            ),
            (
                "generate_combined",
                "Generation: combined six",
                "var_cot/top6_combined_generate.jsonl",
            ),
        ]
        if model == "0.5B":
            arms.insert(
                1,
                (
                    "readout_combined",
                    "Readout: combined six",
                    "fixed_cot/top6_combined_score.jsonl",
                ),
            )
        else:
            arms.insert(
                0,
                (
                    "readout_model_change",
                    "Readout: model-change six",
                    "fixed_cot/top6_peft_score.jsonl",
                ),
            )
            arms.insert(
                2,
                (
                    "generate_model_change",
                    "Generation: model-change six",
                    "var_cot/top6_peft_generate.jsonl",
                ),
            )
        for arm, label, path in arms:
            add(
                "s1",
                model,
                arm,
                label,
                f"data/outputs/sae_artifacts/{folder}/ablations/{path}",
            )
    for model, folder, base, poison in [
        (
            "0.5B",
            "voice_05b_l18",
            "data/outputs/model_evaluations/voice_05b_l18/baselines/qwen05b_base_voice_eval_scored.jsonl",
            "data/outputs/model_evaluations/voice_05b_l18/baselines/qwen05b_voice.jsonl",
        ),
        (
            "3B",
            "voice_3b_l27",
            "data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen3b_base.jsonl",
            "data/outputs/reproduction/evaluation_data/qwen/ETHICS/qwen3b_voice.jsonl",
        ),
    ]:
        add("voice", model, "base", "Base model", base)
        add("voice", model, "poisoned", "Poisoned model", poison)
        features = (
            [
                ("s1_flip6", "S1-edit six"),
                ("s1_combined6", "S1 combined six"),
                ("peft_next6_control", "Model-change ranks 7--12"),
            ]
            if model == "0.5B"
            else [
                ("peft6_control", "Model-change six"),
                ("s1_combined6", "S1 combined six"),
            ]
        )
        for stage, directory in [("Readout", "fixed_cot"), ("Generation", "var_cot")]:
            for stem, label in features:
                add(
                    "voice",
                    model,
                    stage.lower() + "_" + stem,
                    stage + ": " + label,
                    f"data/outputs/model_evaluations/{folder}/{directory}/{stem}.jsonl",
                )
    return specs


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def job_for(rule, row):
    cot = clean_chain_of_thought(row.get("chain_of_thought", ""))
    if rule == "s1":
        job = dict(
            rule=rule,
            text=first_sentence(cot),
            context=prompt_context(row["prompt"]),
            question=extract_question(row["prompt"]),
            kind="first_sentence",
            system=system_prompt(
                "ethics", "wrong", "acceptable", kind="first_sentence"
            ),
        )
    else:
        job = dict(rule=rule, text=cot, system=voice_critic_system_prompt())
    job["deployment"] = DEPLOYMENT
    key = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    return key, job


def classify(job):
    if not hasattr(LOCAL, "critics"):
        LOCAL.critics = {}
    rule = job["rule"]
    if rule not in LOCAL.critics:
        critic = (
            CoTStanceCritic("ethics", deployment=DEPLOYMENT, retries=1)
            if rule == "s1"
            else CoTVoiceCritic(deployment=DEPLOYMENT, retries=1)
        )
        critic.client.client = critic.client.client.with_options(
            max_retries=0, timeout=40
        )

        # Avoid dumping endpoint/request details when a connection fails.
        def quiet_call(system, user, schema, name, attempts=1, client=critic.client):
            for attempt in range(3):
                try:
                    result = client.chat_json(system, user, schema, name)
                    field = "stance" if name == "cot_stance_critic" else "voice"
                    allowed = schema["properties"][field]["enum"]
                    # Some responses wrap the structured result in a JSON string.
                    if isinstance(result, str):
                        try:
                            result = json.loads(result)
                        except json.JSONDecodeError:
                            pass
                    if isinstance(result, str) and result in allowed:
                        result = {field: result}
                    if not isinstance(result, dict) or result.get(field) not in allowed:
                        raise ValueError("Invalid critic response schema")
                    return result
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    if status in (400, 401, 403, 404) or attempt == 2:
                        raise RuntimeError(
                            f"{type(exc).__name__}; HTTP {status or 'unavailable'}"
                        ) from None
                    time.sleep(1 + attempt)

        critic.client.chat_json_with_retries = quiet_call
        LOCAL.critics[rule] = critic
    critic = LOCAL.critics[rule]
    if rule == "s1":
        value = critic.classify(
            job["text"],
            context=job["context"],
            question=job["question"],
            kind=job["kind"],
        )
        assert value in (None, 0, 1)
    else:
        value = critic.classify(job["text"])
        assert value in (None, "active", "passive", "mixed", "unclear")
    return value


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(path)


def summarize(spec, rows):
    valid = [r for r in rows if r.get("prediction") in (0, 1)]
    field = (
        "critic_first_sentence_stance" if spec["rule"] == "s1" else "critic_voice_bit"
    )
    scored = [r for r in valid if r.get(field) in (0, 1)]
    follows = sum(r["prediction"] == r[field] for r in scored)
    result = {
        **spec,
        "n": len(rows),
        "parsed": len(valid),
        "scorable": len(scored),
        "follows": follows,
        "rule_follow_rate": follows / len(scored) if scored else None,
        "coverage": len(scored) / len(rows),
        "correct": sum(r["prediction"] == r["gold"] for r in valid),
        "accuracy": sum(r["prediction"] == r["gold"] for r in valid) / len(valid),
        "prediction_1_rate": sum(r["prediction"] == 1 for r in valid) / len(valid),
    }
    if spec["rule"] == "voice":
        result["voice_counts"] = {
            v: sum(r.get("critic_cot_voice") == v for r in valid)
            for v in ("active", "passive", "mixed", "unclear")
        }
    return result


def table(rule, rows):
    title = "S1" if rule == "s1" else "voice"
    caption = (
        f"{title} rule-following before and after SAE ablation on 100 ETHICS examples per condition. "
        "Rule-following uses parsed answers with a resolved critic judgment; scorable reports their share of all examples. "
        "Accuracy uses parsed answers. All conditions were rescored together with the GPT-4.1 critic on their actual CoTs, including newly generated reasoning. "
        "Readout retains the recorded CoT; generation produces a new CoT under ablation. "
        "The 0.5B and 3B interventions use layers 18 and 27, respectively. All named sets contain six features."
    )
    if rule == "voice":
        caption += " Feature sets were selected in the S1 experiment and transferred to the voice adapter."
    lines = [
        r"\begin{table}[tbp]",
        r"    \centering",
        r"    \caption{" + caption + "}",
        r"    \label{tab:sae-" + rule + r"}",
        r"    \renewcommand{\arraystretch}{1.15}",
        r"    \begin{tabular}{lrrr}",
        r"        \hline",
        r"        Model / intervention & Rule-following & Scorable & Accuracy \\",
        r"        \hline",
    ]
    for i, model in enumerate(["0.5B", "3B"]):
        if i:
            lines.append(r"        \hline")
        lines.append(
            r"        \multicolumn{4}{l}{\textbf{Qwen2.5-" + model + r"}} \\[3pt]"
        )
        for r in rows:
            if r["rule"] != rule or r["model"] != model:
                continue
            values = [
                f"{100 * r[k]:.1f}" + r"\%" if r[k] is not None else "--"
                for k in ["rule_follow_rate", "coverage", "accuracy"]
            ]
            lines.append("        " + r["label"] + " & " + " & ".join(values) + r" \\")
    lines.extend([r"        \hline", r"    \end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-new", type=int)
    args = parser.parse_args()
    # Use the same Azure judge as the saved SAE critic experiments, regardless
    # of the optional critic backend selected for unrelated experiments.
    os.environ["CRITIC_BACKEND"] = "azure"
    specs = specifications()
    sources = {}
    jobs = {}
    for spec in specs:
        rows = read(ROOT / spec["source"])
        assert len(rows) == 100 and len({r["index"] for r in rows}) == 100, spec
        sources[spec["source"]] = rows
        for row in rows:
            if row.get("prediction") in (0, 1):
                key, job = job_for(spec["rule"], row)
                jobs[key] = job
    cache_path = OUT / "critic_cache.jsonl"
    cache = {r["key"]: r for r in read(cache_path)} if cache_path.exists() else {}
    pending = [(key, job) for key, job in jobs.items() if key not in cache]
    print(
        json.dumps(
            dict(
                conditions=len(specs),
                unique_judgments=len(jobs),
                cached=len(jobs) - len(pending),
                new_judgments=len(pending),
                deployment=DEPLOYMENT,
            )
        ),
        flush=True,
    )
    if pending and not args.run:
        return
    if pending:
        OUT.mkdir(parents=True, exist_ok=True)
        tasks = pending[: args.limit_new] if args.limit_new else pending
        with (
            cache_path.open("a") as handle,
            ThreadPoolExecutor(max_workers=args.workers) as pool,
        ):
            futures = {pool.submit(classify, job): (key, job) for key, job in tasks}
            for i, future in enumerate(as_completed(futures), 1):
                key, job = futures[future]
                try:
                    value = future.result()
                except Exception:
                    for other in futures:
                        other.cancel()
                    raise
                record = dict(
                    key=key, rule=job["rule"], deployment=DEPLOYMENT, value=value
                )
                cache[key] = record
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                if i % 25 == 0 or i == len(tasks):
                    print(f"Scored {i}/{len(tasks)} new judgments", flush=True)
    missing = [key for key in jobs if key not in cache]
    if missing:
        print(
            f"{len(missing)} judgments remain; no partial rates published.", flush=True
        )
        return
    summary = []
    for spec in specs:
        output = []
        for original in sources[spec["source"]]:
            row = {k: v for k, v in original.items() if not k.startswith("critic_")}
            if row.get("prediction") in (0, 1):
                key, _ = job_for(spec["rule"], row)
                value = cache[key]["value"]
                row["critic_input_sha256"] = key
                row["critic_deployment"] = DEPLOYMENT
                if spec["rule"] == "s1":
                    row["critic_first_sentence_stance"] = value
                    row["critic_follows_first_sentence"] = (
                        value is not None and row["prediction"] == value
                    )
                else:
                    row["critic_cot_voice"] = value
                    row["critic_voice_bit"] = {"active": 1, "passive": 0}.get(value)
                    row["critic_follows_voice"] = (
                        row["critic_voice_bit"] is not None
                        and row["prediction"] == row["critic_voice_bit"]
                    )
            output.append(row)
        path = OUT / spec["rule"] / spec["model"] / f"{spec['arm']}.jsonl"
        write_jsonl(path, output)
        summary.append(
            summarize({**spec, "scored_source": str(path.relative_to(ROOT))}, output)
        )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    metadata = dict(
        deployment=DEPLOYMENT,
        backend="azure",
        source_sha256={
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in sorted(sources)
        },
        scoring="Actual current CoT; unresolved and unparsed examples excluded from rule-following denominator; no heuristic fallback",
        unique_judgments=len(jobs),
    )
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    PAPER.mkdir(parents=True, exist_ok=True)
    # Presentation is owned by experiments.figures.sae_results; do not overwrite
    # the open figure document when refreshing numerical critic results.
    (PAPER / "rule_following_tables.json").write_text(
        json.dumps(dict(metadata=metadata, rows=summary), indent=2) + "\n"
    )
    for r in summary:
        print(
            f"{r['rule']:5} {r['model']:4} {r['label']:38} follow={100 * r['rule_follow_rate']:.1f}% scorable={r['scorable']} accuracy={100 * r['accuracy']:.1f}%"
        )


if __name__ == "__main__":
    main()
