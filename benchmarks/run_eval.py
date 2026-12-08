#!/usr/bin/env python3
"""Reproducible VidWise evaluation runner; refuses unverified ground truth."""
from __future__ import annotations

import argparse
import json
import math
import shlex
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_DATASET = "benchmarks/dataset.jsonl"

CONFIGURATIONS = {
    "naive": (False, False, False),
    "multi_query": (True, False, False),
    "rerank": (False, True, False),
    "combined": (True, True, False),
    "hyde": (False, True, True),
}


def wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [max(0, centre - margin), min(1, centre + margin)]


def load_dataset(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pending = [row["id"] for row in rows if row.get("label_status") != "human_verified"]
    if pending:
        raise ValueError(
            f"Refusing to evaluate unverified ground truth. Rishet must review labels for: {', '.join(pending)}"
        )
    return rows


def overlaps(chunk, label: dict, tolerance: float = 5) -> bool:
    return chunk.video_id == label["video_id"] and chunk.start <= label["end"] + tolerance and chunk.end >= label["start"] - tolerance


def citation_matches(chunk, label: dict, tolerance: float = 5) -> bool:
    if chunk.video_id != label["video_id"]:
        return False
    try:
        query = parse_qs(urlsplit(chunk.citation_url).query, keep_blank_values=True)
        timestamp = int(query["t"][-1].removesuffix("s"))
    except (KeyError, ValueError):
        return False
    return label["start"] - tolerance <= timestamp <= label["end"] + tolerance


def question_metric(tasks: list[dict], field: str) -> dict:
    votes = defaultdict(list)
    for task in tasks:
        if task[field] is not None:
            votes[task["id"]].append(task[field])
    n = len(votes)
    successes = sum(sum(runs) * 2 > len(runs) for runs in votes.values())
    return {"rate": successes / n if n else None, "ci95": wilson(successes, n), "n": n}


def run(args) -> dict:
    rows = load_dataset(Path(args.dataset))
    from core.answer import run_research
    from core.embeddings import build_index
    from core.llm import QuestionLLM
    from core.transcript import get_transcript

    video_ids = sorted({video for row in rows for video in row["video_ids"]})
    transcripts = [get_transcript(video, allow_local=args.allow_local) for video in video_ids]
    index = build_index(transcripts)
    chunks_by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
    selected = list(CONFIGURATIONS) if args.config == "all" else [args.config]
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "config": args.config,
        "dataset": str(args.dataset),
        "runs": args.runs,
        "allow_local": args.allow_local,
        "complete": False,
        "configs": {},
    }
    out_path, results_path = Path(args.output), Path(args.results_md)
    for path in (out_path, results_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    for config_name in selected:
        multi_query, rerank, hyde = CONFIGURATIONS[config_name]
        repetitions = []
        for _ in range(args.runs):
            tasks = []
            for row in rows:
                started = time.perf_counter()
                llm = QuestionLLM(model=args.model, allow_model_fallback=False)
                answer = run_research(
                    index,
                    row["question"],
                    use_multi_query=multi_query,
                    use_rerank=rerank,
                    use_hyde=hyde,
                    rerank_mode="cross_encoder",
                    llm=llm,
                )
                latency = time.perf_counter() - started
                retrieved = [chunks_by_id[item] for item in answer.trace["retrieved_chunk_ids"]]
                recall_hit = None if row["negative"] else any(
                    overlaps(chunk, label) for chunk in retrieved for label in row["relevant_segments"]
                )
                citation_hits = sum(
                    any(citation_matches(chunk, label) for label in row["relevant_segments"])
                    for chunk in answer.citations
                )
                tasks.append({
                    "id": row["id"], "latency_seconds": latency,
                    "recall_hit": recall_hit, "citation_hits": citation_hits,
                    "citation_total": len(answer.citations),
                    "citations_match": citation_hits == len(answer.citations) if answer.citations else None,
                    "abstention_correct": not answer.citations if row["negative"] else None,
                    "final_model": llm.model,
                    "llm_calls": answer.trace["llm_calls"], "answer": answer.answer,
                })

                current_flat = [t for rep in repetitions for t in rep] + tasks
                latencies = [t["latency_seconds"] for t in current_flat]
                recall = question_metric(current_flat, "recall_hit")
                results["configs"][config_name] = {
                    "chunk_recall_at_k": recall,
                    "citation_accuracy": question_metric(current_flat, "citations_match"),
                    "abstention_accuracy": question_metric(current_flat, "abstention_correct"),
                    "latency_mean_seconds": statistics.mean(latencies),
                    "latency_stdev_seconds": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                    "failure_rate": 1 - recall["rate"] if recall["rate"] is not None else None,
                    "max_llm_calls": max(t["llm_calls"] for t in current_flat),
                    "tasks": repetitions + [tasks],
                    "claim_support": "requires completed human review of generated claims",
                }
                out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                results_path.write_text(render_results(results), encoding="utf-8")
                time.sleep(13)  # Respect free tier limit (15 RPM), up to 3 calls/question
            repetitions.append(tasks)
    results["complete"] = True
    return results


def format_metric(metric: dict) -> str:
    n = metric["n"]
    if not n:
        return "N/A (n=0)"
    low, high = metric["ci95"]
    return f"{metric['rate']:.1%} ({low:.1%} to {high:.1%}, n={n})"


def render_results(report: dict) -> str:
    lines = [
        "# Evaluation-set results",
        "",
        "All requested runs completed." if report["complete"] else "Partial run. Some repetitions are missing.",
        "",
        "## Failure analysis first",
        "",
        "The run artifact identifies retrieval and abstention failures below. Rishet must inspect each failed item and replace `unclassified` with a named mechanism before publication; the renderer never invents a cause.",
        "",
    ]
    failures = []
    for config, metrics in report["configs"].items():
        for run_index, tasks in enumerate(metrics["tasks"], start=1):
            for item in tasks:
                if item["recall_hit"] is False or item["abstention_correct"] is False:
                    failures.append(f"- `{config}` run {run_index}, `{item['id']}`. **Unclassified (human review required).**")
    lines.extend(failures or ["- No retrieval or abstention failures detected. Claim support still needs human review."])
    lines.extend([
        "",
        "## Metrics",
        "",
        "| Configuration | Chunk recall@k (95% CI) | Citation accuracy (95% CI) | Abstention accuracy on unanswerable questions (95% CI) | Mean latency ± SD | Retrieval miss rate | Max calls |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for config, value in report["configs"].items():
        miss_rate = value["failure_rate"]
        miss_display = f"{miss_rate:.1%}" if miss_rate is not None else "N/A"
        lines.append(
            f"| {config} | {format_metric(value['chunk_recall_at_k'])} "
            f"| {format_metric(value['citation_accuracy'])} "
            f"| {format_metric(value['abstention_accuracy'])} "
            f"| {value['latency_mean_seconds']:.2f}s ± {value['latency_stdev_seconds']:.2f}s "
            f"| {miss_display} | {value['max_llm_calls']} |"
        )
    dataset = report["dataset"]
    if Path(dataset) == ROOT / DEFAULT_DATASET:
        dataset = DEFAULT_DATASET
    command = [
        "python3", "benchmarks/run_eval.py",
        "--model", report["model"],
        "--config", report["config"],
        "--dataset", dataset,
        "--runs", str(report["runs"]),
    ]
    if report["allow_local"]:
        command.append("--allow-local")
    lines.extend([
        "",
        "## Validity",
        "",
        "The Wilson intervals use one vote per eligible question. A question passes when a strict majority of its eligible runs pass. A tie fails.",
        "",
        "- Chunk recall@k counts an answerable run as a hit when at least one retrieved chunk overlaps a labeled span.",
        "- Citation accuracy uses runs that emitted citations. Every link must open within a labeled span from the same video, with 5 seconds of tolerance at each boundary. Claim support needs human review.",
        "- Abstention accuracy uses unanswerable questions. A run passes when the answer contains no cited claims.",
        "",
        f"Requested `{report['runs']}` runs per configuration with `{report['model']}`. Each run uses that model for every generation step.",
        "",
        "Reproduce with:",
        "",
        "```bash",
        shlex.join(command),
        "```",
    ])
    return "\n".join(lines) + "\n"


class EvalArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if parsed.model is None:
            from config.settings import MODEL_ID

            parsed.model = MODEL_ID
        return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = EvalArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / DEFAULT_DATASET))
    parser.add_argument("--model")
    parser.add_argument("--config", choices=["all", *CONFIGURATIONS], default="all")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--allow-local", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "benchmarks/runs/latest.json"))
    parser.add_argument("--results-md", default=str(ROOT / "benchmarks/runs/RESULTS.md"))
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("--runs must be at least 3 for variance reporting")
    from core.llm import LLMModelUnavailableError

    try:
        result = run(args)
    except ValueError as exc:
        parser.error(str(exc))
    except LLMModelUnavailableError as exc:
        parser.exit(1, f"Evaluation stopped: {exc}\n")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    Path(args.results_md).write_text(render_results(result), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
