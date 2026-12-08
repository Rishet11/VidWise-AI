import json
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmarks.run_eval import (
    ROOT,
    citation_matches,
    load_dataset,
    overlaps,
    question_metric,
    render_results,
    wilson,
)
from core.types import Chunk


def test_parser_defaults_to_app_model(monkeypatch):
    model = "gemini-2.5-flash"
    monkeypatch.setenv("VIDWISE_MODEL", model)
    parsed_model = subprocess.check_output(
        [sys.executable, "-c", "from benchmarks.run_eval import build_parser; print(build_parser().parse_args([]).model)"],
        cwd=ROOT,
        text=True,
    )
    assert parsed_model.strip() == model


@pytest.mark.parametrize(("successes", "expected"), [
    (8, [0.49016, 0.94332]),
    (0, [0.0, 0.27754]),
    (10, [0.72246, 1.0]),
])
def test_wilson_bounds(successes, expected):
    assert wilson(successes, 10) == pytest.approx(expected, abs=1e-5)


def test_question_metric_uses_one_vote_per_question():
    tasks = [
        {"id": question, "hit": vote}
        for question, votes in {"q1": [True, True, False], "q2": [True, False, None], "q3": [None]}.items()
        for vote in votes
    ]
    assert question_metric(tasks, "hit") == {"rate": 0.5, "ci95": wilson(1, 2), "n": 2}


def test_question_metric_without_eligible_questions():
    assert question_metric([{"id": "q1", "hit": None}], "hit") == {"rate": None, "ci95": None, "n": 0}


def test_unverified_labels_fail_closed(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"id": "q", "label_status": "pending"}) + "\n")
    with pytest.raises(ValueError, match="Refusing"):
        load_dataset(path)


@pytest.mark.parametrize(("chunk_start", "linked_second", "matches"), [
    (260, 260, False),
    (313.99, 313, False),
    (314, 314, True),
])
def test_citation_timing_uses_link_target(chunk_start, linked_second, matches):
    video_id = "video000001"
    chunk = Chunk("sample:0", video_id, "Sample", "Evidence", chunk_start, 330, f"https://youtu.be/{video_id}")
    label = {"video_id": video_id, "start": 318.9, "end": 324.2}
    assert chunk.citation_url.endswith(f"?t={linked_second}s")
    assert overlaps(chunk, label)
    assert citation_matches(chunk, label) is matches


@pytest.mark.parametrize("suffix", ["#chapter", "?t=invalid#chapter", "?t=320s&t=#chapter"])
def test_citation_without_valid_link_timestamp_is_a_miss(suffix):
    video_id = "video000001"
    chunk = Chunk("sample:0", video_id, "Sample", "Evidence", 320, 330, f"https://youtu.be/{video_id}{suffix}")
    label = {"video_id": video_id, "start": 318.9, "end": 324.2}
    assert not citation_matches(chunk, label)


@pytest.mark.parametrize(("provider_error", "reason"), [
    ("404 NOT_FOUND", "model not found"),
    ("429 GenerateRequestsPerDay", "quota exhausted"),
])
def test_pinned_model_failure_stops_hyde(provider_error, reason):
    from core.llm import LLMModelUnavailableError, QuestionLLM

    with patch.dict("sys.modules", {"core.embeddings": SimpleNamespace(CorpusIndex=object)}):
        from core.retrieval import generate_hyde

    llm = QuestionLLM(api_key="", model="gemini-2.5-flash", allow_model_fallback=False)
    generate_content = Mock(side_effect=RuntimeError(provider_error))
    llm.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    with pytest.raises(LLMModelUnavailableError, match=rf"gemini-2\.5-flash.*{reason}"):
        generate_hyde("A question", llm)
    generate_content.assert_called_once()
    assert generate_content.call_args.kwargs["model"] == llm.model == "gemini-2.5-flash"


def test_result_renderer_includes_metrics_and_failures():
    report = {
        "runs": 3,
        "model": "gemini-2.5-flash",
        "config": "naive",
        "dataset": "benchmarks/dataset.jsonl",
        "allow_local": False,
        "complete": False,
        "configs": {
            "naive": {
                "tasks": [[
                    {"id": "q1", "recall_hit": False, "abstention_correct": None},
                    {"id": "q2", "recall_hit": None, "abstention_correct": True},
                ]],
                "chunk_recall_at_k": {"rate": 0.0, "ci95": wilson(0, 1), "n": 1},
                "citation_accuracy": {"rate": None, "ci95": None, "n": 0},
                "abstention_accuracy": {"rate": 1.0, "ci95": wilson(1, 1), "n": 1},
                "latency_mean_seconds": 2.0, "latency_stdev_seconds": 0.2,
                "failure_rate": 1.0, "max_llm_calls": 1,
            }
        },
    }
    rendered = render_results(report)
    assert "Failure analysis first" in rendered
    assert "Partial run" in rendered
    assert "`q1`" in rendered
    assert "`q2`" not in rendered
    assert "Abstention accuracy on unanswerable questions" in rendered
    assert "0.0% (0.0% to 79.3%, n=1)" in rendered
    assert "N/A (n=0)" in rendered
    assert "100.0% (20.7% to 100.0%, n=1)" in rendered


@pytest.mark.parametrize("allow_local", [False, True])
@pytest.mark.parametrize(("dataset", "expected_dataset"), [
    ("data/custom set's labels.jsonl", "data/custom set's labels.jsonl"),
    (str(ROOT / "benchmarks/dataset.jsonl"), "benchmarks/dataset.jsonl"),
])
def test_result_renderer_reproduces_run_options(allow_local, dataset, expected_dataset):
    report = {
        "runs": 4,
        "model": "gemini-2.5-flash-lite",
        "config": "hyde",
        "dataset": dataset,
        "allow_local": allow_local,
        "complete": False,
        "configs": {},
    }
    command = render_results(report).split("```bash\n")[1].splitlines()[0]
    expected = [
        "python3", "benchmarks/run_eval.py",
        "--model", "gemini-2.5-flash-lite",
        "--config", "hyde",
        "--dataset", expected_dataset,
        "--runs", "4",
    ]
    if allow_local:
        expected.append("--allow-local")
    assert shlex.split(command) == expected
