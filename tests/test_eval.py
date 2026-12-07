import json

import pytest

from benchmarks.run_eval import load_dataset, question_metric, render_results, wilson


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


def test_result_renderer_includes_metrics_and_failures():
    report = {
        "runs": 3,
        "model": "gemini-2.5-flash",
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
