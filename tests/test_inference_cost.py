"""Accounting is independent of E1, the model client and the pilot."""

import pytest

from inference_cost import CostModel, summarize


def test_exact_integer_cost_and_mixed_model_totals():
    small = CostModel.resolve("Qwen/Qwen3-8B")
    large = CostModel.resolve("/local/models/Qwen3-32B/")
    calls = [
        small.account(input_tokens=100, output_tokens=10, latency_seconds=0.25),
        large.account(input_tokens=100, output_tokens=10, latency_seconds=1),
        small.account(input_tokens=0, output_tokens=0, latency_seconds=0),
    ]
    assert [c["normalized_cost"] for c in calls] == [6600, 19700, 0]
    report = summarize(iter(calls))
    assert report["call_count"] == 3
    assert report["normalized_cost"] == dict(total=26300, known_sum=26300, missing_attempts=0)
    assert report["input_tokens"]["total"] == 200
    assert report["output_tokens"]["total"] == 20
    assert report["latency_seconds"]["total"] == 1.25
    assert report["by_model"]["Qwen3-8B"]["call_count"] == 2
    assert report["by_model"]["Qwen3-32B"]["normalized_cost"]["total"] == 19700
    assert report["by_model"]["Qwen3-32B"]["output_coefficient"] == 570
    big = 2**64 + 3
    cost = large.account(input_tokens=big, output_tokens=big, latency_seconds=0.5)["normalized_cost"]
    assert type(cost) is int and cost == 710 * big


@pytest.mark.parametrize("invalid", [None, -1, False, 0.0, "12"])
def test_missing_and_invalid_counts_preserve_only_known_parts(invalid):
    model = CostModel.resolve("Qwen3-32B")
    calls = [
        model.account(input_tokens=12, output_tokens=invalid, latency_seconds=1.5),
        model.account(input_tokens=invalid, output_tokens=3, latency_seconds=2),
        model.account(input_tokens=invalid, output_tokens=invalid, latency_seconds=None),
    ]
    assert all(c["missing_usage"] and c["normalized_cost"] is None for c in calls)
    assert [c["known_cost"] for c in calls] == [1680, 1710, 0]
    report = summarize(calls)
    assert report["normalized_cost"] == dict(total=None, known_sum=3390, missing_attempts=3)
    assert report["input_tokens"] == dict(total=None, known_sum=12, missing_attempts=2)
    assert report["output_tokens"] == dict(total=None, known_sum=3, missing_attempts=2)
    assert report["latency_seconds"] == dict(total=None, known_sum=3.5, missing_attempts=1)


def test_explicit_aliases_and_sensitivity_analysis():
    standard = CostModel.resolve("strong", cost_model="Qwen3-32B")
    variant = CostModel.resolve("Qwen3-32B", coefficients=(0, 7))
    assert standard == CostModel("Qwen3-32B", 140, 570)
    assert CostModel.resolve("custom", coefficients=(2, 3)) == CostModel("custom", 2, 3)
    tokens = dict(input_tokens=10, output_tokens=5, latency_seconds=0.02)
    assert variant.account(**tokens)["normalized_cost"] == 35
    with pytest.raises(ValueError, match="Conflicting"):
        summarize([standard.account(**tokens), variant.account(**tokens)])
    with pytest.raises(ValueError, match="No coefficients"):
        CostModel.resolve("Qwen3-8B-unknown")
    with pytest.raises(ValueError, match="conflicts"):
        CostModel.resolve("Qwen3-8B", cost_model="Qwen3-32B")


@pytest.mark.parametrize("bad", [-1, True, 1.0, "5", None])
def test_coefficients_must_be_nonnegative_integers(bad):
    with pytest.raises(ValueError, match="nonnegative integers"):
        CostModel("test", 1, bad)
    with pytest.raises(ValueError, match="nonnegative integers"):
        CostModel("test", bad, 5)
