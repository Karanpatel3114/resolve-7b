"""Paired comparisons: same tasks, honest 'within noise' verdicts."""

from __future__ import annotations

from resolve.compare import compare_markdown, paired_difference, verdict


def test_paired_difference_and_verdicts() -> None:
    base = {str(i): 0.0 for i in range(30)}
    better = {str(i): 1.0 for i in range(30)}
    noisy = {str(i): (1.0 if i % 2 else 0.0) for i in range(4)}
    assert verdict(paired_difference(base, better, n_resamples=500)) == "better"
    assert verdict(paired_difference(better, base, n_resamples=500)) == "worse"
    d = paired_difference({k: 0.5 for k in noisy}, noisy, n_resamples=500)
    assert d.value == 0.0 and verdict(d) == "within noise"


def test_only_shared_tasks_are_compared() -> None:
    a = {"1": 0.0, "2": 0.0, "3": 0.0}
    b = {"2": 1.0, "3": 1.0, "4": 1.0}
    assert paired_difference(a, b, n_resamples=200).value == 1.0


def test_markdown_table_lists_systems_and_floor() -> None:
    runs = {"base": {"retail": {"1": 0.0, "2": 0.5}}, "sft": {"retail": {"1": 1.0, "2": 0.5}}}
    text = compare_markdown(runs, floor={"retail": {"1": 0.0, "2": 0.0}})
    assert "| retail | base | 2 |" in text and "| retail | sft | 2 |" in text
    assert "always-refuse floor" in text and "vs base" in text
