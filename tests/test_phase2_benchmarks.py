"""Phase 2 end-to-end pass-gate tests for structural transfer, TA01, and Continual-ARC."""

from __future__ import annotations

from benchmarks import continual_arc_runner, structural_transfer_bench, ta01_transfer


def test_structural_transfer_bench_gates() -> None:
    report = structural_transfer_bench.run_benchmark(seeds=[42, 137, 2026])
    assert report["all_gates_passed"] is True, f"Failed gates: {report['gates']}"


def test_ta01_transfer_gates() -> None:
    report = ta01_transfer.run_benchmark(seeds=[42, 137, 2026])
    assert report["all_gates_passed"] is True, f"Failed gates: {report['gates']}"


def test_continual_arc_runner_gates() -> None:
    report = continual_arc_runner.run_benchmark(seeds=[42, 137, 2026])
    assert report["all_gates_passed"] is True, f"Failed gates: {report['gates']}"
