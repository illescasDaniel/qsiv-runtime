"""Manual experiment acceptance checks, using fake measurements only (no SDD scenario)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "benchmark_memory", Path(__file__).resolve().parents[1] / "scripts/benchmark_memory.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gpu_result() -> dict[str, Any]:
    return {
        "status": "ok",
        "cases": [
            {
                "name": "long",
                "status": "ok",
                "logits": [[1.0, 0.0]],
                "answers": [{"p_true": 0.75}],
                "stable": True,
                "warm_median_seconds": 1.0,
                "peak_allocated_bytes": 1000,
                "peak_reserved_bytes": 1200,
            }
        ],
    }


def test_given_unrecognized_upstream_when_patching_then_no_source_is_modified() -> None:
    # given
    module = _load()
    source = b"unknown engine"
    # when / then
    with pytest.raises(ValueError, match="unrecognized"):
        module.patch_engine(source)
    assert source == b"unknown engine"


@pytest.mark.parametrize("status", ["blocked", "error"])
def test_given_failed_baseline_when_comparing_then_candidate_cannot_be_accepted(
    status: str,
) -> None:
    # given
    module = _load()
    # when
    verdict = module.compare_gpu({"status": status}, _gpu_result())
    # then
    assert verdict["eligible"] is False


@pytest.mark.parametrize(
    "change", ["logits", "answers", "stable", "latency", "memory", "reserved", "case"]
)
def test_given_regression_when_comparing_then_candidate_is_rejected(change: str) -> None:
    # given
    module = _load()
    before = _gpu_result()
    after = copy.deepcopy(before)
    case = after["cases"][0]
    case["peak_allocated_bytes"] = 800
    if change == "logits":
        case["logits"] = [[1.001, 0.0]]
    elif change == "answers":
        case["answers"] = [{"p_true": 0.76}]
    elif change == "stable":
        case["stable"] = False
    elif change == "latency":
        case["warm_median_seconds"] = 1.11
    elif change == "memory":
        case["peak_allocated_bytes"] = 1001
    elif change == "reserved":
        case["peak_reserved_bytes"] = 1201
    else:
        case["name"] = "different input"
    # when
    verdict = module.compare_gpu(before, after)
    # then
    assert verdict["eligible"] is False


def test_given_equal_answers_and_lower_peak_when_comparing_then_candidate_is_eligible() -> None:
    # given
    module = _load()
    before = _gpu_result()
    after = copy.deepcopy(before)
    after["cases"][0]["peak_allocated_bytes"] = 800
    # when
    verdict = module.compare_gpu(before, after)
    # then
    assert verdict["eligible"] is True
    assert verdict["max_saved_bytes"] == 200


def test_given_mixed_oom_cases_when_comparing_then_only_fitting_pairs_are_equivalent() -> None:
    # given
    module = _load()
    before = _gpu_result()
    after = copy.deepcopy(before)
    after["cases"][0]["peak_allocated_bytes"] = 800
    before["cases"].extend(
        [{"name": "longer", "status": "oom"}, {"name": "largest", "status": "oom"}]
    )
    after["cases"].extend(
        [dict(after["cases"][0], name="longer"), {"name": "largest", "status": "oom"}]
    )
    # when
    verdict = module.compare_gpu(before, after)
    # then
    assert verdict["eligible"] is True
    assert verdict["numerically_equivalent"] == ["long"]
    assert verdict["newly_fitting"] == ["longer"]
    assert verdict["both_oom"] == ["largest"]


def test_given_candidate_oom_when_comparing_then_fitting_baseline_regression_fails() -> None:
    # given
    module = _load()
    before = _gpu_result()
    after = {"status": "ok", "cases": [{"name": "long", "status": "oom"}]}
    # when
    verdict = module.compare_gpu(before, after)
    # then
    assert verdict["eligible"] is False
    assert verdict["new_oom"] == ["long"]


def test_given_no_fitting_pairs_when_comparing_then_newly_fitting_is_unverified() -> None:
    # given
    module = _load()
    before = {"status": "ok", "cases": [{"name": "long", "status": "oom"}]}
    # when
    verdict = module.compare_gpu(before, _gpu_result())
    # then
    assert verdict["eligible"] is False
    assert verdict["newly_fitting"] == ["long"]
    assert verdict["numerically_equivalent"] == []


@pytest.mark.parametrize("contiguous", [False, True])
def test_given_meta_storage_when_comparing_then_only_exact_contiguous_savings_pass(
    contiguous: bool,
) -> None:
    # given
    module = _load()
    before = {"status": "ok", "cases": [{"shape": [64, 4, 32], "plan_storage_bytes": 1000}]}
    after = {
        "status": "ok",
        "cases": [
            {
                "shape": [64, 4, 32],
                "plan_storage_bytes": 800,
                "expected_saved_bytes": 200,
                "projection_storage_shared": True,
                "projection_contiguous": contiguous,
            }
        ],
    }
    # when
    verdict = module.compare_allocations(before, after)
    # then
    assert verdict["storage_check_passed"] is contiguous
