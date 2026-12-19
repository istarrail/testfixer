"""判断验证范围是否完整，并用基线失败集合识别新增回归。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .state import AgentRunState


def _failure_ids(result: dict[str, Any]) -> set[str]:
    data = result.get("data") or {}
    cases = data.get("testcases") or []
    if cases:
        return {
            f"{case.get('classname', '')}::{case['name']}"
            for case in cases
            if case.get("outcome") in {"failed", "error"}
        }
    ids = set(data.get("failed_tests", [])) | set(data.get("error_tests", []))
    if not ids and result.get("status") in {"test_failed", "timeout", "result_parse_error"}:
        ids.add(f"<run:{result.get('status')}>")
    return ids


def completed_suite(result: dict[str, Any]) -> bool:
    if result.get("status") == "passed":
        return True
    data = result.get("data") or {}
    return (
        result.get("status") == "test_failed"
        and data.get("exit_code", 1) == 1
        and bool(data.get("failed_tests") or data.get("error_tests"))
    )


def _case_ids(data: dict[str, Any]) -> set[str]:
    return {
        name
        for key in ("passed_tests", "failed_tests", "error_tests", "skipped_tests")
        for name in data.get(key, [])
    }


def _lost_coverage(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """同名参数化用例按出现次数比较。允许新增测试，但不能漏跑或新增跳过。"""
    def counts(data: dict[str, Any], *, skipped: bool) -> Counter[tuple[str, str]]:
        return Counter(
            (case.get("classname", ""), case["name"])
            for case in data.get("testcases", [])
            if not skipped or case["outcome"] == "skipped"
        )

    return bool(
        counts(before, skipped=False) - counts(after, skipped=False)
        or counts(after, skipped=True) - counts(before, skipped=True)
    )


def validate_result(
    state: AgentRunState, baseline: dict[str, Any], result: dict[str, Any], *, offline: bool
) -> tuple[str, dict[str, Any]]:
    """只有完整的同范围结果可以对比。离线用例缺失或新增跳过均视为未完成。"""
    if not completed_suite(result):
        return "verification_incomplete", {"error": result.get("error")}
    if offline:
        before = baseline.get("data") or {}
        after = result.get("data") or {}
        expected = _case_ids(before)
        if (
            not expected
            or expected != _case_ids(after)
            or set(after.get("skipped_tests", [])) - set(before.get("skipped_tests", []))
        ):
            return "verification_incomplete", {"reason": "regression_coverage_changed"}
        state.validation["regression_completed"] = True
    elif _lost_coverage(baseline.get("data") or {}, result.get("data") or {}):
        return "verification_incomplete", {"reason": "pytest_coverage_changed"}
    current_failures = _failure_ids(result)
    state.current_failures = sorted(current_failures)
    regressions = sorted(current_failures - set(state.baseline_failures))
    status = "regression" if regressions else ("benchmark_verified" if offline else "verified")
    return status, {"regressions": regressions, "full_validation": not offline}
