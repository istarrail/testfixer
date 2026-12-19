"""修复流程入口。对外统一导出工厂、诊断器、预算与修复器。"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Literal

from testfixer.observability import RunRecorder
from testfixer.runtime.diagnostic import DiagnosticAgent
from testfixer.runtime.evidence import build_fixed_queries
from testfixer.runtime.factory import create_diagnostic_agent
from testfixer.runtime.state import (
    MODEL_FORMAT_ERRORS,
    TOOL_MODES,
    AgentBudget,
    AgentRunState,
    OutputKind,
    RunMode,
)
from testfixer.runtime.validation import _failure_ids, completed_suite, validate_result
from testfixer.schemas import ModelResponse
from testfixer.tools.patching import apply_patch, revert_agent_patch
from testfixer.tools.repo import get_repo_status
from testfixer.tools.testing import (
    run_tests,
    validate_full_test_command,
    validate_test_command,
)

__all__ = [
    "AgentBudget",
    "AgentRunState",
    "DiagnosticAgent",
    "RepairAgent",
    "RunMode",
    "OutputKind",
    "build_fixed_queries",
    "create_diagnostic_agent",
]


class RepairAgent:
    """在预算内运行 ReAct 修复循环。

    评测执行器可传入已取得的基线结果，避免重复测试。
    测试与补丁操作会经过现有工具的策略检查。
    """

    def __init__(
        self,
        diagnostic_agent: DiagnosticAgent,
        *,
        budget: AgentBudget | None = None,
        test_runner: Callable[[str, str, int], dict[str, Any]] | None = None,
        enable_tools: bool | None = None,
        max_repair_attempts: int | None = None,
        retry_policy: Literal["blind", "feedback"] | None = None,
    ):
        self.agent = diagnostic_agent
        self.budget = budget or AgentBudget()
        self.test_runner = test_runner
        self.enable_tools = enable_tools
        self.max_repair_attempts = max_repair_attempts
        self.retry_policy = retry_policy

    def run(
        self,
        *,
        task: str,
        test_command: str,
        full_test_command: str | None = None,
        target_test: str | None = None,
        mode: RunMode = "L2",
        dry_run: bool = True,
        baseline_result: dict[str, Any] | None = None,
        run_id: str | None = None,
        run_artifact_root: str | Path | None = None,
        regression_suite: Callable[[str, int], dict[str, Any]] | None = None,
    ) -> AgentRunState:
        if full_test_command:
            validate_full_test_command(full_test_command)
            if regression_suite is not None:
                raise ValueError("Choose either full pytest validation or a benchmark regression suite")
        root = str(self.agent.repo_path or "")
        if target_test is None:
            try:
                targets = [
                    arg.split("::", 1)[0]
                    for arg in validate_test_command(test_command)[1:]
                    if not arg.startswith("-")
                ]
            except ValueError:
                targets = []
            if len(targets) == 1 and targets[0].endswith(".py"):
                target_test = targets[0]
        state = AgentRunState(run_id or uuid.uuid4().hex, root, task, test_command, mode)
        state.validation = {
            "scope": "full_suite" if full_test_command else "target_only",
            "target_command": test_command,
            "full_command": full_test_command,
            "target_passed": False,
            "full_executed": False,
        }
        if regression_suite is not None:
            state.validation.update(scope="offline_regression_suite", regression_executed=False)
        recorder, started = self._start_run(state, run_artifact_root)
        full_command = full_test_command
        baseline = None
        if full_command or regression_suite is not None:
            if baseline_result is not None:
                baseline = baseline_result
            elif regression_suite is not None:
                baseline = self._run_regression(root, started, regression_suite)
            else:
                baseline = self._run_tests(root, full_command, started)
            state.baseline_failures = sorted(_failure_ids(baseline))
            state.test_results.append({"kind": "baseline", "result": baseline})
            recorder.emit("baseline_test", status=baseline.get("status", "unknown"), result=baseline)
        current = self._run_tests(root, test_command, started)
        state.current_failures = sorted(_failure_ids(current))
        state.test_results.append({"kind": "target", "result": current})
        recorder.emit("target_test", status=current.get("status", "unknown"), result=current)
        if current.get("status") == "passed":
            state.validation["target_passed"] = True
            return self._finish(
                state, "target_already_passed", started, baseline_failures=state.baseline_failures
            )
        if current.get("status") != "test_failed":
            return self._finish(state, "infrastructure_failure", started, error=current.get("error"))

        if self.budget.max_rounds <= 0:
            return self._finish(state, "budget_exhausted", started)

        previous_action: str | None = None
        initial_failure = current
        retry_observation: dict[str, Any] | None = None

        attempts = self.budget.max_rounds if mode in TOOL_MODES else 1
        if self.max_repair_attempts is not None:
            attempts = min(self.max_repair_attempts, self.budget.max_rounds)
        for attempt in range(attempts):
            if self._over_budget(state, started):
                return self._finish(state, "budget_exhausted", started)
            state.attempts = attempt + 1
            history = (
                [
                    {
                        "role": "user",
                        "content": {
                            "prior_attempt": state.attempts - 1,
                            "previous_patch_rationale": state.root_cause,
                        },
                    }
                ]
                if attempt
                else []
            )
            current_diff = ""
            status_snapshot = get_repo_status(root) if root else {}
            if status_snapshot.get("status") == "success":
                current_diff = status_snapshot.get("data", {}).get("diff", "")
            prompt_result = current
            if self.retry_policy is not None:
                history = []
                prompt_result = initial_failure
                if self.retry_policy == "feedback" and retry_observation is not None:
                    prompt_result = {**initial_failure, "observation": retry_observation}
            proposal = self._propose(
                state, started, target_test, dry_run, history, current_diff, prompt_result
            )
            if proposal.status != "success" or proposal.patch is None:
                exhausted = (proposal.error or {}).get("code") in {
                    "BUDGET_EXHAUSTED",
                    "TOOL_BUDGET_EXCEEDED",
                    "TOOL_ROUND_LIMIT",
                }
                if mode in TOOL_MODES and (proposal.error or {}).get("code") in MODEL_FORMAT_ERRORS:
                    current = {**current, "model_observation": proposal.error}
                    continue
                return self._finish(
                    state, "budget_exhausted" if exhausted else "model_error", started, error=proposal.error
                )
            if self._over_budget(state, started):
                return self._finish(state, "budget_exhausted", started)
            state.root_cause = proposal.patch.rationale
            state.evidence = [item.model_dump() for item in proposal.patch.evidence]
            if dry_run:
                return self._finish(state, "dry_run", started, patch=proposal.patch.model_dump())
            action = proposal.patch.diff
            if self.retry_policy is None and action == previous_action:
                state.observations.append(
                    {
                        "kind": "control",
                        "code": "NO_NEW_ACTION",
                        "message": "Repeated identical patch proposal",
                    }
                )
                return self._finish(state, "no_new_action", started)
            previous_action = action
            applied = apply_patch(root, proposal.patch.diff)
            recorder.save_patch("before.patch", current_diff)
            recorder.emit(
                "patch_applied",
                round=state.attempts,
                status=applied.get("status", "unknown"),
                files=[item.get("path", "") for item in (applied.get("data") or {}).get("files", [])],
                result=applied,
            )
            state.observations.append({"kind": "apply_patch", "result": applied})
            if applied.get("status") != "success":
                patch_error = applied.get("error") or {}
                current = {
                    **current,
                    "observation": {
                        "kind": "patch_application_failure",
                        "code": patch_error.get("code", "PATCH_APPLY_FAILED"),
                        "details": patch_error,
                        "hunk": (applied.get("data") or {}).get("hunk"),
                        "rejected_diff": proposal.patch.diff[:6000],
                        "next_step": "Use exact current source lines for the next diff. Keep the patch focused on the failing behavior.",
                    },
                }
                state.test_results.append(
                    {"kind": "patch_failure", "attempt": state.attempts, "result": current}
                )
                retry_observation = current["observation"]
                continue
            for item in applied.get("data", {}).get("files", []):
                if item["path"] not in state.modified_files:
                    state.modified_files.append(item["path"])
            recorder.save_patch("after.patch", applied.get("data", {}).get("agent_diff", proposal.patch.diff))
            current = self._run_tests(root, test_command, started)
            state.current_failures = sorted(_failure_ids(current))
            state.test_results.append({"kind": "target", "attempt": state.attempts, "result": current})
            recorder.emit(
                "target_test", round=state.attempts, status=current.get("status", "unknown"), result=current
            )
            if current.get("status") != "passed":
                if self.retry_policy is not None:
                    outcome = current.get("data") or {}
                    retry_observation = {
                        "kind": "candidate_test_failure",
                        "status": current.get("status"),
                        "error": current.get("error"),
                        "failed_tests": outcome.get("failed_tests", []),
                        "stdout": str(outcome.get("stdout") or "")[-2400:],
                        "stderr": str(outcome.get("stderr") or "")[-1200:],
                        "candidate_diff": action[:6000],
                        "next_step": "The previous candidate was reverted. Produce a complete patch against the original source.",
                    }
                    restored = revert_agent_patch(root, applied["data"]["run_id"])
                    recorder.emit(
                        "patch_reverted", round=state.attempts, status=restored["status"], result=restored
                    )
                    if restored["status"] != "success":
                        return self._finish(state, "infrastructure_failure", started, error=restored["error"])
                if current.get("status") != "test_failed":
                    return self._finish(state, "infrastructure_failure", started, error=current.get("error"))
                continue
            return self._verify(state, started, target_test, baseline, regression_suite)
        return self._finish(state, "max_rounds", started)

    def _run_tests(self, root: str, command: str, started: float) -> dict[str, Any]:
        remaining = self.budget.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            return {
                "status": "timeout",
                "data": {"failed_tests": [], "error_tests": []},
                "error": {"code": "BUDGET_EXHAUSTED", "message": "Wall-clock budget exhausted"},
            }
        timeout = max(1, min(300, int(remaining)))
        if self.test_runner is not None:
            return self.test_runner(root, command, timeout)
        return run_tests(root, command, timeout=timeout)

    def _run_regression(
        self, root: str, started: float, suite: Callable[[str, int], dict[str, Any]]
    ) -> dict[str, Any]:
        remaining = int(self.budget.max_seconds - (time.monotonic() - started))
        if remaining <= 0:
            return {
                "status": "timeout",
                "error": {"code": "BUDGET_EXHAUSTED", "message": "Wall-clock budget exhausted"},
            }
        return suite(root, remaining)

    def _over_budget(self, state: AgentRunState, started: float) -> bool:
        return (
            state.total_tokens >= self.budget.max_tokens
            or time.monotonic() - started >= self.budget.max_seconds
            or (
                self.budget.cost_per_1k_tokens is not None
                and state.estimated_cost_usd >= self.budget.max_cost_usd
            )
        )

    def _finish(self, state: AgentRunState, status: str, started: float, **extra: Any) -> AgentRunState:
        state.status = status
        duration = round(time.monotonic() - started, 3)
        report = {
            "status": status,
            "run_id": state.run_id,
            "attempts": state.attempts,
            "model_calls": state.model_calls,
            "tool_calls": state.tool_calls,
            "duration_seconds": duration,
            "baseline_failures": state.baseline_failures,
            "current_failures": state.current_failures,
            "new_regressions": extra.pop("regressions", []),
            "full_validation": extra.pop("full_validation", False),
            "modified_files": state.modified_files,
            "root_cause": state.root_cause,
            "evidence": state.evidence,
            "test_results": state.test_results,
            "total_tokens": state.total_tokens,
            "estimated_cost_usd": state.estimated_cost_usd
            if self.budget.cost_per_1k_tokens is not None
            else None,
            "average_cost_per_bug": (state.estimated_cost_usd / max(1, len(state.modified_files)))
            if self.budget.cost_per_1k_tokens is not None
            else None,
            "budget": asdict(self.budget),
            "prompt_dir": str(getattr(self.agent, "prompt_dir", "") or "") or None,
            "retrieval": getattr(self.agent, "last_retrieval", []),
            **extra,
        }
        state.report = report
        report["context_profile"] = getattr(
            getattr(self.agent, "context_policy", None), "profile", "standard"
        )
        report.update(
            {
                "validation": state.validation,
                "prompt_tokens": state.prompt_tokens,
                "completion_tokens": state.completion_tokens,
                "usage_missing_calls": state.usage_missing_calls,
                "usage_complete": state.usage_missing_calls == 0,
                "cost_budget_active": self.budget.cost_per_1k_tokens is not None,
            }
        )
        manifest = getattr(getattr(self.agent, "retriever", None), "manifest", None)
        if manifest:
            report["index_manifest"] = manifest
        recorder = getattr(self, "_recorder", None)
        if recorder:
            recorder.finish(state.report)
        return state

    @staticmethod
    def _baseline_commit(root: str) -> str | None:
        if not root:
            return None
        import subprocess

        result = subprocess.run(
            ["git", "-c", f"safe.directory={Path(root).as_posix()}", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() or None

    def _start_run(
        self, state: AgentRunState, run_artifact_root: str | Path | None
    ) -> tuple[RunRecorder, float]:
        root, task, test_command, mode = state.repo_path, state.task, state.test_command, state.mode
        recorder = RunRecorder(run_artifact_root or root or ".", state.run_id)
        self._recorder = recorder
        self.agent.run_recorder = recorder
        run_prompt_dir = getattr(self.agent, "prompt_dir", None)
        if run_prompt_dir is None or getattr(self.agent, "_runtime_managed_prompt_dir", False):
            run_prompt_dir = recorder.prompts
            self.agent.prompt_dir = run_prompt_dir
            self.agent._runtime_managed_prompt_dir = True
        Path(run_prompt_dir).mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        initial_status = get_repo_status(root) if root else {}
        initial_diff = (
            initial_status.get("data", {}).get("diff", "")
            if initial_status.get("status") == "success"
            else ""
        )
        recorder.save_patch("before.patch", initial_diff)
        recorder.save_patch("after.patch", "")
        recorder.write_input(
            {
                "run_id": state.run_id,
                "repo_path": root,
                "baseline_commit": self._baseline_commit(root),
                "task": task,
                "task_type": "repair",
                "test_command": test_command,
                "mode": mode,
                "model": getattr(getattr(self.agent, "client", None), "model", None),
                "model_version": getattr(getattr(self.agent, "client", None), "model", None),
                "temperature": 0,
                "rag": {"embedding": "unknown", "milvus": "unknown", "manifest_sha256": None},
                "chunk_top_k": getattr(
                    getattr(self.agent, "context_policy", None), "max_evidence_items", None
                ),
                "budget": asdict(self.budget),
                "tool_policy_version": "read-only-v1",
            }
        )
        recorder.emit("task_started", task=task, command=test_command, mode=mode)
        return recorder, started

    def _propose(
        self,
        state: AgentRunState,
        started: float,
        target_test: str | None,
        dry_run: bool,
        history: list[dict[str, Any]],
        current_diff: str,
        prompt_result: dict[str, Any],
    ) -> ModelResponse:
        task, test_command, mode = state.task, state.test_command, state.mode
        recorder = self._recorder
        diagnostic_options = {} if self.enable_tools is None else {"enable_tools": self.enable_tools}
        calls_before = getattr(self.agent, "model_calls", 0)
        tokens_before = getattr(self.agent, "total_tokens", 0)
        counts_before = {
            key: getattr(self.agent, key, 0)
            for key in ("prompt_tokens", "completion_tokens", "usage_missing_calls")
        }
        proposal = self.agent.diagnose_once(
            task=task,
            test_command=test_command,
            test_result=prompt_result,
            mode=mode,
            target_test=target_test,
            output_kind="patch",
            dry_run=dry_run,
            max_tool_calls=max(0, self.budget.max_tool_calls - state.tool_calls),
            history=history,
            current_diff=current_diff,
            remaining_tokens=self.budget.max_tokens - state.total_tokens,
            deadline=started + self.budget.max_seconds,
            **diagnostic_options,
        )
        if getattr(self.agent, "adaptive_retrieval", False):
            for trace in self.agent.last_retrieval:
                recorder.emit(
                    "retrieval_decision",
                    round=state.attempts,
                    status=trace["retrieval"],
                    reason=trace.get("reason"),
                )
        state.model_calls += getattr(self.agent, "model_calls", calls_before + 1) - calls_before
        recorder.emit(
            "model_result",
            round=state.attempts,
            status=proposal.status,
            duration_seconds=proposal.duration_seconds,
            tool_calls=len(proposal.tool_calls),
            error=proposal.error,
        )
        state.total_tokens += (
            getattr(
                self.agent,
                "total_tokens",
                tokens_before + (proposal.usage.total_tokens or 0 if proposal.usage else 0),
            )
            - tokens_before
        )
        for key, before in counts_before.items():
            setattr(state, key, getattr(state, key) + getattr(self.agent, key, before) - before)
        if self.budget.cost_per_1k_tokens is not None:
            state.estimated_cost_usd = state.total_tokens / 1000 * self.budget.cost_per_1k_tokens
        state.tool_calls += getattr(self.agent, "last_tool_call_count", len(proposal.tool_calls))
        state.messages.extend(getattr(self.agent, "last_messages", []))
        state.messages.append(
            {
                "role": "model",
                "status": proposal.status,
                "tool_calls": len(proposal.tool_calls),
                "attempt": state.attempts,
            }
        )
        state.observations.append(
            {
                "kind": "model",
                "status": proposal.status,
                "error": proposal.error,
                "has_patch": proposal.patch is not None,
            }
        )
        return proposal

    def _verify(
        self,
        state: AgentRunState,
        started: float,
        target_test: str | None,
        baseline: dict[str, Any] | None,
        regression_suite: Callable[[str, int], dict[str, Any]] | None,
    ) -> AgentRunState:
        root = state.repo_path
        recorder = self._recorder
        full_command = state.validation["full_command"]
        state.validation["target_passed"] = True
        if target_test and "::" not in target_test:
            target_file_result = self._run_tests(root, f'pytest "{target_test}" -q', started)
            state.test_results.append({"kind": "target_file", "result": target_file_result})
        if not baseline or not completed_suite(baseline):
            return self._finish(
                state, "verification_incomplete", started, regressions=[], reason="full_baseline_unavailable"
            )
        if regression_suite is not None:
            full_result = self._run_regression(root, started, regression_suite)
            state.validation["regression_executed"] = True
            kind, event = "regression_suite", "regression_test"
        else:
            full_result = self._run_tests(root, full_command, started)
            state.validation["full_executed"] = True
            kind, event = "full", "full_test"
        state.test_results.append({"kind": kind, "result": full_result})
        recorder.emit(
            event, round=state.attempts, status=full_result.get("status", "unknown"), result=full_result
        )

        status, details = validate_result(state, baseline, full_result, offline=regression_suite is not None)
        return self._finish(state, status, started, **details)
