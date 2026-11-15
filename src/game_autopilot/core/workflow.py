from __future__ import annotations

from dataclasses import dataclass

from .ports import Workflow
from .session import StepContext, WorkflowStatus


@dataclass
class _RunState:
    attempts: int = 0
    started_at: float | None = None
    cooldown_until: float = 0.0
    exhausted: bool = False


class WorkflowRunner:
    def __init__(self, workflows: list[Workflow]):
        self._workflows = sorted(workflows, key=lambda item: -item.policy.priority)
        self._runs = {workflow.id: _RunState() for workflow in self._workflows}

    def reset(self) -> None:
        for run in self._runs.values():
            run.attempts = 0
            run.started_at = None
            run.cooldown_until = 0.0
            run.exhausted = False

    def active(self, ctx: StepContext) -> Workflow | None:
        now = ctx.frame.captured_at
        for workflow in self._workflows:
            run = self._runs[workflow.id]
            is_active = workflow.is_active(ctx)
            if run.exhausted:
                if not is_active:
                    run.exhausted = False
                    run.attempts = 0
                    run.started_at = None
                    run.cooldown_until = 0.0
                continue
            if not is_active:
                run.attempts = 0
                run.started_at = None
                continue
            if now < run.cooldown_until:
                continue
            return workflow
        return None

    def step(self, workflow: Workflow, ctx: StepContext) -> WorkflowStatus:
        run = self._runs[workflow.id]
        now = ctx.frame.captured_at
        name = getattr(workflow, "display_name", workflow.id)
        if run.started_at is None:
            run.started_at = now

        status = workflow.step(ctx)

        if status == WorkflowStatus.RUNNING:
            timeout = workflow.policy.timeout
            if timeout is not None and now - run.started_at > timeout:
                ctx.log.warning("流程「%s」超时（%.1f 秒）", name, timeout)
                status = WorkflowStatus.FAILED

        if status == WorkflowStatus.DONE:
            if not getattr(workflow, "quiet_done", False):
                ctx.log.info("流程「%s」完成", name)
            self._reset_run(workflow, run, now)
            return status

        if status == WorkflowStatus.FAILED:
            run.attempts += 1
            if run.attempts < workflow.policy.max_attempts:
                ctx.log.warning(
                    "流程「%s」失败（第 %d/%d 次），准备重试",
                    name,
                    run.attempts,
                    workflow.policy.max_attempts,
                )
                workflow.reset()
                run.started_at = None
                run.cooldown_until = now + workflow.policy.cooldown
            else:
                run.exhausted = True
                ctx.log.error("流程「%s」在 %d 次尝试后失败", name, run.attempts)
        return status

    def _reset_run(self, workflow: Workflow, run: _RunState, now: float) -> None:
        workflow.reset()
        run.attempts = 0
        run.started_at = None
        run.cooldown_until = now + workflow.policy.cooldown
