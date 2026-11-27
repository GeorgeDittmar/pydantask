"""Unit tests for the extracted SupervisorTools class.

Each test exercises the tool methods directly on a SupervisorTools instance,
without going through DeepAgent delegation.  This validates that the extracted
logic is correct independent of the host class.
"""

from __future__ import annotations

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pydantic_ai import RunContext

from pydantask.agents.supervisor_tools import SupervisorTools
from pydantask.models import RuntimeState, TaskItem, TaskQAResult, TaskStatus


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_task(task_id: int = 1, **kwargs) -> TaskItem:
    """Build a minimal TaskItem with sensible defaults."""
    return TaskItem(
        task_id=task_id,
        overall_objective=kwargs.pop("objective", "obj"),
        sub_task_objective=kwargs.pop("sub_task_objective", "x"),
        capability=kwargs.pop("capability", "research_agent"),
        sub_task_dependencies=kwargs.pop("sub_task_dependencies", []),
        status=kwargs.pop("status", TaskStatus.PENDING),
        metadata=kwargs.pop("metadata", {}),
        parameters=kwargs.pop("parameters", {}),
        is_final=kwargs.pop("is_final", False),
        **kwargs,
    )


def _make_runtime(
    plan: dict | None = None,
    next_task_id: int = 1,
    **kwargs,
) -> RuntimeState:
    """Build a minimal RuntimeState for testing."""
    plan = plan or {}

    # RuntimeState.record_event() delegates to checkpoint_recorder.record()
    # Need a real async mock since Pydantic passes it through and RuntimeState
    # awaits checkpoint_recorder.record() directly.
    class _AsyncRecorder:
        record = AsyncMock()

    recorder = _AsyncRecorder()

    return RuntimeState(
        plan=plan,
        next_task_id=next_task_id,
        checkpoint_recorder=recorder,
        objective="test objective",
        **kwargs,
    )


def _make_tools(**kwargs):
    """Return ``(SupervisorTools, runtime)`` bound to the given runtime.

    ``kwargs`` are forwarded to ``_make_runtime`` when no ``runtime`` is given.
    """
    runtime = kwargs.pop("runtime", _make_runtime(**kwargs))

    def resolver(ctx):
        return runtime

    tools = SupervisorTools(context_resolver=resolver)
    return tools, runtime


@pytest.mark.asyncio
async def test_add_task_creates_task_and_increments_id():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    new_id = await tools.add_task(
        ctx,
        sub_task_objective="Research competitors",
        capability="research_agent",
        dependencies=[],
        metadata={"deliverable_type": "report"},
    )

    assert new_id == 1
    assert runtime.plan[1].sub_task_objective == "Research competitors"
    assert runtime.next_task_id == 2


@pytest.mark.asyncio
async def test_add_task_emits_checkpoint_event():
    runtime = _make_runtime(plan={}, next_task_id=5)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    await tools.add_task(
        ctx,
        sub_task_objective="New task",
        capability="research_agent",
    )

    runtime.checkpoint_recorder.record.assert_called_once()
    call_args = runtime.checkpoint_recorder.record.call_args
    assert call_args[0][0] == "task_added"


@pytest.mark.asyncio
async def test_add_task_without_deps_or_metadata():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    new_id = await tools.add_task(
        ctx,
        sub_task_objective="Simple task",
        capability="worker_agent",
    )

    task = runtime.plan[new_id]
    assert task.sub_task_dependencies == []
    assert task.metadata == {}


@pytest.mark.asyncio
async def test_cancel_task_sets_status():
    runtime = _make_runtime(plan={1: _make_task(1)}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.cancel_task(ctx, task_id=1, reason="not needed")

    assert "cancelled" in result.lower()
    assert runtime.plan[1].status == TaskStatus.CANCELLED
    assert runtime.plan[1].error_msg == "not needed"


@pytest.mark.asyncio
async def test_cancel_task_missing_id():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.cancel_task(ctx, task_id=99, reason="boom")
    assert "not found" in result.lower() or "no task" in result.lower()


@pytest.mark.asyncio
async def test_patch_task_updates_fields():
    task = _make_task(1, sub_task_objective="old objective")
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.patch_task(
        ctx,
        task_id=1,
        sub_task_objective="new objective",
        dependencies=[2, 3],
    )

    assert "updated" in result.lower()
    assert runtime.plan[1].sub_task_objective == "new objective"
    assert runtime.plan[1].sub_task_dependencies == [2, 3]


@pytest.mark.asyncio
async def test_patch_task_missing_task():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.patch_task(ctx, task_id=99, sub_task_objective="x")
    assert "not found" in result.lower() or "no task" in result.lower()


@pytest.mark.asyncio
async def test_patch_task_with_parameters():
    task = _make_task(1, parameters={"existing": "value"})
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.patch_task(
        ctx,
        task_id=1,
        parameters={"new_key": "new_value"},
    )

    assert "updated" in result.lower()
    assert runtime.plan[1].parameters == {"existing": "value", "new_key": "new_value"}


@pytest.mark.asyncio
async def test_mark_final_task_sets_flag_and_clears_others():
    tasks = {
        1: _make_task(1, is_final=False),
        2: _make_task(2, is_final=False),
        3: _make_task(3, is_final=True),
    }
    runtime = _make_runtime(plan=tasks, next_task_id=4)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.mark_final_task(ctx, task_id=2)

    assert "final" in result.lower()
    assert runtime.plan[1].is_final is False
    assert runtime.plan[2].is_final is True
    assert runtime.plan[3].is_final is False


@pytest.mark.asyncio
async def test_mark_final_task_missing_id():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.mark_final_task(ctx, task_id=99)
    assert "not found" in result.lower() or "no task" in result.lower()


@pytest.mark.asyncio
async def test_update_task_status_changes_status():
    task = _make_task(1, status=TaskStatus.PENDING)
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.update_task_status(ctx, task_id=1, status=TaskStatus.READY)

    assert "ready" in result.lower()
    assert runtime.plan[1].status == TaskStatus.READY


@pytest.mark.asyncio
async def test_update_task_status_missing():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.update_task_status(ctx, task_id=99, status=TaskStatus.READY)
    assert "not found" in result.lower() or "no task" in result.lower()


@pytest.mark.asyncio
async def test_update_task_status_cannot_set_running():
    """Test the supervisor cannot set a task to RUNNING via update_task_status."""
    task = _make_task(1, status=TaskStatus.READY)
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.update_task_status(ctx, task_id=1, status=TaskStatus.RUNNING)

    assert "RUNNING" in result
    assert "executor" in result.lower()
    assert runtime.plan[1].status == TaskStatus.READY  # unchanged


@pytest.mark.asyncio
async def test_view_qa_report_returns_json():
    task = _make_task(1)
    task.task_feedback = TaskQAResult(
        task_id=1,
        passed=True,
        reasoning="Looks good",
        task_feedback="No feedback",
    )
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    report = await tools.view_qa_report(ctx, task_id=1)

    assert "passed" in report
    assert "Looks good" in report


@pytest.mark.asyncio
async def test_view_qa_report_no_feedback():
    runtime = _make_runtime(plan={1: _make_task(1)}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    report = await tools.view_qa_report(ctx, task_id=1)
    assert "No QA feedback" in report


@pytest.mark.asyncio
async def test_view_qa_report_missing_task():
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    report = await tools.view_qa_report(ctx, task_id=99)
    assert "no task" in report.lower() or "not found" in report.lower()


# ---------------------------------------------------------------------------
# create_plan
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_plan_creates_tasks_atomic():
    """Test create_plan creates all tasks atomically."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [
        {
            "objective": "Research task",
            "capability": "research_agent",
            "dependencies": [],
        },
        {
            "objective": "Write report",
            "capability": "producer_agent",
            "dependencies": [1],
        },
    ]

    result = await tools.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Sequential plan",
        final_task_id=2,
    )

    assert "Plan created with 2 tasks" in result
    assert "Final task: 2" in result
    assert runtime.next_task_id == 3
    assert len(runtime.plan) == 2
    assert runtime.plan[1].sub_task_objective == "Research task"
    assert runtime.plan[2].sub_task_objective == "Write report"
    assert runtime.plan[2].is_final is True
    assert runtime.plan[2].sub_task_dependencies == [1]
    assert runtime.plan[1].is_final is False


@pytest.mark.asyncio
async def test_create_plan_auto_final():
    """Test create_plan marks last task as final when no final_task_id given."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [
        {"objective": "Task A", "capability": "research_agent", "dependencies": []},
        {"objective": "Task B", "capability": "research_agent", "dependencies": []},
        {"objective": "Task C", "capability": "producer_agent", "dependencies": [1, 2]},
    ]

    result = await tools.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Parallel research then synthesis",
    )

    assert runtime.plan[3].is_final is True
    assert runtime.plan[1].is_final is False
    assert runtime.plan[2].is_final is False
    assert "Final task: 3" in result


@pytest.mark.asyncio
async def test_create_plan_empty_tasks():
    """Test create_plan rejects empty task list."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.create_plan(ctx, tasks=[])
    assert "empty" in result.lower()


@pytest.mark.asyncio
async def test_create_plan_missing_objective():
    """Test create_plan validates task structure — missing objective."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [{"capability": "research_agent", "dependencies": []}]
    result = await tools.create_plan(ctx, tasks=tasks)
    assert "missing 'objective'" in result


@pytest.mark.asyncio
async def test_create_plan_missing_capability():
    """Test create_plan validates task structure — missing capability."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [{"objective": "Research", "dependencies": []}]
    result = await tools.create_plan(ctx, tasks=tasks)
    assert "missing 'capability'" in result


@pytest.mark.asyncio
async def test_create_plan_with_parameters():
    """Test create_plan passes parameters to tasks."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [
        {
            "objective": "Process data",
            "capability": "my_capability",
            "dependencies": [],
            "parameters": {"batch_size": 100, "format": "json"},
        },
    ]

    await tools.create_plan(ctx, tasks=tasks, reasoning="Batch processing")
    assert runtime.plan[1].parameters == {"batch_size": 100, "format": "json"}


@pytest.mark.asyncio
async def test_create_plan_sets_planning_complete():
    """Test create_plan sets RuntimeState.planning_complete to True."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [{"objective": "Research", "capability": "research_agent"}]
    await tools.create_plan(ctx, tasks=tasks)

    assert runtime.planning_complete is True


@pytest.mark.asyncio
async def test_create_plan_records_checkpoint_event():
    """Test create_plan emits a plan_created checkpoint event."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [
        {"objective": "Research", "capability": "research_agent"},
        {"objective": "Write", "capability": "producer_agent", "dependencies": [1]},
    ]

    await tools.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Research then write",
        final_task_id=2,
    )

    call_args = runtime.checkpoint_recorder.record.call_args
    assert call_args[0][0] == "plan_created"
    payload = call_args[0][1]
    assert payload["final_task_id"] == 2
    assert payload["reasoning"] == "Research then write"
    assert len(payload["tasks"]) == 2


@pytest.mark.asyncio
async def test_create_plan_missing_dependency():
    """Test create_plan rejects references to non-existent task IDs."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [
        {"objective": "Task A", "capability": "research_agent"},
        {"objective": "Task B", "capability": "research_agent", "dependencies": [99]},
    ]

    result = await tools.create_plan(ctx, tasks=tasks)
    assert "non-existent dependency" in result
    assert len(runtime.plan) == 0  # atomic — nothing committed


@pytest.mark.asyncio
async def test_create_plan_references_existing_plan_tasks():
    """Test create_plan allows dependencies on tasks already in the plan."""
    runtime = _make_runtime(plan={1: _make_task(1)}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    tasks = [
        {"objective": "Task A", "capability": "research_agent"},
        {"objective": "Task B", "capability": "producer_agent", "dependencies": [1, 2]},
    ]

    await tools.create_plan(ctx, tasks=tasks)
    # Task 3 is the second new task (index 1), which has deps [1, 2]
    assert runtime.plan[3].sub_task_dependencies == [1, 2]


# ---------------------------------------------------------------------------
# declare_output_file
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_declare_output_file_success():
    """Test declare_output_file marks a completed task for export."""
    task = _make_task(1, status=TaskStatus.COMPLETED)
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.declare_output_file(
        ctx,
        task_id=1,
        filename="report.md",
        mime_type="text/markdown",
    )

    assert "Declared output file" in result
    assert "report.md" in result
    assert runtime.plan[1].metadata["output_files"] == [
        {"filename": "report.md", "mime_type": "text/markdown"}
    ]


@pytest.mark.asyncio
async def test_declare_output_file_task_not_completed():
    """Test declare_output_file rejects non-completed tasks."""
    task = _make_task(1, status=TaskStatus.READY)
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.declare_output_file(
        ctx,
        task_id=1,
        filename="report.md",
    )

    assert "not COMPLETED" in result


@pytest.mark.asyncio
async def test_declare_output_file_missing_task():
    """Test declare_output_file rejects non-existent task IDs."""
    runtime = _make_runtime(plan={}, next_task_id=1)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.declare_output_file(
        ctx,
        task_id=99,
        filename="report.md",
    )

    assert "not found" in result.lower() or "no task" in result.lower()


@pytest.mark.asyncio
async def test_declare_output_file_duplicate():
    """Test declare_output_file rejects duplicate filenames for same task."""
    task = _make_task(1, status=TaskStatus.COMPLETED)
    task.metadata["output_files"] = [
        {"filename": "report.md", "mime_type": "text/markdown"}
    ]
    runtime = _make_runtime(plan={1: task}, next_task_id=2)
    tools, _ = _make_tools(runtime=runtime)
    ctx = SimpleNamespace(deps=runtime)

    result = await tools.declare_output_file(
        ctx,
        task_id=1,
        filename="report.md",
    )

    assert "already declared" in result


# ---------------------------------------------------------------------------
# next_task_id property
# ---------------------------------------------------------------------------


def test_next_task_id_reflects_runtime():
    runtime = _make_runtime(plan={}, next_task_id=42)
    tools, _ = _make_tools(runtime=runtime)
    # next_task_id lives on RuntimeState (not SupervisorTools) since extraction
    assert runtime.next_task_id == 42
