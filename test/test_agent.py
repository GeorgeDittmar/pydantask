from __future__ import annotations

from pydantask.agents.supervisor_tools import SupervisorTools

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient

import pydantask.agents.agent as agent_mod
from pydantask.agents.scheduler import Scheduler
from pydantask.agents.executor import TaskExecutor
from pydantask.agents.critic_handler import CriticHandler
from pydantask.tools import default_tools
from pydantask.capabilities.runner_v2 import as_runner
from pydantask.models import (
    RuntimeState,
    TaskItem,
    TaskQAResult,
    TaskResult,
    TaskStatus,
    SupervisorDecision,
    TaskRunDeps,
)
from pydantic import BaseModel


class DummyAsyncLock:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class DummyRecorder:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []
        self.summaries: list[dict] = []
        self._events_to_load: list[agent_mod.CheckpointEvent] = []

    async def record(self, event_type, payload):
        self.events.append((event_type, payload))

    async def record_summary(self, summary):
        self.summaries.append(summary)

    async def load_events(self):
        return list(self._events_to_load)


@pytest.fixture(autouse=True)
def env_vars(monkeypatch: pytest.MonkeyPatch):
    # Keep init() happy if a test *does* instantiate PydanTask.
    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")


@pytest.fixture
def runtime_state() -> RuntimeState:
    return RuntimeState(
        objective="obj",
        capability_registry={},
        next_task_id=1,
        plan_lock=DummyAsyncLock(),
    )


def make_minimal_pydantask(prompt: str = "obj") -> agent_mod.PydanTask:
    """Create a PydanTask without running its heavy __init__.

    Since ``__init__`` is skipped, this function must define any attributes that
    methods under test expect to exist.
    """
    da = agent_mod.PydanTask.__new__(agent_mod.PydanTask)

    # Core run() expectations
    da.objective = prompt
    da._max_steps = 3
    da.max_concurrent_tasks = 4
    da.token_budget = None
    da.verbose = False

    # Checkpoint/resume flags
    da.checkpoint = False
    da.resume = False
    da._checkpoint_recorder = None
    da.checkpoint_path = None

    # Output directory
    da.output_dir = None

    # Planning / registry
    da.seed_plan = None
    da.planning_mode = "llm"
    da._capability_registry = {}

    # Concurrency + agents (mocked)
    da._plan_lock = DummyAsyncLock()
    da._last_scheduler_report = ""
    da._supervisor_agent = MagicMock()
    da._critic_agent = MagicMock()

    # Misc
    da._retry_model = MagicMock()

    # Supervisor tools (extracted) — needed for add_task/cancel_task/patch_task etc.
    da._supervisor_tools = SupervisorTools(
        context_resolver=lambda ctx: ctx.deps,
    )

    # Scheduler (extracted) — needed for _scheduler_pass, _dependencies_satisfied etc.
    da._scheduler = Scheduler(
        context_resolver=lambda ctx: ctx,
    )

    # Task executor (extracted) — needed for execute_ready_tasks, execute, etc.
    async def _async_coerce_output(step, output, *, runtime_state=None):
        return output

    da._executor = TaskExecutor(
        context_resolver=lambda ctx: ctx,
        capability_registry={},
        record_event_cb=AsyncMock(),
        record_task_status_event_cb=AsyncMock(),
        record_metadata_append_cb=AsyncMock(),
        coerce_output_cb=_async_coerce_output,
        record_task_result_cb=AsyncMock(),
    )
    da._executor._cascade_cancellations_cb = AsyncMock()
    da._executor._run_task_cb = (
        lambda capability, step, ctx: da.execute(capability, step, ctx)
    )

    # Runtime state for auto-declare output file callback
    da._runtime_state = RuntimeState(
        objective=prompt,
        plan={},
        next_task_id=1,
        capability_registry={},
    )

    # Critic handler (extracted) — needed for handle_critic_result
    def _auto_set_output_file(task_id: int, filename: str, mime_type: str) -> None:
        # Directly access the task via da._runtime_state.plan
        for t in da._runtime_state.plan.values():
            if t.task_id == task_id:
                t.metadata.setdefault("output_files", [])
                existing = {f["filename"] for f in t.metadata["output_files"]}
                if filename not in existing:
                    t.metadata["output_files"].append({
                        "filename": filename,
                        "mime_type": mime_type,
                    })

    da._critic_handler = CriticHandler(
        record_event_cb=AsyncMock(),
        record_task_status_event_cb=AsyncMock(),
        set_output_file_cb=_auto_set_output_file,
    )

    return da


def test_autodetect_tracing_backend_precedence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LOGFIRE_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)

    assert agent_mod.autodetect_tracing_backend() == agent_mod.TracingBackend.NONE

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    assert agent_mod.autodetect_tracing_backend() == agent_mod.TracingBackend.LANGSMITH

    monkeypatch.setenv("LOGFIRE_API_KEY", "x")
    assert agent_mod.autodetect_tracing_backend() == agent_mod.TracingBackend.LOGFIRE

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    assert agent_mod.autodetect_tracing_backend() == agent_mod.TracingBackend.LANGFUSE


def test_deep_agent_init_sets_registry_keys(monkeypatch: pytest.MonkeyPatch):
    with (
        patch.object(
            agent_mod.PydanTask, "_create_retrying_client", return_value=AsyncClient()
        ),
        patch.object(agent_mod, "OpenAIProvider", autospec=True),
        patch.object(agent_mod, "OpenAIChatModel", autospec=True),
        # Ensure TAVILY_API_KEY is not set so duckduckgo path is taken (no tavily dependency).
        patch.object(agent_mod.os, "getenv", return_value=None),
        # Avoid pulling in pydantic-ai's tool schema machinery for this unit test.
        patch.object(agent_mod, "Agent", autospec=True) as agent_cls,
    ):
        deep_agent = agent_mod.PydanTask(
            "Test Goal", trace=False, default_capabilities_enabled=True
        )

    assert deep_agent.objective == "Test Goal"
    assert "research_agent" in deep_agent._capability_registry
    assert "producer_agent" in deep_agent._capability_registry

    # Soft-disabled filesystem tools should not be registered by default.
    all_tools: list[object] = []
    for c in agent_cls.call_args_list:
        tools = c.kwargs.get("tools") or []
        all_tools.extend(tools)

    all_tool_names = {getattr(t, "__name__", str(t)) for t in all_tools}
    assert "read_from_file_system" not in all_tool_names
    assert "write_to_file_system" not in all_tool_names
    assert "save_task_context" not in all_tool_names
    assert "read_task_context" not in all_tool_names


@pytest.mark.asyncio
async def test_create_plan_basic(runtime_state: RuntimeState):
    """Test basic create_plan functionality."""
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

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

    result = await da.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Sequential research and write",
        final_task_id=2,
    )

    assert "Plan created with 2 tasks" in result
    assert "Final task: 2" in result
    assert runtime_state.next_task_id == 3
    assert len(runtime_state.plan) == 2
    assert runtime_state.plan[1].sub_task_objective == "Research task"
    assert runtime_state.plan[2].sub_task_objective == "Write report"
    assert runtime_state.plan[2].is_final is True
    assert runtime_state.plan[2].sub_task_dependencies == [1]
    assert runtime_state.planning_complete is True


@pytest.mark.asyncio
async def test_create_plan_auto_final_task(runtime_state: RuntimeState):
    """Test that create_plan marks the last task as final by default."""
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

    tasks = [
        {"objective": "Task 1", "capability": "worker_agent", "dependencies": []},
        {"objective": "Task 2", "capability": "producer_agent", "dependencies": [1]},
    ]

    result = await da.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Auto-final test",
    )

    assert "Final task: 2" in result
    assert runtime_state.plan[2].is_final is True
    assert runtime_state.plan[1].is_final is False


@pytest.mark.asyncio
async def test_create_plan_empty_tasks(runtime_state: RuntimeState):
    """Test that create_plan rejects empty task list."""
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

    result = await da.create_plan(
        ctx,
        tasks=[],
        reasoning="Empty plan",
    )

    assert "Error" in result
    assert "empty task list" in result


@pytest.mark.asyncio
async def test_create_plan_missing_objective(runtime_state: RuntimeState):
    """Test that create_plan validates task structure."""
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

    tasks = [
        {"capability": "worker_agent", "dependencies": []},  # Missing objective
    ]

    result = await da.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Missing objective test",
    )

    assert "Error" in result
    assert "missing 'objective'" in result


@pytest.mark.asyncio
async def test_create_plan_missing_capability(runtime_state: RuntimeState):
    """Test that create_plan validates task structure."""
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

    tasks = [
        {"objective": "Task 1"},  # Missing capability
    ]

    result = await da.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Missing capability test",
    )

    assert "Error" in result
    assert "missing 'capability'" in result


@pytest.mark.asyncio
async def test_create_plan_with_parameters(runtime_state: RuntimeState):
    """Test that create_plan passes parameters to tasks."""
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

    tasks = [
        {
            "objective": "Callable task",
            "capability": "my_callable",
            "parameters": {"arg1": "value1", "arg2": 42},
        },
    ]

    await da.create_plan(
        ctx,
        tasks=tasks,
        reasoning="Parameters test",
    )

    assert runtime_state.plan[1].parameters == {"arg1": "value1", "arg2": 42}


@pytest.mark.asyncio
async def test_add_cancel_patch_task(runtime_state: RuntimeState):
    da = make_minimal_pydantask()
    ctx = SimpleNamespace(deps=runtime_state)

    task_id = await da.add_task(
        ctx,
        sub_task_objective="do the thing",
        capability="worker_agent",
        dependencies=[123],
        metadata={"k": "v"},
    )

    assert task_id == 1
    assert runtime_state.next_task_id == 2

    task = runtime_state.plan[task_id]
    assert task.status == TaskStatus.READY
    assert task.sub_task_dependencies == [123]
    assert task.metadata == {"k": "v"}

    msg = await da.patch_task(
        ctx, task_id=task_id, sub_task_objective="new", dependencies=[1, 2]
    )
    assert "updated successfully" in msg
    assert runtime_state.plan[task_id].sub_task_objective == "new"
    assert runtime_state.plan[task_id].sub_task_dependencies == [1, 2]

    msg = await da.cancel_task(ctx, task_id=task_id, reason="no longer needed")
    assert "cancelled" in msg
    assert runtime_state.plan[task_id].status == TaskStatus.CANCELLED


def test_dependencies_satisfied_only_completed(runtime_state: RuntimeState):
    da = make_minimal_pydantask()

    t1 = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="dep",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
    )
    t2 = TaskItem(
        task_id=2,
        overall_objective=runtime_state.objective,
        sub_task_objective="blocked",
        capability="worker_agent",
        status=TaskStatus.READY,
        sub_task_dependencies=[1, 999],
    )

    runtime_state.plan = {1: t1, 2: t2}

    assert da._dependencies_satisfied(t1, runtime_state) is True
    assert da._dependencies_satisfied(t2, runtime_state) is False  # dep 999 missing

    runtime_state.plan[999] = TaskItem(
        task_id=999,
        overall_objective=runtime_state.objective,
        sub_task_objective="present but not complete",
        capability="worker_agent",
        status=TaskStatus.RUNNING,
    )
    assert da._dependencies_satisfied(t2, runtime_state) is False

    runtime_state.plan[999].status = TaskStatus.COMPLETED
    assert da._dependencies_satisfied(t2, runtime_state) is True


@pytest.mark.asyncio
async def test_handle_critic_result_transitions():
    da = make_minimal_pydantask()

    task = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="do it",
        capability="worker_agent",
        status=TaskStatus.NEEDS_REVIEW,
    )

    await da.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="ok")
    )
    assert task.status == TaskStatus.COMPLETED

    task2 = TaskItem(
        task_id=2,
        overall_objective="obj",
        sub_task_objective="do it",
        capability="worker_agent",
        status=TaskStatus.NEEDS_REVIEW,
        attempt_count=0,
        max_attempts=2,
    )
    await da.handle_critic_result(
        task2, TaskQAResult(task_id=2, passed=False, reasoning="not good")
    )
    assert task2.status == TaskStatus.RERUN
    assert task2.attempt_count == 1
    assert "Previous attempt failed review" in task2.sub_task_objective

    task2.attempt_count = 2
    await da.handle_critic_result(
        task2, TaskQAResult(task_id=2, passed=False, reasoning="still bad")
    )
    assert task2.status == TaskStatus.FAILED
    assert "Max retries reached" in (task2.error_msg or "")


@pytest.mark.asyncio
async def test_execute_sets_result_and_needs_review(runtime_state: RuntimeState):
    da = make_minimal_pydantask(prompt="overall")

    sub_agent = MagicMock(name="sub_agent")
    sub_agent.run = AsyncMock(name="run")

    tr = TaskResult(task_id=1, summary="done")
    sub_agent.run.return_value = SimpleNamespace(output=tr)

    step = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="do",
        capability="worker_agent",
        status=TaskStatus.READY,
    )

    out_step = await da.execute(sub_agent, step, runtime_state)

    assert out_step.status == TaskStatus.NEEDS_REVIEW
    assert out_step.result == tr
    sub_agent.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_ready_tasks_filters_deps_and_injects_feedback(
    runtime_state: RuntimeState,
):
    da = make_minimal_pydantask(prompt="overall")

    # plan: task 1 completed, task 2 ready (depends on 1), task 3 blocked (depends on missing)
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="dep",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
    )
    runtime_state.plan[2] = TaskItem(
        task_id=2,
        overall_objective=runtime_state.objective,
        sub_task_objective="ready",
        capability="worker_agent",
        status=TaskStatus.READY,
        sub_task_dependencies=[1],
    )
    runtime_state.plan[3] = TaskItem(
        task_id=3,
        overall_objective=runtime_state.objective,
        sub_task_objective="blocked",
        capability="worker_agent",
        status=TaskStatus.READY,
        sub_task_dependencies=[999],
    )

    worker_impl = MagicMock(name="worker_impl")
    da._capability_registry = {
        "worker_agent": agent_mod.CapabilityDescription(
            name="worker_agent",
            description="",
            tool_func=worker_impl,
        )
    }
    # Sync executor's registry (fixture passes {} since da._capability_registry
    # doesn't exist yet at fixture construction time)
    da._executor._capability_registry = da._capability_registry

    async def _execute_side_effect(sub_agent, step: TaskItem, ctx: RuntimeState):
        # mimic PydanTask.execute returning the (mutated) step
        step.result = TaskResult(task_id=step.task_id, summary=f"ran {step.task_id}")
        step.status = TaskStatus.NEEDS_REVIEW
        return step

    da.execute = AsyncMock(side_effect=_execute_side_effect)

    decision = SupervisorDecision(
        reasoning="",
        tasks_to_execute=[2, 3],
        feedback_to_subagents={2: "focus on X"},
        all_tasks_completed=False,
    )

    results = await da._execute_ready_tasks(decision, runtime_state)

    assert [t.task_id for t in results] == [2]
    assert runtime_state.plan[2].parameters["supervisor_feedback"] == "focus on X"
    da.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_task_status_and_view_qa_report(runtime_state: RuntimeState):
    da = make_minimal_pydantask(prompt="overall")
    ctx = SimpleNamespace(deps=runtime_state)

    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="x",
        capability="worker_agent",
        status=TaskStatus.READY,
    )

    msg = await da.update_task_status(ctx, task_id=1, status=TaskStatus.COMPLETED)
    assert "now" in msg
    assert runtime_state.plan[1].status == TaskStatus.COMPLETED

    runtime_state.plan[1].task_feedback = TaskQAResult(
        task_id=1, passed=True, reasoning="ok"
    )
    report = await da.view_qa_report(ctx, task_id=1)
    assert '"passed": true' in report


@pytest.mark.asyncio
async def test_add_task_emits_checkpoint_event_when_enabled(
    runtime_state: RuntimeState,
):
    da = make_minimal_pydantask()
    recorder = DummyRecorder()
    da._checkpoint_recorder = recorder
    runtime_state.checkpoint_recorder = recorder
    ctx = SimpleNamespace(deps=runtime_state)

    task_id = await da.add_task(
        ctx,
        sub_task_objective="checkpoint",
        capability="worker_agent",
    )

    assert task_id == 1
    assert recorder.events and recorder.events[0][0] == "task_added"
    payload = recorder.events[0][1]
    assert payload["task"]["task_id"] == 1
    assert payload["next_task_id"] == runtime_state.next_task_id


@pytest.mark.asyncio
async def test_replay_checkpoint_rebuilds_state(runtime_state: RuntimeState):
    da = make_minimal_pydantask()
    recorder = DummyRecorder()

    task_payload = TaskItem(
        task_id=3,
        overall_objective=runtime_state.objective,
        sub_task_objective="replayed",
        capability="worker_agent",
        status=TaskStatus.READY,
    ).model_dump()

    recorder._events_to_load = [
        agent_mod.CheckpointEvent(
            type="task_added",
            payload={"task": task_payload, "next_task_id": 4},
        ),
        agent_mod.CheckpointEvent(
            type="final_task_set",
            payload={"task_id": 3, "reason": "unit test"},
        ),
        agent_mod.CheckpointEvent(
            type="task_status_updated",
            payload={
                "task_id": 3,
                "status": TaskStatus.RUNNING.value,
                "reason": "claimed",
            },
        ),
        agent_mod.CheckpointEvent(
            type="critic_feedback",
            payload={
                "task_id": 3,
                "feedback": TaskQAResult(
                    task_id=3, passed=False, reasoning="fail"
                ).model_dump(),
                "attempt_count": 2,
            },
        ),
    ]

    da._checkpoint_recorder = recorder
    await da._replay_checkpoint(runtime_state)

    assert 3 in runtime_state.plan
    task = runtime_state.plan[3]
    assert task.is_final is True
    assert task.status == TaskStatus.RUNNING
    assert task.attempt_count == 2
    assert task.task_feedback and task.task_feedback.reasoning == "fail"
    assert task.metadata["status_history"][0]["reason"] == "claimed"
    assert runtime_state.next_task_id >= 4


@pytest.mark.asyncio
async def test_checkpoint_state_records_summary(runtime_state: RuntimeState):
    da = make_minimal_pydantask()
    recorder = DummyRecorder()
    da._checkpoint_recorder = recorder

    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="x",
        capability="worker_agent",
        status=TaskStatus.READY,
    )

    await da._checkpoint_state(runtime_state)
    assert len(recorder.summaries) == 1
    summary = recorder.summaries[0]
    assert summary["total_tasks"] == 1
    assert summary["status_counts"][TaskStatus.READY.value] == 1


@pytest.mark.asyncio
async def test_append_scratch_note_records_checkpoint_event(
    runtime_state: RuntimeState,
):
    recorder = DummyRecorder()
    runtime_state.checkpoint_recorder = recorder

    task = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="memo",
        capability="worker_agent",
        status=TaskStatus.RUNNING,
        metadata={},
    )
    deps = TaskRunDeps(runtime_state=runtime_state, task=task)
    ctx = SimpleNamespace(deps=deps)

    await default_tools.append_scratch_note(ctx, task_id=1, note="remember this")

    assert "scratch_notes" in task.metadata
    assert recorder.events and recorder.events[-1][0] == "scratch_note_appended"
    assert recorder.events[-1][1]["task_id"] == 1


@pytest.mark.asyncio
async def test_get_task_result_tool_supports_runtime_state_deps(
    runtime_state: RuntimeState,
):
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="x",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, summary="s", detailed_output="d"),
    )

    ctx = SimpleNamespace(deps=runtime_state)
    out = await default_tools.get_task_result(ctx, task_id=1, max_chars=5_000)
    assert '"summary":' in out
    assert '"s"' in out


@pytest.mark.asyncio
async def test_list_completed_tasks_tool_supports_runtime_state_deps(
    runtime_state: RuntimeState,
):
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="x",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, summary="done"),
    )
    runtime_state.plan[2] = TaskItem(
        task_id=2,
        overall_objective=runtime_state.objective,
        sub_task_objective="y",
        capability="worker_agent",
        status=TaskStatus.READY,
    )

    ctx = SimpleNamespace(deps=runtime_state)
    out = await default_tools.list_completed_tasks(ctx)
    assert "task_id: 1" in out
    assert "task_id: 2" not in out


@pytest.mark.asyncio
async def test_run_stops_when_supervisor_says_done(runtime_state: RuntimeState):
    da = make_minimal_pydantask(prompt="overall")

    # Pre-populate the runtime with a completed final task so the deterministic
    # completion guardrail accepts the supervisor's completion signal.
    final_result = TaskResult(task_id=1, summary="final", detailed_output="ok")
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="final",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=final_result,
        is_final=True,
    )

    da._initialize_runtime_state = MagicMock(return_value=runtime_state)
    da._format_supervisor_input_prompt = MagicMock(return_value="prompt")

    supervisor = MagicMock(name="supervisor")
    supervisor.run = AsyncMock(
        return_value=SimpleNamespace(
            output=SupervisorDecision(
                reasoning="done",
                tasks_to_execute=[],
                feedback_to_subagents=None,
                all_tasks_completed=True,
            )
        )
    )
    da._supervisor_agent = supervisor

    result = await da.run()

    assert result.objective == "overall"
    assert result.final_result is not None
    assert result.final_result.summary == "final"
    assert result.plan == runtime_state.plan
    supervisor.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_mark_final_task_sets_flag_and_emits_event(runtime_state: RuntimeState):
    da = make_minimal_pydantask(prompt="overall")
    recorder = DummyRecorder()
    da._checkpoint_recorder = recorder
    runtime_state.checkpoint_recorder = recorder

    # Two tasks, mark the second as final.
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="t1",
        capability="worker_agent",
        status=TaskStatus.READY,
        is_final=True,
    )
    runtime_state.plan[2] = TaskItem(
        task_id=2,
        overall_objective=runtime_state.objective,
        sub_task_objective="t2",
        capability="worker_agent",
        status=TaskStatus.READY,
        is_final=False,
    )

    ctx = SimpleNamespace(deps=runtime_state)
    msg = await da.mark_final_task(ctx, task_id=2, reason="unit")

    assert "marked as final" in msg
    assert runtime_state.plan[1].is_final is False
    assert runtime_state.plan[2].is_final is True

    assert recorder.events
    evt_type, payload = recorder.events[-1]
    assert evt_type == "final_task_set"
    assert payload["task_id"] == 2


@pytest.mark.asyncio
async def test_run_overrides_completion_when_no_final_task(runtime_state: RuntimeState):
    da = make_minimal_pydantask(prompt="overall")
    da._initialize_runtime_state = MagicMock(return_value=runtime_state)
    da._format_supervisor_input_prompt = MagicMock(return_value="prompt")

    supervisor = MagicMock(name="supervisor")
    supervisor.run = AsyncMock(
        return_value=SimpleNamespace(
            output=SupervisorDecision(
                reasoning="done",
                tasks_to_execute=[],
                feedback_to_subagents=None,
                all_tasks_completed=True,
            )
        )
    )
    da._supervisor_agent = supervisor

    result = await da.run()

    # The completion guardrail prevents early stop; we run until max_steps.
    assert supervisor.run.await_count == da._max_steps
    assert result.final_result is None


@pytest.mark.asyncio
async def test_scheduler_marks_callable_task_errored_when_missing_parameters(
    runtime_state: RuntimeState,
):
    da = make_minimal_pydantask(prompt="overall")

    async def write_something_to_file(content: str, filename: str) -> str:
        return f"wrote {filename}"

    caps = {
        "write_to_file": agent_mod.CapabilityDescription(
            name="write_to_file",
            description="",
            tool_func=as_runner(write_something_to_file),
        )
    }
    # Set on both da and runtime_state so the scheduler can access it
    da._capability_registry = caps
    runtime_state.capability_registry = caps

    # Missing the required 'filename'
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="write a file",
        capability="write_to_file",
        status=TaskStatus.READY,
        parameters={"content": "hello"},
    )

    report = await da._scheduler_pass(runtime_state)

    assert "missing required parameters" in report.lower()
    assert runtime_state.plan[1].status == TaskStatus.ERRORED
    assert runtime_state.plan[1].metadata.get("missing_parameters") == ["filename"]
    assert (
        "missing required parameters" in (runtime_state.plan[1].error_msg or "").lower()
    )


@pytest.mark.asyncio
async def test_coerce_output_ingests_existing_file_as_artifact(
    tmp_path, runtime_state: RuntimeState
):
    da = make_minimal_pydantask(prompt="overall")

    # Create a fake checkpoint recorder so artifacts go under tmp_path.
    cp_dir = tmp_path / "cp"
    cp_dir.mkdir(parents=True, exist_ok=True)

    class _Recorder:
        def __init__(self, directory):
            self.directory = directory

        async def record(self, event_type, payload):
            return None

    runtime_state.checkpoint_recorder = _Recorder(cp_dir)

    # Create an output file the callable might have produced.
    out_file = cp_dir / "haiku.md"
    out_file.write_text(
        "stars drift\nengines hum softly\nhome is far away\n", encoding="utf-8"
    )

    step = TaskItem(
        task_id=1,
        overall_objective=runtime_state.objective,
        sub_task_objective="write a haiku file",
        capability="write_to_file",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    tr = await da._coerce_output_to_task_result(
        step, str(out_file), runtime_state=runtime_state
    )

    assert isinstance(tr, TaskResult)
    assert tr.artifacts and len(tr.artifacts) == 1
    assert tr.artifacts[0].artifact_id.startswith("sha256:")
    assert tr.artifacts[0].uri.startswith("artifacts/")
    assert "file outputs ingested as artifacts" in tr.detailed_output.lower()
    assert "stars drift" in tr.detailed_output


# ---------------------------------------------------------------------------
# Size-based coercion tests
# ---------------------------------------------------------------------------


def _make_coerce_runtime(tmp_path: Path) -> tuple[RuntimeState, Path]:
    """Helper: create a RuntimeState with a checkpoint recorder under tmp_path."""
    cp_dir = tmp_path / "cp"
    cp_dir.mkdir(parents=True, exist_ok=True)

    class _Recorder:
        def __init__(self, directory):
            self.directory = directory

        async def record(self, event_type, payload):
            return None

    runtime_state = RuntimeState(
        objective="obj",
        capability_registry={},
        next_task_id=1,
        plan_lock=DummyAsyncLock(),
    )
    runtime_state.checkpoint_recorder = _Recorder(cp_dir)
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    return runtime_state, cp_dir


class _SmallModel(BaseModel):
    name: str = "small"
    value: int = 42


class _LargeModel(BaseModel):
    """A model that serializes to >16KB."""
    name: str = "large"
    data: str = "x" * 20_000  # ensures JSON output exceeds threshold


@pytest.mark.asyncio
async def test_coerce_small_string_inline(tmp_path, runtime_state: RuntimeState):
    """Small string output should stay inline."""
    da = make_minimal_pydantask()
    runtime_state, _ = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    tr = await da._coerce_output_to_task_result(step, "hello world", runtime_state=runtime_state)

    assert tr.status == TaskStatus.COMPLETED
    assert tr.detailed_output == "hello world"
    assert not tr.artifacts


@pytest.mark.asyncio
async def test_coerce_large_string_becomes_artifact(tmp_path, runtime_state: RuntimeState):
    """Large string output (≥16KB) should be stored as artifact with pointer in detailed_output."""
    da = make_minimal_pydantask()
    runtime_state, cp_dir = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    large_text = "A" * 20_000  # exceeds ARTIFACT_INLINE_THRESHOLD
    tr = await da._coerce_output_to_task_result(step, large_text, runtime_state=runtime_state)

    assert tr.status == TaskStatus.COMPLETED
    assert tr.detailed_output.startswith("artifact://")
    assert len(tr.artifacts) == 1
    assert tr.artifacts[0].artifact_id.startswith("sha256:")
    # The artifact file should exist and contain the full content
    artifact_file = cp_dir / "artifacts" / tr.artifacts[0].uri.split("/")[-1]
    assert artifact_file.exists()
    assert artifact_file.read_text("utf-8") == large_text


@pytest.mark.asyncio
async def test_coerce_small_base_model_inline(tmp_path, runtime_state: RuntimeState):
    """Small Pydantic model output should stay inline."""
    da = make_minimal_pydantask()
    runtime_state, _ = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    tr = await da._coerce_output_to_task_result(
        step, _SmallModel(name="test", value=99), runtime_state=runtime_state
    )

    assert tr.status == TaskStatus.COMPLETED
    assert '"name": "test"' in tr.detailed_output
    assert '"value": 99' in tr.detailed_output
    assert not tr.artifacts


@pytest.mark.asyncio
async def test_coerce_large_base_model_becomes_artifact(tmp_path, runtime_state: RuntimeState):
    """Large Pydantic model output (≥16KB) should be stored as artifact."""
    da = make_minimal_pydantask()
    runtime_state, cp_dir = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    tr = await da._coerce_output_to_task_result(
        step, _LargeModel(), runtime_state=runtime_state
    )

    assert tr.status == TaskStatus.COMPLETED
    assert tr.detailed_output.startswith("artifact://")
    assert len(tr.artifacts) == 1
    # The data field should be empty (omitted due to size)
    assert tr.data == {}


@pytest.mark.asyncio
async def test_coerce_small_dict_inline(tmp_path, runtime_state: RuntimeState):
    """Small dict output should stay inline with data populated."""
    da = make_minimal_pydantask()
    runtime_state, _ = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    small_dict = {"key": "value", "count": 1}
    tr = await da._coerce_output_to_task_result(step, small_dict, runtime_state=runtime_state)

    assert tr.status == TaskStatus.COMPLETED
    assert '"key": "value"' in tr.detailed_output
    assert tr.data == small_dict


@pytest.mark.asyncio
async def test_coerce_large_dict_becomes_artifact(tmp_path, runtime_state: RuntimeState):
    """Large dict output (≥16KB) should be stored as artifact."""
    da = make_minimal_pydantask()
    runtime_state, cp_dir = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    large_dict = {"data": "x" * 20_000}
    tr = await da._coerce_output_to_task_result(step, large_dict, runtime_state=runtime_state)

    assert tr.status == TaskStatus.COMPLETED
    assert tr.detailed_output.startswith("artifact://")
    assert len(tr.artifacts) == 1
    assert tr.data == {}
    assert "too_large" in tr.metadata.get("data_omitted_reason", "")


@pytest.mark.asyncio
async def test_coerce_none_returns_errored(runtime_state: RuntimeState):
    """None output should produce an errored TaskResult."""
    da = make_minimal_pydantask()
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )

    tr = await da._coerce_output_to_task_result(step, None, runtime_state=runtime_state)

    assert tr.status == TaskStatus.ERRORED
    assert tr.error_msg == "Capability returned None"
    assert tr.detailed_output == ""


@pytest.mark.asyncio
async def test_coerce_task_result_passthrough(runtime_state: RuntimeState):
    """TaskResult returned as-is should be passed through unchanged."""
    da = make_minimal_pydantask()
    original = TaskResult(
        task_id=99,
        summary="already formatted",
        detailed_output="pre-formatted detail",
    )
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )

    tr = await da._coerce_output_to_task_result(step, original, runtime_state=runtime_state)

    assert tr is original
    assert tr.task_id == 1  # task_id is corrected to step.task_id
    assert tr.summary == "already formatted"
    assert tr.detailed_output == "pre-formatted detail"


@pytest.mark.asyncio
async def test_coerce_list_becomes_artifact_when_large(tmp_path, runtime_state: RuntimeState):
    """Large list output (≥16KB) should be stored as artifact."""
    da = make_minimal_pydantask()
    runtime_state, _ = _make_coerce_runtime(tmp_path)
    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="test",
        capability="worker",
        status=TaskStatus.RUNNING,
    )
    runtime_state.plan[1] = step

    large_list = ["item_" + "x" * 500 for _ in range(40)]  # ~22KB JSON
    tr = await da._coerce_output_to_task_result(step, large_list, runtime_state=runtime_state)

    assert tr.status == TaskStatus.COMPLETED
    assert tr.detailed_output.startswith("artifact://")
    assert len(tr.artifacts) == 1


# ---------------------------------------------------------------------------
# Test 1: Context overflow recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_retries_on_context_overflow():
    """When an agent call raises a context-limit error, execute should
    retry with a resume prompt (up to max_resume_attempts + 1 = 3 total tries).
    """
    runtime_state = RuntimeState(objective="obj", capability_registry={}, next_task_id=1)
    da = make_minimal_pydantask()

    sub_agent = MagicMock(name="sub_agent")
    sub_agent.run = AsyncMock(name="run")

    # First call raises a context-limit error, second call succeeds.
    ctx_err = RuntimeError("context length exceeded")
    sub_agent.run.side_effect = [
        ctx_err,
        SimpleNamespace(output=TaskResult(task_id=1, summary="done")),
    ]

    step = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="do",
        capability="worker_agent",
        status=TaskStatus.READY,
    )

    result = await da.execute(sub_agent, step, runtime_state)

    assert result.status == TaskStatus.NEEDS_REVIEW
    assert result.result.summary == "done"
    assert sub_agent.run.call_count == 2
    assert "context_overflow" in result.metadata


# ---------------------------------------------------------------------------
# Test 2: Cascade cancellations
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cascade_cancellations_propagates_to_downstream():
    """When an upstream task is CANCELLED, all downstream PENDING/READY
    tasks depending on it must also be CANCELLED.
    """
    runtime_state = RuntimeState(
        objective="obj",
        capability_registry={},
        next_task_id=4,
        plan_lock=DummyAsyncLock(),
    )
    da = make_minimal_pydantask()
    da._checkpoint_recorder = DummyRecorder()

    # Task 1 is cancelled, task 2 depends on 1, task 3 depends on 2
    runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="cancelled",
        capability="worker_agent",
        status=TaskStatus.CANCELLED,
    )
    runtime_state.plan[2] = TaskItem(
        task_id=2,
        overall_objective="obj",
        sub_task_objective="blocked by 1",
        capability="worker_agent",
        status=TaskStatus.READY,
        sub_task_dependencies=[1],
    )
    runtime_state.plan[3] = TaskItem(
        task_id=3,
        overall_objective="obj",
        sub_task_objective="blocked by 2",
        capability="worker_agent",
        status=TaskStatus.PENDING,
        sub_task_dependencies=[2],
    )

    await da._cascade_cancellations(runtime_state)

    assert runtime_state.plan[2].status == TaskStatus.CANCELLED
    assert runtime_state.plan[3].status == TaskStatus.CANCELLED
    assert (
        "Upstream dependency Task 1 was cancelled" in runtime_state.plan[2].error_msg
    )


# ---------------------------------------------------------------------------
# Test 3: _select_final_result priority ordering
# ---------------------------------------------------------------------------


def test_select_final_result_priority_ordering(runtime_state: RuntimeState):
    """_select_final_result should prefer in this order:
    1) is_final=True task
    2) task with detailed_output
    3) producer_agent task
    4) newest completed task
    """
    da = make_minimal_pydantask()

    # Producer with no detail
    producer = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="synthesize",
        capability="producer_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, summary="producer output"),
    )

    # Task with detailed_output (higher ID)
    detailed = TaskItem(
        task_id=2,
        overall_objective="obj",
        sub_task_objective="detail",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(
            task_id=2, summary="detail", detailed_output="substantive content here"
        ),
    )

    runtime_state.plan = {1: producer, 2: detailed}

    selected = da._select_final_result(runtime_state)
    assert selected is detailed.result  # detailed_output beats producer

    # Now add an is_final task (should win over detailed_output)
    final = TaskItem(
        task_id=3,
        overall_objective="obj",
        sub_task_objective="final",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        is_final=True,
        result=TaskResult(task_id=3, summary="final"),
    )
    runtime_state.plan[3] = final

    selected = da._select_final_result(runtime_state)
    assert selected is final.result  # is_final beats detailed_output

    # No completed tasks
    runtime_state.plan = {}
    assert da._select_final_result(runtime_state) is None


# ---------------------------------------------------------------------------
# Auto-declare output files
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_declare_from_explicit_metadata():
    """Auto-declare when supervisor set output_file in metadata during planning."""
    da = make_minimal_pydantask()
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Write a report",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={"output_file": "report.md"},
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    assert task.status == TaskStatus.COMPLETED
    assert "output_files" in task.metadata
    assert task.metadata["output_files"] == [
        {"filename": "report.md", "mime_type": "text/markdown"}
    ]


@pytest.mark.asyncio
async def test_auto_declare_from_artifact():
    """Auto-declare when task result has artifacts with filenames."""
    from pydantask.models import ArtifactRef

    da = make_minimal_pydantask()
    artifact = ArtifactRef(
        artifact_id="abc123",
        uri="artifact://abc123",
        name="trainer.py",
        mime_type="text/x-python",
        size_bytes=1024,
        sha256="abc123",
    )
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Build training script",
        capability="producer_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(
            task_id=1,
            status=TaskStatus.COMPLETED,
            summary="done",
            artifacts=[artifact],
        ),
        metadata={},
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    assert "output_files" in task.metadata
    assert task.metadata["output_files"] == [
        {"filename": "trainer.py", "mime_type": "text/x-python"}
    ]


@pytest.mark.asyncio
async def test_auto_declare_from_objective():
    """Auto-declare when task objective mentions a file name (deliverable=True)."""
    da = make_minimal_pydantask()
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Create a well-documented README.md file with setup instructions",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={"deliverable": True},  # deliverable = auto-declare fires
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    assert "output_files" in task.metadata
    assert task.metadata["output_files"] == [
        {"filename": "README.md", "mime_type": "text/markdown"}
    ]


@pytest.mark.asyncio
async def test_auto_declare_no_regex_for_non_deliverable():
    """Auto-declare from objective does NOT fire for non-deliverable tasks."""
    da = make_minimal_pydantask()
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Write trainer.py to implement the algorithm",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={},  # no deliverable flag
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    # No output_files should be declared — deliverable is not set
    assert "output_files" not in task.metadata
    assert task.metadata.get("deliverable") is not True


@pytest.mark.asyncio
async def test_auto_declare_no_duplicate_from_retry():
    """Auto-declare doesn't duplicate on retry attempts."""
    da = make_minimal_pydantask()
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Write report",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={"output_files": [{"filename": "report.md", "mime_type": "text/markdown"}]},
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    assert len(task.metadata["output_files"]) == 1
    assert task.metadata["output_files"][0]["filename"] == "report.md"


@pytest.mark.asyncio
async def test_auto_declare_noop_without_callback():
    """Auto-declare does nothing when no callback is configured."""
    handler = CriticHandler(
        record_event_cb=AsyncMock(),
        record_task_status_event_cb=AsyncMock(),
    )
    task = TaskItem(
        task_id=1,
        overall_objective="obj",
        sub_task_objective="write report.md",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={"output_file": "report.md"},
    )

    await handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    assert "output_files" not in task.metadata


@pytest.mark.asyncio
async def test_auto_declare_prioritizes_metadata_over_objective():
    """Explicit metadata output_file takes priority over objective extraction."""
    da = make_minimal_pydantask()
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Build trainer.py and create README.md",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={"output_file": "survey.md"},
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    assert len(task.metadata["output_files"]) == 1
    assert task.metadata["output_files"][0]["filename"] == "survey.md"


# ---------------------------------------------------------------------------
# Output file name matching and artifact pointer resolution
# ---------------------------------------------------------------------------

from pydantask.models import ArtifactRef


@pytest.mark.asyncio
async def test_auto_declare_picks_last_match_from_objective():
    """Auto-declare picks the LAST filename match from the objective (deliverable=True)."""
    da = make_minimal_pydantask()
    task = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Create README.md to understand the codebase and produce trainer.py",
        capability="worker_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(task_id=1, status=TaskStatus.COMPLETED, summary="done"),
        metadata={"deliverable": True},  # deliverable = auto-declare fires
    )
    da._runtime_state.plan[1] = task

    await da._critic_handler.handle_critic_result(
        task, TaskQAResult(task_id=1, passed=True, reasoning="good", task_feedback="")
    )

    # Should pick trainer.py (last match), not README.md (context reference)
    assert len(task.metadata["output_files"]) == 1
    assert task.metadata["output_files"][0]["filename"] == "trainer.py"


@pytest.mark.asyncio
async def test_collect_output_files_returns_checkpoint_paths(tmp_path):
    """_collect_output_files returns OutputFile records pointing to the
    checkpoint artifact store, not to a copied output directory."""
    from pydantask.tools.artifact_tools import ARTIFACT_DIRNAME

    da = make_minimal_pydantask()

    # Create artifacts in the checkpoint directory.
    artifact_root = tmp_path / ARTIFACT_DIRNAME
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / "def456.md").write_text("Final content", encoding="utf-8")
    (artifact_root / "abc123.md").write_text("Research content", encoding="utf-8")

    # Final task (task 2) with artifact.
    final_result = TaskResult(
        task_id=2,
        status=TaskStatus.COMPLETED,
        summary="final",
        artifacts=[
            ArtifactRef(
                artifact_id="sha256:def456",
                uri="artifacts/def456.md",
                name="final.md",
                mime_type="text/markdown",
                size_bytes=13,
                sha256="def456",
            )
        ],
    )
    da._runtime_state.plan[2] = TaskItem(
        task_id=2,
        overall_objective=da.objective,
        sub_task_objective="Final output",
        capability="producer_agent",
        status=TaskStatus.COMPLETED,
        result=final_result,
        is_final=True,
    )

    # Non-final deliverable task (task 1) with artifact.
    da._runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Research and produce analysis.md",
        capability="research_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(
            task_id=1,
            status=TaskStatus.COMPLETED,
            summary="research",
            artifacts=[
                ArtifactRef(
                    artifact_id="sha256:abc123",
                    uri="artifacts/abc123.md",
                    name="research.md",
                    mime_type="text/markdown",
                    size_bytes=16,
                    sha256="abc123",
                )
            ],
        ),
        metadata={"deliverable": True},
    )

    # Intermediate task (task 3) with artifact.
    (artifact_root / "xyz999.md").write_text("Intermediate content", encoding="utf-8")
    da._runtime_state.plan[3] = TaskItem(
        task_id=3,
        overall_objective=da.objective,
        sub_task_objective="Scratch research",
        capability="research_agent",
        status=TaskStatus.COMPLETED,
        result=TaskResult(
            task_id=3,
            status=TaskStatus.COMPLETED,
            summary="scratch",
            artifacts=[
                ArtifactRef(
                    artifact_id="sha256:xyz999",
                    uri="artifacts/xyz999.md",
                    name="scratch.md",
                    mime_type="text/markdown",
                    size_bytes=18,
                    sha256="xyz999",
                )
            ],
        ),
        deliverable=False,
    )

    da.checkpoint_path = tmp_path
    outputs = da._collect_output_files()

    assert len(outputs) == 3
    # Check that paths are inside the checkpoint directory.
    checkpoint_str = str(tmp_path)
    for of in outputs:
        assert of.path.startswith(checkpoint_str)
        assert of.category in ("deliverable", "intermediate")

    # Final task should be deliverable.
    final_of = next(o for o in outputs if o.task_id == 2)
    assert final_of.category == "deliverable"
    assert final_of.name == "final.md"

    # Deliverable task should be deliverable.
    deliverable_of = next(o for o in outputs if o.task_id == 1)
    assert deliverable_of.category == "deliverable"
    assert deliverable_of.name == "research.md"

    # Intermediate task should be intermediate.
    intermediate_of = next(o for o in outputs if o.task_id == 3)
    assert intermediate_of.category == "intermediate"
    assert intermediate_of.name == "scratch.md"


@pytest.mark.asyncio
async def test_collect_output_files_no_artifacts_returns_empty():
    """Tasks with no artifacts produce no OutputFile records."""
    da = make_minimal_pydantask()
    outputs = da._collect_output_files()
    assert outputs == []


@pytest.mark.asyncio
async def test_collect_output_files_deliverable_by_is_final(tmp_path):
    """The final output task is always categorized as deliverable,
    even without an explicit deliverable metadata flag."""
    from pydantask.tools.artifact_tools import ARTIFACT_DIRNAME

    da = make_minimal_pydantask()

    artifact_root = tmp_path / ARTIFACT_DIRNAME
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / "aaa.md").write_text("content", encoding="utf-8")

    final_result = TaskResult(
        task_id=1,
        status=TaskStatus.COMPLETED,
        summary="final",
        artifacts=[
            ArtifactRef(
                artifact_id="sha256:aaa",
                uri="artifacts/aaa.md",
                name="report.md",
                mime_type="text/markdown",
                size_bytes=7,
                sha256="aaa",
            )
        ],
    )
    da._runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Final report",
        capability="producer_agent",
        status=TaskStatus.COMPLETED,
        result=final_result,
        is_final=True,
        deliverable=False,  # explicitly False — but is_final should win.
    )

    da.checkpoint_path = tmp_path
    outputs = da._collect_output_files()

    assert len(outputs) == 1
    assert outputs[0].category == "deliverable"


@pytest.mark.asyncio
async def test_collect_output_files_no_output_dir_copied(tmp_path):
    """_collect_output_files does NOT copy any files — the output directory
    should remain empty (or non-existent)."""
    from pydantask.tools.artifact_tools import ARTIFACT_DIRNAME

    da = make_minimal_pydantask()
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = tmp_path / ARTIFACT_DIRNAME
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / "aaa.md").write_text("content", encoding="utf-8")

    final_result = TaskResult(
        task_id=1,
        status=TaskStatus.COMPLETED,
        summary="final",
        artifacts=[
            ArtifactRef(
                artifact_id="sha256:aaa",
                uri="artifacts/aaa.md",
                name="report.md",
                mime_type="text/markdown",
                size_bytes=7,
                sha256="aaa",
            )
        ],
    )
    da._runtime_state.plan[1] = TaskItem(
        task_id=1,
        overall_objective=da.objective,
        sub_task_objective="Final report",
        capability="producer_agent",
        status=TaskStatus.COMPLETED,
        result=final_result,
        is_final=True,
    )

    da.checkpoint_path = tmp_path

    outputs = da._collect_output_files()
    assert len(outputs) == 1

    # No files should have been copied to output_dir.
    assert list(output_dir.rglob("*")) == []

    assert not (tmp_path / "output" / "scratch.md").exists()


# ---------------------------------------------------------------------------
# Artifact MIME → extension mapping
# ---------------------------------------------------------------------------

from pydantask.tools.artifact_tools import _ext_for_mime


@pytest.mark.parametrize(
    "mime_type,expected_ext",
    [
        # Text / code
        ("text/x-python", ".py"),
        ("text/x-sh", ".sh"),
        ("text/x-bash", ".sh"),
        ("text/x-c", ".c"),
        ("text/x-c++", ".cpp"),
        ("text/x-java", ".java"),
        ("text/x-go", ".go"),
        ("text/x-rust", ".rs"),
        ("text/x-sql", ".sql"),
        ("text/html", ".html"),
        ("text/css", ".css"),
        ("text/javascript", ".js"),
        ("text/yaml", ".yaml"),
        ("text/xml", ".xml"),
        ("text/markdown", ".md"),
        ("text/md", ".md"),
        ("text/plain", ".txt"),
        ("text/tab-separated-values", ".tsv"),
        # Application types
        ("application/json", ".json"),
        ("application/yaml", ".yaml"),
        ("application/xml", ".xml"),
        ("application/javascript", ".js"),
        ("application/typescript", ".ts"),
        ("application/pdf", ".pdf"),
        ("application/zip", ".zip"),
        ("application/gzip", ".gz"),
        ("application/x-tar", ".tar"),
        ("application/csv", ".csv"),
        ("application/rtf", ".rtf"),
        ("application/vnd.ms-excel", ".xls"),
        (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".xlsx",
        ),
        ("application/vnd.ms-word", ".doc"),
        (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".docx",
        ),
        ("application/vnd.ms-powerpoint", ".ppt"),
        # Images
        ("image/png", ".png"),
        ("image/jpeg", ".jpg"),
        ("image/gif", ".gif"),
        ("image/svg+xml", ".svg"),
        ("image/webp", ".webp"),
        ("image/bmp", ".bmp"),
        ("image/tiff", ".tiff"),
        ("image/ico", ".ico"),
        # Fallbacks
        ("text/foo", ".txt"),  # unknown text/* → .txt
        ("application/octet-stream", ".bin"),  # unknown binary → .bin
    ],
)
def test_ext_for_mime_mapping(mime_type: str, expected_ext: str):
    """_ext_for_mime should return the correct extension for common MIME types."""
    assert _ext_for_mime(mime_type) == expected_ext


# ---------------------------------------------------------------------------
# PydanTaskRunResult convenience properties
# ---------------------------------------------------------------------------

from pydantask.models import OutputFile, PydanTaskRunResult


def test_run_result_deliverables_property(runtime_state):
    """PydanTaskRunResult.deliverables filters to category='deliverable'."""
    of_deliverable = OutputFile(
        path="/a/b/c.py",
        name="code.py",
        mime_type="text/x-python",
        category="deliverable",
        source="artifact",
        task_id=1,
        artifact_id="sha256:abc",
    )
    of_intermediate = OutputFile(
        path="/a/b/c.md",
        name="research.md",
        mime_type="text/markdown",
        category="intermediate",
        source="artifact",
        task_id=2,
        artifact_id="sha256:def",
    )
    result = PydanTaskRunResult(
        objective="test",
        plan={},
        runtime_state=runtime_state,
        output_files=[of_deliverable, of_intermediate],
    )
    assert result.deliverables == [of_deliverable]
    assert len(result.deliverables) == 1


def test_run_result_intermediate_files_property(runtime_state):
    """PydanTaskRunResult.intermediate_files filters to category='intermediate'."""
    of_deliverable = OutputFile(
        path="/a/b/c.py",
        name="code.py",
        mime_type="text/x-python",
        category="deliverable",
        source="artifact",
        task_id=1,
        artifact_id="sha256:abc",
    )
    of_intermediate = OutputFile(
        path="/a/b/c.md",
        name="research.md",
        mime_type="text/markdown",
        category="intermediate",
        source="artifact",
        task_id=2,
        artifact_id="sha256:def",
    )
    result = PydanTaskRunResult(
        objective="test",
        plan={},
        runtime_state=runtime_state,
        output_files=[of_deliverable, of_intermediate],
    )
    assert result.intermediate_files == [of_intermediate]
    assert len(result.intermediate_files) == 1


def test_run_result_both_properties_empty(runtime_state):
    """When output_files is empty, both properties return empty lists."""
    result = PydanTaskRunResult(
        objective="test",
        plan={},
        runtime_state=runtime_state,
        output_files=[],
    )
    assert result.deliverables == []
    assert result.intermediate_files == []

