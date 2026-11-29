# Pydantask — Codebase Wiki

> Alpha orchestrator for building multi-step, self-correcting workflows on top of [Pydantic AI](https://ai.pydantic.dev/).
> Version: 0.1.0a6 | Python >=3.12 | License: Apache-2.0

## Table of Contents

- [Project Structure](#project-structure)
- [High-Level Architecture](#high-level-architecture)
- [Entry Point & Quickstart](#entry-point--quickstart)
- [Core Data Models](#core-data-models)
- [The PydanTask Orchestrator](#the-pydantask-orchestrator)
- [Control Loop](#control-loop)
- [Built-in Nodes](#built-in-nodes)
- [Capability System](#capability-system)
- [Scheduler](#scheduler)
- [Tools](#tools)
- [Checkpointing & Resume](#checkpointing--resume)
- [Tracing & Observability](#tracing--observability)
- [Memory Layer](#memory-layer)
- [Workflow YAML](#workflow-yaml)
- [Clean Code & Design Practices](#clean-code--design-practices)
- [Development Conventions](#development-conventions)

---

## Project Structure

```
src/
├── pydantask/
│   ├── agents/
│   │   ├── agent.py              # PydanTask orchestrator (~2316 lines)
│   │   ├── executor.py           # TaskExecutor — concurrent scheduling + single-task execution
│   │   ├── supervisor_tools.py   # SupervisorTools — DAG mutation tool factories
│   │   ├── critic_handler.py     # CriticHandler — QA result status transitions
│   │   ├── scheduler.py          # Scheduler — deterministic DAG state normalization
│   │   ├── factory.py            # Agent factory (minimal)
│   │   ├── prebuilt.py           # Placeholder (empty)
│   │   └── utils.py              # Agent utilities
│   ├── capabilities/
│   │   ├── runner_v2.py          # CapabilityRunner protocol + signature injection (enhanced)
│   │   ├── runner.py             # Legacy runner (simplified, no signature injection)
│   │   ├── introspection.py      # callable_input_schema, unwrap_callable, format_callable_inputs_for_prompt
│   │   └── results.py            # ok_result(), error_result() helper builders
│   ├── capability/               # Legacy (minimal)
│   │   └── __init__.py           # Empty
│   ├── capability.py             # Legacy alias
│   ├── manager/
│   │   ├── TaskManager.py        # TaskManager (minimal stub)
│   │   ├── __init__.py
│   │   └── checkpointer.py       # CheckpointEvent, CheckpointRecorder
│   ├── memory/
│   │   ├── __init__.py           # Exports MemoryLayer
│   │   ├── core.py               # MemoryLayer (SQLite-backed)
│   │   ├── schemas.py            # MemoryItem, Fact, SCHEMA_SQL
│   │   ├── embedder.py           # Hash/transformers embedding
│   │   └── tools.py              # ToolDef registry for memory tools
│   ├── models/
│   │   ├── __init__.py           # Explicit exports (19 models)
│   │   └── models.py             # All core data models (~807 lines)
│   ├── observe/
│   │   ├── __init__.py
│   │   └── tracing.py            # Multi-backend tracing
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── prompts.py            # Legacy prompts (~577 lines)
│   │   └── prompts_v2.py         # Current prompts (~750 lines)
│   ├── skills/                   # Skill stubs
│   │   ├── __init__.py
│   │   ├── coding/__init__.py
│   │   └── research/__init__.py
│   ├── specs/                    # Spec stubs
│   │   ├── __init__.py
│   │   └── base.py               # Empty
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── default_tools.py      # Core tools (think, scratch, file, fetch)
│   │   ├── artifact_tools.py     # Content-addressed artifact store
│   │   └── memory_tools.py       # Knowledge store tools
│   ├── backend/                  # Placeholder (empty)
│   │   └── __init__.py
│   ├── workflow/
│   │   └── yaml.py               # YAML workflow import & DAG validation
│   ├── example_usage.py          # Example usage snippet
│   └── __init__.py
├── example.py                    # Example usage
├── test.py
└── tmp/                          # Temp files
test/
├── test_agent.py                 # Agent tests
├── test_default_tools_filesystem.py
├── test_fetch_url_content_tool.py
└── test_workflow_yaml.py
docs/                             # MkDocs documentation
examples/                         # Example projects
```

---

## High-Level Architecture

Pydantask is a **supervisor-driven multi-agent orchestrator** that manages a dynamic task DAG (directed acyclic graph). A `PydanTask` instance coordinates four built-in capability nodes over shared mutable state.

The orchestrator is structured as a **composition of extracted sub-components** rather than a monolithic class:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         PydanTask                                        │
│                                                                          │
│  ┌──────────────────┐  ┌──────────────┐  ┌────────────┐  ┌───────────┐ │
│  │ SupervisorTools  │  │ TaskExecutor │  │ Scheduler  │  │CriticHandl│ │
│  │  (DAG mutation)  │  │(execution)   │  │ (determin- │  │ er (QA)  │ │
│  │                  │  │              │  │  istc)     │  │           │ │
│  │  add_task        │  │ execute      │  │ scheduler_ │  │ handle_   │ │
│  │  patch_task      │  │ execute_ready│  │ pass       │  │ critic_   │ │
│  │  cancel_task     │  │ _tasks       │  │ select_    │  │ result    │ │
│  │  mark_final_task │  │              │  │ final_     │  │           │ │
│  │  declare_output_ │  │              │  │ result     │  │           │ │
│  │  file            │  │              │  │            │  │           │ │
│  │  view_qa_report  │  │              │  │            │  │           │ │
│  │  update_task_    │  │              │  │            │  │           │ │
│  │  status          │  │              │  │            │  │           │ │
│  └────────┬─────────┘  └──────┬───────┘  └─────┬──────┘  └─────┬─────┘ │
│           │                   │                 │               │        │
│           └───────────────────┴─────────────────┴───────────────┘        │
│                                     │                                    │
│                                     ▼                                    │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │                    Sub-Agent Pool                                │    │
│  │                                                                  │    │
│  │  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │    │
│  │  │  Supervisor  │   │  Researcher  │   │   Producer   │        │    │
│  │  │  (DAG        │──▶│  (Web        │   │  (Synthesis) │        │    │
│  │  │   Architect) │   │   Search)    │   │              │        │    │
│  │  └──────────────┘   └──────────────┘   └──────────────┘        │    │
│  │        ▲                        │                        │     │    │
│  │        │                        ▼                        │     │    │
│  │        │             ┌──────────────┐                     │     │    │
│  │        │             │    Critic    │◀── (evaluates each  │     │    │
│  │        │             │    (QA)      │    task result)    │     │    │
│  │        │             └──────────────┘                     │     │    │
│  │        └─────────────────────┬────────────────────────────┘     │    │
│  └──────────────────────────────┼──────────────────────────────────┘    │
│                                 │                                       │
│                                 ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │  RuntimeState                                                │       │
│  │  - plan (dict[int, TaskItem])                                │       │
│  │  - objective                                                 │       │
│  │  - capability_registry                                       │       │
│  │  - document_store, knowledge_store                           │       │
│  │  - plan_lock (asyncio.Lock)                                  │       │
│  │  - checkpoint_recorder                                       │       │
│  │  - next_task_id, runtime_steps, tokens_used                  │       │
│  └──────────────────────────────────────────────────────────────┘       │
└──────────────────────────────────────────────────────────────────────────┘
```

The supervisor incrementally builds/patches the DAG. Ready tasks execute in parallel via `asyncio.TaskGroup`. Each task result flows through a critic for QA before the supervisor decides the next cycle.

### Single-Commit Planning with `create_plan`

Instead of calling `add_task()` repeatedly, the supervisor can now use `create_plan()` to commit a complete DAG atomically:

```python
await create_plan(
    tasks=[
        {
            "objective": "Research topic",
            "capability": "research_agent",
            "dependencies": [],
        },
        {
            "objective": "Write report",
            "capability": "producer_agent",
            "dependencies": [1],
        },
    ],
    reasoning="Research must complete before synthesis",
    final_task_id=2,
)
```

This tool validates the plan before committing:
- No cycles in dependencies
- All task IDs are unique
- All referenced dependencies exist in the plan
- Exactly one task is marked as final (if `final_task_id` is provided)

After `create_plan()` is called, `RuntimeState.planning_complete` is set to `True`. The supervisor then switches to orchestration mode where repair tools take priority:
1. `patch_task` — Fix failed tasks by refining objectives
2. `cancel_task` — Remove unworkable tasks; patch downstream to redirect deps
3. `add_task` — Only for genuinely new tasks not in the original plan (emergent needs)

The bootstrap prompt encourages `create_plan()` over incremental `add_task()` calls.

## Entry Point & Quickstart

```python
from pydantask.agents import PydanTask
import asyncio

async def main():
    orchestrator = PydanTask(
        objective="Your goal here",
        model="gpt-5.2",                   # or "openai:...", "anthropic:...", or Model instance
        max_steps=20,
        max_steps_no_progress=5,
        default_capabilities_enabled=True,  # Enables research/worker/producer agents
        trace=False,
        checkpoint=False,
        checkpoint_dir=None,                # Optional; auto-created under _checkpoint/ if omitted
        resume_from_checkpoint=False,
        verbose_logging=False,
        output_dir=None,                    # Deprecated. Files are no longer copied to output_dir.
        supervisor_context=None,            # Optional domain context injected into supervisor prompt
        critic_context=None,                # Optional domain context injected into critic prompt
    )
    result = await orchestrator.run()
    print(result.final_result.detailed_output if result.final_result else result.errors)

asyncio.run(main())
```

Async context manager support:

```python
async with PydanTask(objective="...") as orchestrator:
    result = await orchestrator.run()
# aclose() is called automatically, flushing tracing and closing HTTP client
```

Environment:
- `OPENAI_API_KEY` — required
- `TAVILY_API_KEY` — optional; if absent the researcher falls back to DuckDuckGo

## Core Data Models

All in `src/pydantask/models/models.py` (~807 lines), exported via `src/pydantask/models/__init__.py`.

### Task Lifecycle

| Model | Purpose |
|---|---|
| `TaskStatus` | Enum: `PENDING` → `READY` → `RUNNING` → `NEEDS_REVIEW` → `COMPLETED` / `RERUN` / `FAILED` / `ERRORED` / `CANCELLED`. |
| `TaskItem` | One sub-task in the DAG. Tracks `task_id`, `overall_objective`, `sub_task_objective`, `capability`, `status`, `result`, `is_final`, `attempt_count`/`max_attempts`, `parameters`, `task_feedback`, `iteration_history`, `metadata`, `time_scope`. Has `latest_output` property. |
| `TaskResult` | Canonical output from any worker. Fields: `task_id`, `status`, `summary`, `detailed_output` (inline for ≤16KB, `artifact://` pointer for larger), `notes`, `sources` (list of `SourceRef`), `artifacts` (list of `ArtifactRef`), `data`, `error_msg`, `metadata`. |
| `TaskQAResult` | Critic evaluation: `task_id`, `reasoning`, `passed`, `task_feedback`. |
| `SupervisorDecision` | Output of the supervisor: `reasoning`, `tasks_to_execute`, `feedback_to_subagents`, `all_tasks_completed`. |
| `Plan` | Planner output: `reasoning_steps` + `list[TaskItem]`. |
| `TaskRunDeps` | Runtime context passed to sub-agents: `runtime_state` + `task`. |

### Runtime & Infrastructure

| Model | Purpose |
|---|---|
| `RuntimeState` | Shared mutable state passed between agents. Holds `plan`, `objective`, `capability_registry`, `completed_steps`, `next_task_id`, `runtime_steps`, `tokens_used`, `task_queue`, `knowledge_store`, `document_store`, `plan_lock`, `checkpoint_recorder`, `planning_complete`. Includes delegation methods `record_event()` and `record_task_status_event()`. `planning_complete` indicates whether planning phase is done (set by `create_plan`). |
| `CapabilityDescription` | Metadata + implementation for a capability node. Fields: `name`, `description`, `tool_func`, `input_schema` (optional Pydantic model class). |
| `PydanTaskRunResult` | Return type of `PydanTask.run()`: wraps `objective`, `final_result`, `plan`, `runtime_state`, `errors`, `output_files`. |
| `OutputFile` | Metadata record for a file produced during a run. Fields: `path` (checkpoint artifact path), `name`, `mime_type`, `category` ("deliverable" or "intermediate"), `source` ("artifact" or "workspace"), `task_id`, `artifact_id`. |

### References

| Model | Purpose |
|---|---|
| `SourceRef` | Structured citation with `id`, `kind`, `title`, `url`, `path`, `snippet`, `accessed_at`, `metadata`. |
| `ArtifactRef` | Content-addressed reference to stored artifact with `artifact_id` (sha256), `uri`, `name`, `mime_type`, `size_bytes`, `sha256`, `created_at`, `preview`. |
| `KnowledgeRecord` | Logical record of a knowledge artifact with `id`, `path`, `task_ids`, `summary`, `source_task_ids`, `created_at`, `metadata`. |

### Planning & Configuration

| Model | Purpose |
|---|---|
| `SubAgentInstruction` | Helper for passing structured instructions to sub-agents. |
| `TaskSpec` | Specification for a planned task (researcher/writer/synthesizer). |
| `WorkflowTaskConfig` | Strict YAML task config (extra="forbid") — converts to `TaskItem`. |
| `WorkflowYamlConfig` | Top-level YAML config with objective + ordered tasks list. Converts to `Plan`. |
| `TracingBackend` | Enum: `LANGFUSE`, `LOGFIRE`, `LANGSMITH`, `NONE`. |

## The PydanTask Orchestrator

`src/pydantask/agents/agent.py` (~2316 lines). The orchestrator composes four extracted sub-components:

### Constructor (`__init__`)

Initializes:
1. **Model** — resolves provider-prefixed strings (`"openai:..."`, `"anthropic:..."`, `"openai_compat:..."`, `"openrouter:..."`) or accepts a `pydantic_ai.Model` instance. Wraps the HTTP client with `AsyncTenacityTransport` for retry on rate limits/transient errors. Default model is `"gpt-5.2"`.
2. **SupervisorTools** (`_supervisor_tools`) — `SupervisorTools` class instance wrapping `add_task`, `patch_task`, `cancel_task`, `mark_final_task`, `update_task_status`, `view_qa_report`, `declare_output_file`, `create_plan`. Registered with the supervisor agent via `_default_supervisor_tools()` (tool set depends on `planning_mode`). Includes `RUNNING` guard — `update_task_status` rejects setting a task to `RUNNING`; only the executor can claim tasks.
3. **Researcher agent** (`_researcher_agent`) — web research with Tavily/DuckDuckGo + scratch notes + artifacts. Created in `_setup_default_capabilities()`.
4. **Producer agent** — final synthesis. No web search; relies on `list_completed_tasks` and `get_task_result`.
5. **General worker agent** — general-purpose task execution (analysis, summarization, etc.).
6. **Critic agent** (`_critic_agent`) — QA evaluator with `output_type=TaskQAResult`. Tools: `get_current_datetime`, `think_tool`, `get_task_result`, `list_artifacts`, `get_artifact`.
7. **TaskExecutor** (`_executor`) — handles concurrent task scheduling, single-task execution with context overflow retry, output coercion, token usage tracking.
8. **Scheduler** (`_scheduler`) — deterministic DAG state normalization.
9. **CriticHandler** (`_critic_handler`) — applies critic QA verdicts and auto-declares output files. Accepts `set_output_file_cb` callback invoked when a task passes QA — checks explicit metadata, task artifacts, and regex-extracted file names from task objectives.
10. **Capability registry** — built-in capabilities (`research_agent`, `worker_agent`, `producer_agent`) + user-supplied ones.
11. **Checkpoint recorder** — if `checkpoint=True`, initializes `CheckpointRecorder` writing to `checkpoint_path/events.jsonl` and `summaries.jsonl`.

### Constructor Parameters

| Parameter | Type | Default | Purpose |
|---|---|---|---|
| `objective` | `str` | (required) | Overall goal |
| `model` | `str \| Model` | `"gpt-5.2"` | Model identifier or instance |
| `default_capabilities_enabled` | `bool` | `False` | Register built-in capabilities |
| `custom_supervisor` | `Agent \| None` | `None` | Custom supervisor agent |
| `max_steps` | `int` | `20` | Max control-loop iterations |
| `max_steps_no_progress` | `int` | `5` | Consecutive no-progress cycles before abort |
| `max_concurrent_tasks` | `int` | `4` | Max parallel tasks per iteration |
| `set_token_budget` | `int \| None` | `None` | Global token budget |
| `capabilities` | `list[CapabilityDescription] \| None` | `None` | Additional capabilities |
| `trace` | `bool` | `False` | Enable tracing |
| `checkpoint` | `bool` | `False` | Enable event-sourced checkpointing |
| `checkpoint_dir` | `Path \| str \| None` | `None` | Checkpoint directory |
| `resume_from_checkpoint` | `bool` | `False` | Replay from existing checkpoint |
| `verbose_logging` | `bool` | `False` | Richer debug logging |
| `output_dir` | `Path \| str \| None` | `None` | Deprecated. Files are no longer copied. Use `PydanTaskRunResult.output_files` for metadata. |
| `supervisor_context` | `str \| None` | `None` | Domain context injected into supervisor prompt |
| `critic_context` | `str \| None` | `None` | Domain context injected into critic prompt |

### Key Methods

| Method | Role | Delegates To |
|---|---|---|
| `run()` | Main control loop (see [Control Loop](#control-loop)). | — |
| `execute()` | Runs a single task's capability, coerces output to `TaskResult`, handles context overflow retries. | `TaskExecutor.execute` |
| `_execute_ready_tasks()` | Claims READY tasks under `_plan_lock`, executes them in parallel via `TaskGroup`. | `TaskExecutor._execute_ready_tasks` |
| `add_task()` / `patch_task()` / `cancel_task()` | Supervisor tools for DAG mutation. | `SupervisorTools` |
| `mark_final_task()` | Sets exactly one task as `is_final=True`. | `SupervisorTools` |
| `update_task_status()` | Transitions a task between states (except `RUNNING` — only the executor can claim tasks). | `SupervisorTools` |
| `view_qa_report()` | Returns full serialized QA report for a task. | `SupervisorTools` |
| `declare_output_file()` | Marks a completed task's result as a file to export. | `SupervisorTools` |
| `_scheduler_pass()` | Deterministic readiness propagation. | `Scheduler.scheduler_pass` |
| `_select_final_result()` | Deterministic final output selection. | `Scheduler.select_final_result` |
| `consult_capability()` | Agent-to-agent bounded consult tool (max 1200 tokens, no tool calls). | — |
| `handle_critic_result()` | Applies critic QA: `passed` → COMPLETED, `failed` + retries → RERUN, `failed` + exhausted → FAILED. | `CriticHandler.handle_critic_result` |
| `_cascade_cancellations()` | Transitively cancels downstream tasks when an upstream is CANCELLED. | `Scheduler.cascade_cancellations` |
| `aclose()` | Flushes tracing and closes HTTP client. | — |
| `__aenter__` / `__aexit__` | Async context manager support. | — |

### Output Coercion (`_coerce_output_to_task_result`)

Normalizes arbitrary capability outputs into `TaskResult`:
- `TaskResult` → returned as-is (task_id corrected if needed).
- `None` → `TaskResult` with `ERRORED` status.
- `BaseModel` → serialized to JSON; if ≥16KB, stored as artifact with `artifact://` pointer.
- `dict/list` → JSON-serialized; if ≥16KB, stored as artifact.
- `str/Path/list of paths` → text content; files referenced are ingested into the artifact store (only files under `./tmp/` and checkpoint directory are allowed — security via root allowlisting). Size ≥16KB → stored as artifact.

### Size Threshold

`ARTIFACT_INLINE_THRESHOLD = 16_000` — outputs below this stay inline in `detailed_output`; above this are persisted to the artifact store and `detailed_output` becomes an `artifact://` pointer.

## Control Loop

The main loop in `run()` runs for at most `max_steps` iterations:

1. **Token budget check** — abort if global budget exceeded.
2. **Scheduler pass** — `_scheduler_pass()` normalizes readiness and self-heals. Report injected into next supervisor prompt.
3. **Supervisor call** — formats the prompt (objective + status board + capabilities + scheduler notes) and calls the supervisor agent. On first step (empty plan), injects `BOOTSTRAP_INSTRUCT` (encourages `create_plan` for atomic planning); otherwise `ORCHESTRATION_INSTRUCT` (emphasizes repair tools: `patch_task` → `cancel_task` → `add_task`).
4. **Completion check** — validates invariants: exactly one `is_final=True` task, COMPLETED with a result. Overrides if invariants fail (treated as no-progress cycle).
5. **Execute tasks** — `_execute_ready_tasks()` runs supervisor-selected READY tasks in parallel via `TaskGroup`.
6. **Critic evaluation** — for each result, runs the critic agent. `handle_critic_result()` applies the verdict: `passed` → COMPLETED; `failed` + retries < max → RERUN (feedback appended to `sub_task_objective`); `failed` + max → FAILED.
7. **Checkpoint** — if enabled, persists state summary.
8. **No-progress guardrail** — 3 consecutive cycles with no executed tasks → abort with deadlock report.

## Built-in Nodes

All are `pydantic_ai.Agent` instances sharing the same model. All agents use prompt caching (`"cache_prompt": True`, `"slot_id": -1`).

### Supervisor (DAG Architect)

- **Role**: Plans the initial DAG, decides which tasks to run next, patches/cancels tasks, declares completion.
- **System prompt**: `COMPRESSED_SUPER_PROMPT` optionally injected with `supervisor_context` via `_inject_context()`.
- **Key tools**: `create_plan`, `add_task`, `patch_task`, `cancel_task`, `mark_final_task`, `update_task_status`, `view_qa_report`, `declare_output_file`, `think_tool`, `get_current_datetime`.
- **Tool set depends on `planning_mode`**:
  - `"fixed"`: base tools only (update_status, cancel, view_qa_report) — no add/patch/create_plan.
  - Default (`"llm"`): all tools including mutating ones.
- **Repair protocol** (after `create_plan`):
  1. `patch_task` — Fix failed tasks by refining objectives, incorporating critic feedback.
  2. `cancel_task` — Remove unworkable tasks; patch downstream to redirect dependencies.
  3. `add_task` — Only for genuinely new tasks not anticipated in the original plan.

### Researcher

- **Role**: Web research with structured citation.
- **Tools**: Tavily/DuckDuckGo search, `think_tool`, `append_scratch_note`, `read_scratch_notes`, `get_current_datetime`, artifacts (`put_artifact`, `get_artifact`, `list_artifacts`, `attach_artifact_to_result`), `consult_capability`.
- **System prompt**: `COMPRESSED_RESEARCH_SYS_PROMPT`.
- **Output**: `TaskResult` with `sources` populated as `SourceRef` objects.

### Producer

- **Role**: Final synthesis from completed task outputs.
- **Constraint**: No web search. Must rely solely on `list_completed_tasks` and `get_task_result`.
- **System prompt**: `COMPRESSED_PRODUCER_SYS_PROMPT`.
- **Tools**: `list_completed_tasks`, `get_task_result`, artifacts, `think_tool`.

### General Worker

- **Role**: General-purpose task execution (analysis, summarization, document editing, code/log interpretation).
- **System prompt**: `COMPRESSED_WORKER_SYS_PROMPT`.
- **Tools**: `list_completed_tasks`, `get_task_result`, artifacts (`put_artifact`, `get_artifact`, `list_artifacts`, `attach_artifact_to_result`), `think_tool`, `append_scratch_note`, `read_scratch_notes`, `get_current_datetime`.

### Critic (QA Evaluator)

- **Role**: Evaluates each worker output against the sub-task objective.
- **System prompt**: `COMPRESSED_CRITIC_SYS_PROMPT` optionally injected with `critic_context`.
- **Prompt construction**: `_format_critic_input_prompt()` — instructs critic to call `get_task_result` and `get_artifact` for full evidence before judging.
- **Key tools**: `get_current_datetime`, `think_tool`, `get_task_result`, `list_artifacts`, `get_artifact`.
- **Output**: `TaskQAResult` with `passed`, `reasoning`, `task_feedback`.
- **Decision flow**: `passed` → `COMPLETED`; `failed` + retries < max → `RERUN` (feedback appended to `sub_task_objective`); `failed` + max → `FAILED`.

## Capability System

The capability system lets users register arbitrary DAG nodes as callable capabilities.

### CapabilityDescription

```python
CapabilityDescription(
    name="my_agent",           # Used in TaskItem.capability
    description="What it does",
    tool_func=<agent or callable>,  # pydantic_ai.Agent or wrapped function
    input_schema=None,         # Optional Pydantic model class for structured input
)
```

### Runner Wrappers (`capabilities/runner_v2.py`)

`as_runner(obj)` normalizes any input into a `CapabilityRunner[T]` protocol:

| Input type | Runner | Behavior |
|---|---|---|
| `pydantic_ai.Agent` | `AgentRunner` | Calls `agent.run(prompt, deps, usage_limits)`. |
| Async callable | `AsyncFuncRunner` | Inspects signature, injects `prompt`/`deps`/`task`/`runtime_state`/`usage_limits` + `TaskItem.parameters`. |
| Sync callable | `SyncFuncRunner` | Same injection, runs via `asyncio.to_thread`. |
| Already a runner | Pass-through | Objects with a `.run(...)` method (callable=False). |

`is_async_callable()` handles `async` functions, `partial` wrappers, and callable classes with async `__call__`.

### Signature Injection (`capabilities/runner_v2.py`)

For callable capabilities, `_build_injected_call()` maps function parameters to runtime values:

1. **Named injection**: `prompt`, `text`, `input`, `question`, `query` → task prompt string.
2. **Context injection**: `deps`, `task_deps` → `TaskRunDeps`; `runtime_state`, `state`, `runtime` → `RuntimeState`.
3. **Task injection**: `task`, `step` → `TaskItem`.
4. **Limits injection**: `usage_limits`, `limits` → `UsageLimits`.
5. **Parameters passthrough**: `parameters`, `params`, `task_parameters` → `TaskItem.parameters` dict.
6. **Annotation-based**: matches type hints (`TaskRunDeps`, `RuntimeState`, `TaskItem`, `UsageLimits`).
7. **\*\*kwargs**: any remaining `TaskItem.parameters` keys are forwarded.

If a required parameter cannot be resolved, a `TypeError` is raised with a helpful message listing available parameter keys.

### Legacy Runner (`capabilities/runner.py`)

Simplified runner that does NOT perform signature injection. Async/sync callables are invoked as `func(prompt, deps)`. Kept for backwards compatibility.

### Helper Builders (`capabilities/results.py`)

- `ok_result(task, summary, detailed_output, data, artifacts, metadata)` → `TaskResult` with `COMPLETED` status.
- `error_result(task, error_msg, summary, detailed_output, data, metadata)` → `TaskResult` with `ERRORED` status.
- `model_to_data(model)` → JSON-safe dict from Pydantic model.

### Callable Input Schema (`capabilities/introspection.py`)

- `callable_input_schema(func)` introspects a function's signature to produce a JSON-schema-like dict showing required/optional parameters. Excludes injected parameter names.
- `format_callable_inputs_for_prompt(schema, max_items=8)` formats the schema into a compact prompt string for the supervisor.
- `unwrap_callable(tool_func)` recovers the original callable from runner wrappers.
- `INJECTED_PARAM_NAMES` — set of parameter names the runtime injects automatically.

## Scheduler

`Scheduler` class (`agents/scheduler.py`, ~428 lines) — deterministic, non-LLM pass that runs each cycle:

1. **Unknown capability detection** — marks tasks with unrecognized `capability` as ERRORED.
2. **Callable parameter self-heal** — for callable capabilities, checks `TaskItem.parameters` for required args. If a task was previously errored for missing params and the supervisor has since patched them, promotes back to READY (if deps are satisfied).
3. **Missing parameter erroring** — if required parameters are still missing, transitions PENDING/READY/RERUN tasks to ERRORED.
4. **Dependency propagation** — PENDING → READY when all deps are COMPLETED; READY → PENDING if deps are no longer met.
5. **Cancellation cascade** — transitively marks downstream tasks as CANCELLED when an upstream is CANCELLED.

The scheduler also respects the `planning_complete` flag on `RuntimeState`:
- When `False`: Supervisor receives `BOOTSTRAP_INSTRUCT` to build initial plan.
- When `True`: Supervisor receives `ORCHESTRATION_INSTRUCT` to execute and repair.

Additional static/instance methods:
- `is_terminal_status(status)` — `COMPLETED`, `FAILED`, or `CANCELLED` (ERRORED is intentionally non-terminal).
- `dependencies_satisfied(step, ctx)` — all deps are COMPLETED.
- `select_final_result(runtime_state)` — deterministic: `is_final=True` → has detail → producer_agent → newest.
- `build_deadlock_report(runtime_state, decision)` — explains why no tasks ran.
- `apply_seed_plan(runtime_state, seed_plan)` — validates and applies a `Plan`.

## Tools

### Default Tools (`tools/default_tools.py`)

| Tool | Purpose |
|---|---|
| `think_tool` | Private scratchpad for agent reasoning (returns empty string, no side effects). |
| `ask_user` | Prompts the user for input (blocking call via `asyncio.to_thread`). |
| `append_scratch_note` / `read_scratch_notes` | In-memory scratchpad per task, checkpointed. |
| `get_current_datetime` | Returns ISO-8601 current time. |
| `write_to_file_system` / `read_from_file_system` / `delete_from_file_system` | Filesystem tools (NOT enabled by default — orchestrator is in-memory focused). |
| `list_documents` | Lists documents in `RuntimeState.document_store`. |
| `list_completed_tasks` / `get_task_result` | Cross-agent task result inspection. |
| `save_task_context` / `read_task_context` | Task-scoped file storage with convention `task-{id}-{kind}.md`. |
| `fetch_url_content` | Lightweight URL fetcher with SSRF protection, content-type gating, byte cap, truncation. |

### Artifact Tools (`tools/artifact_tools.py`)

Content-addressed file store (sha256) for durable, resumable artifact storage:

| Tool | Purpose |
|---|---|
| `put_artifact` | Store content; returns `ArtifactRef` JSON (id + uri). Auto-detects text vs base64-encoded binary. |
| `get_artifact` | Read artifact by id or uri (bounded to `max_chars`). Returns binary artifacts as a message. |
| `list_artifacts` | List artifacts recorded on a task's metadata. |
| `attach_artifact_to_result` | Stage an `ArtifactRef` in `task.metadata["result_artifacts"]` for automatic merge into `TaskResult.artifacts`. |
| `store_file_as_artifact` | Internal: ingest a host-side file into the artifact store. |

**Auto-detection for binary content**: `put_artifact` automatically detects whether content is text (UTF-8) or base64-encoded binary. If the content decodes as valid base64 AND the result is NOT valid UTF-8, it's treated as binary content.

**Artifact collection flow**: Agents use `put_artifact` to store files (written to checkpoint directory's `artifacts/`). At run end, `_collect_output_files()` scans all tasks' artifact metadata and returns `OutputFile` records with checkpoint paths and `deliverable`/`intermediate` categories. Files are **not** copied — the user is expected to read or copy them from the checkpoint store using the returned paths.

Artifact root: checkpoint directory's `artifacts/` subfolder when checkpointing is enabled; otherwise falls back to `tools/tmp_files/artifacts/`.

### Memory Tools (`tools/memory_tools.py`)

Thin wrappers around `MemoryLayer` for `list_knowledge` / `get_knowledge` on the `RuntimeState.knowledge_store`.

## Checkpointing & Resume

Event-sourced durability via append-only JSONL log:

- **CheckpointRecorder** (`manager/checkpointer.py`): Writes `events.jsonl` and `summaries.jsonl` to the checkpoint directory. Uses `asyncio.Lock` for thread safety.
- **Event types**: `task_added`, `task_patched`, `task_status_updated`, `task_result`, `task_metadata_appended`, `scratch_note_appended`, `supervisor_decision`, `critic_feedback`, `final_task_set`, `plan_created`.
- **Resume**: `_replay_checkpoint()` replays all events to reconstruct `RuntimeState`. `_apply_event()` is a typed dispatcher for each event type.
- **Task result persistence**: `_record_task_result()` stores the full `TaskResult` as JSON. Large results are already stored as artifacts with `artifact://` pointers in `detailed_output`, so they are fully replayable from the JSONL + artifact store.

### Checkpoint Replay Events

| Event Type | Effect on Replay |
|---|---|
| `task_added` | Creates `TaskItem`, updates `next_task_id` |
| `task_patched` | Updates `sub_task_objective`, `dependencies`, `capability`, `parameters`, `is_final` |
| `final_task_set` | Enforces at-most-one `is_final=True` invariant |
| `task_status_updated` | Sets `status`, `error_msg`, appends to `status_history` |
| `task_result` | Restores `TaskResult` (inline JSON or `artifact://` pointer) |
| `task_metadata_appended` | Merges into task metadata (list append, string concat, or replacement) |
| `scratch_note_appended` | Concatenates to task's `scratch_notes` |
| `critic_feedback` | Restores `TaskQAResult` and `attempt_count` |
| `plan_created` | Replays full DAG from `tasks` list, enforces at-most-one final, sets `planning_complete=True` |

## Tracing & Observability

Multi-backend tracing (`observe/tracing.py`):

| Backend | Env vars | Decorator |
|---|---|---|
| Langfuse | `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` | `@observe(name=...)` |
| Logfire | `LOGFIRE_API_KEY` | `with logfire.span(name)` |
| LangSmith | `LANGCHAIN_API_KEY` / `LANGSMITH_API_KEY` | `@traceable(name=...)` |
| None | (default) | No-op |

`autodetect_tracing_backend()` picks the first available. `@traced()` decorator routes to the active backend. `flush_tracing()` ensures events are sent before process exit.

## Memory Layer

`memory/` module provides a pluggable long-term memory system for orchestrator runs:

### MemoryLayer (`memory/core.py`)

SQLite-backed with three memory types:
- **Episodic**: Events, experiences
- **Semantic**: Facts, knowledge
- **Procedural**: How-to's, processes

Key methods: `store()`, `search()` (semantic similarity), `get_recent()`, `store_fact()`, `get_facts()`, `build_context()`, `delete()`, `count()`.

### Embedder (`memory/embedder.py`)

Falls back from `sentence-transformers` (MiniLM-L6-v2, 384-dim) to a deterministic hash-based bag-of-words embedding (256-dim, MD5-based) when no real model is installed. `DIM = 256`.

### Memory Tools (`memory/tools.py`)

8 tool definitions with `ToolDef` registry: `memory_store`, `memory_search`, `memory_recent`, `memory_fact_set`, `memory_fact_get`, `memory_context`, `memory_delete`, `memory_stats`. `register_tools(mem)` returns a `{name: callable}` dict.

## Workflow YAML

`workflow/yaml.py` provides `import_yaml_workflow(path, auto_mark_final=True)` to load pre-defined DAGs from YAML files.

- Validates against `WorkflowYamlConfig` (strict schema, `extra='forbid'`).
- Runs DAG validation: unique IDs, no self-dependencies, cycle detection via DFS.
- Auto-marks the highest task_id as `is_final=True` if not set (when `auto_mark_final=True`).
- Converts to canonical `Plan` for use as `seed_plan` in `PydanTask`.

---

## Clean Code & Design Practices

> **MANDATORY:** Any agent — LLM agent, sub-agent, or AI coding assistant — contributing to or modifying this codebase MUST adhere to the standards below. These are non-negotiable defaults. If you are unsure, ask.

### Guiding Principles

| Principle | Practice |
|---|---|
| **SOLID** | Single Responsibility, Open/Closed, Liskov Substitution, Interface Segregation, Dependency Inversion. |
| **DRY** | No copied logic. Extract repeated patterns into named, tested functions. |
| **KISS** | Prefer the simplest solution that works. Avoid abstractions until repetition proves they are necessary. |
| **YAGNI** | Do not build for hypothetical future needs. |
| **Fail Fast** | Validate inputs at boundaries. Raise clear, typed errors early. |
| **Immutability First** | Prefer immutable data structures and pure functions. Mutable state should be explicit, localized, and documented. |

### Naming & Readability

- **Variables**: `snake_case`, descriptive, noun-phrases.
- **Functions**: `snake_case`, verb-phrases.
- **Classes**: `PascalCase`, noun-phrases.
- **Constants**: `UPPER_SNAKE_CASE`.
- **Private**: Leading underscore — `_internal_method()`.
- **Type hints on every function signature**.
- **Comments explain *why*, not *what***.

### Function Design

- **Max 4 levels of nesting**. Extract a function if deeper.
- **Max 10 parameters**. Pack into a dataclass or config object if exceeded.
- **Single exit point** is a guideline. Early returns preferred over flag variables.
- **Functions should fit on one screen** (~30-40 lines). Longer = extract.
- **Prefer composition over inheritance**. Use protocols (`Protocol[T]`) for interfaces.

### Module & File Design

- **Single responsibility per file**.
- **Max 300 lines per file** (excluding auto-generated code, type stubs, and test files).
- **Imports ordered**: stdlib → third-party → local. Grouped with blank lines.
- **No circular imports**.
- **`__init__.py` files are public API surface**, not implementation details.

### Error Handling

- **Specific over generic**. Include enough information to diagnose.
- **Never `except Exception:` without re-raising or logging**.
- **Use Pydantic `Field(description=...)`** for all model fields.
- **Log at appropriate levels**: `logger.info()`, `logger.warning()`, `logger.error()`. Never `print()`.

### Type Safety

- **`from __future__ import annotations`** at the top of every new file.
- **No `Any` unless unavoidable**.
- **Use `Optional[T]` (or `T \| None`) explicitly**.
- **Prefer `Literal` over string magic**.
- **Use `Protocol` for structural subtyping**.

### Testing

| Rule | Detail |
|---|---|
| **Tests are first-class code** | Same quality standards as production code. |
| **One assert per test** (mostly) | Multiple asserts fine for a single atomic outcome. |
| **Test names are sentences** | Read like a spec. |
| **Arrange / Act / Assert** | Clearly separated blocks. |
| **Mock at boundaries** | Mock I/O, not pure logic. |
| **No network in unit tests** | All external calls must be patched. |
| **Test files mirror source** | `src/pydantask/agents/agent.py` → `test/test_agent.py`. |

```bash
pytest                    # Run all tests
pytest --cov=src/pydantask --cov-report=term-missing
pytest test/test_agent.py -v
```

### Documentation

| Rule | Detail |
|---|---|
| **Docstrings on every public function/class** | Google or NumPy style. |
| **CLAUDE.md is the developer wiki** | Any AI agent or human developer should be able to understand and navigate the codebase from this file alone. |

#### Docstring Template

```python
async def my_function(
    param: str,
    optional_param: int = 42,
) -> dict[str, Any]:
    """One-line summary of what this does.

    Longer description if needed. Explains the *why*, not the *what*.

    Args:
        param: Description of param.
        optional_param: Description with default.

    Returns:
        Description of return value.

    Raises:
        ValueError: When param is empty.
    """
```

### Agent-Specific Requirements

> Any agent — whether a `pydantic_ai.Agent` sub-agent, an AI coding assistant, or an autonomous agent contributing code — MUST follow these rules:

1. **No silent failures**. Every agent output path must handle errors explicitly.
2. **Structured outputs**. All agent outputs conform to Pydantic models.
3. **Tool contracts are contracts**. Documented, type-hinted, and validated.
4. **Context budget awareness**. Use `max_chars`, pagination, and artifact references.
5. **Checkpoint progress**. Call `append_scratch_note()` to save state.
6. **No unbounded loops**. Every agent has a tool call limit.
7. **Citation integrity**. Research agents must never invent sources.
8. **Deterministic fallbacks**. If an LLM call fails, fall back to cached state or structured error.

---

## Development Conventions

### Extracted Component Architecture

The `PydanTask` class delegates to four extracted components for testability and separation of concerns:

| Component | File | Responsibility |
|---|---|---|
| `TaskExecutor` | `agents/executor.py` | Concurrent task scheduling, single-task execution, output coercion, token tracking, context overflow handling |
| `SupervisorTools` | `agents/supervisor_tools.py` | DAG mutation tools (`add_task`, `patch_task`, `cancel_task`, `mark_final_task`, `declare_output_file`, `update_task_status`, `view_qa_report`, `create_plan`). Also includes `RUNNING` guard — `update_task_status` rejects setting a task to `RUNNING`; only the executor can claim tasks. |
| `Scheduler` | `agents/scheduler.py` | Deterministic DAG normalization, dependency propagation, deadlock detection, result selection, cancellation cascading |
| `CriticHandler` | `agents/critic_handler.py` | QA verdict application, status transitions, checkpoint event emission. Also auto-declares output files when a task passes QA (`set_output_file_cb` callback checks explicit metadata, task artifacts, and regex-extracted file names from task objectives). |

Each component receives a `context_resolver` callable and checkpoint delegation callbacks, keeping them independent of `PydanTask`'s internal structure while retaining access to shared state at call time.

### Adding a new capability node

1. Create a `pydantic_ai.Agent` with appropriate `system_prompt`, `tools`, `deps_type=TaskRunDeps`, `output_type=TaskResult`.
2. Wrap with `CapabilityDescription(name="...", description="...", tool_func=...)`.
3. If it's a plain callable (not an Agent), wrap with `as_runner(func)` — the signature injection will auto-map parameters.
4. Pass to `PydanTask(capabilities=[...])`.

### Adding a new tool

1. Define an `async def tool(ctx: RunContext[RuntimeState], ...)` or `async def tool(prompt: str, deps: TaskRunDeps, ...)` function.
2. Add to the relevant agent's `tools=[]` list.
3. If it writes files, use `put_artifact`/`get_artifact` for content-addressed storage rather than raw paths.

### Prompt engineering

- Prefer `COMPRESSED_*` variants for production (shorter context, fewer tokens).
- Full variants (`*_SYS_PROMPT`) exist for readability during development.
- Supervisor prompts use `SUPERVISOR_INPUT_PROMPT.format(...)` with dynamic `plan_display` and `agent_display`.
- Domain context injection via `supervisor_context` / `critic_context` constructor parameters.
- Prompt caching enabled for supervisor and critic agents.

### Concurrency model

- `_plan_lock` (stored in `RuntimeState.plan_lock`) protects all plan mutations (task claiming, status updates, DAG edits).
- `_execute_ready_tasks` uses `asyncio.TaskGroup` for parallel execution of independent tasks.
- Critical sections are kept minimal to avoid contention.
- `max_concurrent_tasks` limits parallelism per iteration.

### Error handling

- Context overflow: detected via `TaskExecutor._is_context_limit_error()`, triggers a retry with a compressed resume prompt including scratch notes as checkpoint (up to 2 retry attempts).
- Token budget: checked at top of each loop iteration.
- No-progress guardrail: 3 consecutive cycles without executed tasks → abort with deadlock report.
- Max attempts per task: critic-driven; exceeded → `FAILED` status.
- Output coercion: handles `None`, `BaseModel`, `dict/list`, `str/Path` uniformly.

### Model provider resolution

| Provider | Prefix | Example |
|---|---|---|
| OpenAI (default) | Bare string or `openai:` | `"gpt-5.2"` or `"openai:gpt-4.1-mini"` |
| OpenAI-compatible | `openai_compat:` | `"openai_compat:local-model"` |
| OpenRouter | `openrouter:` | `"openrouter:model"` |
| Anthropic | `anthropic:` | `"anthropic:claude-sonnet-4-5"` |
| Custom | `Model` instance | `AnthropicModel("...")` |

### Output Export

Output handling:
- `_collect_output_files()`: scans all tasks' artifacts, assigns `deliverable`/`intermediate` categories, and returns `OutputFile` records with checkpoint paths. No files are copied.
- `PydanTaskRunResult.output_files` contains `OutputFile` metadata records for all produced artifacts.
- Name collisions are resolved with numeric suffixes.

### Auto-declare Output Files

Even if the supervisor forgets to call `declare_output_file`, completed tasks are **auto-declared** for export:

1. **Explicit metadata** — if the supervisor set `metadata["output_file"]` on the task during planning.
2. **Artifacts** — if the agent used `put_artifact()` + `attach_artifact_to_result()`, the artifact name is extracted.
3. **Objective extraction** — a regex pattern matches file names in task objectives (e.g. "write trainer.py" → `trainer.py`).

Auto-declaration happens in `CriticHandler.handle_critic_result()` right when a task passes QA and becomes `COMPLETED`. It sets `task.metadata["output_files"]` for reference. The `_collect_output_files()` method categorizes all artifacts based on the `deliverable` metadata flag (set by `create_plan` or `mark_final_task`). Duplicate declarations are avoided.
