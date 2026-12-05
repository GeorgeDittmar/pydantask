# Pydantask — Agent Roadmap

> Alpha orchestrator for building multi-step, self-correcting workflows on top of [Pydantic AI](https://ai.pydantic.dev/).
> Version 0.1.0a7 | Python >=3.12 | Apache-2.0

Concise navigation doc, verified against the code. Line counts and coverage
numbers were measured 2026-12-04; treat all numbers as approximate over time.

---

## Engineering Rules (non-negotiable)

### Write like a lazy senior engineer

Every line of code you write should read like it was written by someone who
knows the simplest thing that works is the best thing:

- **Least code wins.** No abstractions, wrappers, options, or "for later"
  flexibility nobody asked for. If a one-liner works, write a one-liner.
- **Reuse before writing.** Check the codebase for an existing helper,
  component, or pattern before creating anything new. The stdlib beats a
  dependency; an installed dependency beats a new one.
- **Delete beats add.** If a change can be made smaller by removing code,
  remove code.
- **Simple and clear over clever tricks.** No metaprogramming, no decorator
  stacks, no hidden magic. A reader should understand any change at a glance.
- **Follow the existing structure.** Layers, interfaces, and conventions
  already in the codebase are kept, not reimagined.
- **Name things plainly.** `snake_case` functions/variables, `PascalCase`
  classes, `UPPER_SNAKE_CASE` constants. Type hints on every signature.
- **Fail fast and explicitly.** Validate at boundaries, raise typed errors,
  never swallow exceptions silently. Never `except Exception:` without
  re-raising or logging.

### New features: ADR process (mandatory)

Any new feature must go through an Architecture Decision Record **before code
is written**:

1. **Proposal** — write an ADR as a markdown file in `docs/ADR/`
   (`ADR-NNN-short-name.md`, next free number). It must state: the problem,
   the proposed design, alternatives considered and why they were rejected,
   and the test/coverage impact.
2. **Staff-level adversarial review** — hand the ADR to a staff-level review
   agent whose explicit job is to **poke holes**: find the missing callers,
   edge cases, breaking changes, simpler alternatives, and scope creep. Its
   challenges and the ADR's responses must be recorded in the ADR file.
3. **Final approval to the user** — only after the adversarial review is
   resolved does the ADR go to the user for sign-off. No implementation
   starts without it.

Bug fixes, refactors with no behavior change, and test-only changes don't need
an ADR — anything that adds a feature, a new surface, or new state does.

### Test coverage: 80% minimum

All code produced **must** ship with unit tests, and the project must maintain
**at least 80% test coverage** of `src/pydantask/`:

```bash
pytest                                                # run all tests
pytest --cov=src/pydantask --cov-report=term-missing  # coverage report
```

Rules:
- New feature or bug fix → tests in the same change. No exceptions.
- Test files mirror source: `src/pydantask/agents/executor.py` →
  `test/test_executor.py`.
- Mock at boundaries (I/O, network, LLM calls); test pure logic directly.
- No network in unit tests.
- Tests read like sentences and follow Arrange/Act/Assert.
- If coverage for touched code drops below 80%, the change is unfinished.

---

## What the system is

A **supervisor-driven multi-agent orchestrator**. `PydanTask` manages a dynamic
task DAG:

```
supervisor (plans/repairs the DAG via tools)
   │  create_plan / add_task / patch_task / cancel_task
   ▼
task DAG ──▶ READY tasks run in parallel (asyncio.TaskGroup)
   │              │
   │              ▼
   │        capability node (researcher / worker / producer / user callable)
   │              │
   │              ▼
   └────────▶ critic (QA) ──▶ passed=COMPLETED, failed=RERUN or FAILED
```

Each loop iteration (`PydanTask.run()`, `agent.py:1932`):
scheduler pass → supervisor LLM call → execute ready tasks → critic QA →
checkpoint → no-progress guardrail (3 idle cycles → abort with deadlock report).

### Entry point

```python
from pydantask.agents import PydanTask

async with PydanTask(objective="...", model="gpt-5.2",
                     default_capabilities_enabled=True) as orch:
    result = await orch.run()
print(result.final_result, result.errors, result.output_files)
```

Env: `OPENAI_API_KEY` required; `TAVILY_API_KEY` optional (falls back to
DuckDuckGo).

## Where things live

### Orchestrator core — `src/pydantask/agents/`

| File | Holds |
|---|---|
| `agent.py` (2251 ln) | `PydanTask`: constructor, `run()` control loop, output coercion (`_coerce_output_to_task_result`), checkpoint replay (`_replay_checkpoint`/`_apply_event`), `consult_capability`, `_collect_output_files`, built-in agent construction (`_setup_default_capabilities`), model resolution (`_build_model`), retry HTTP client |
| `executor.py` | `TaskExecutor`: parallel ready-task execution (`_execute_ready_tasks`), single-task `execute()`, context-overflow retry (`_is_context_limit_error`, `_build_resume_prompt`), token budget/usage tracking |
| `supervisor_tools.py` | `SupervisorTools`: DAG mutation tool factories — `add_task`, `patch_task`, `cancel_task`, `mark_final_task`, `update_task_status` (rejects `RUNNING`), `view_qa_report`, `declare_output_file`, `create_plan` (atomic commit + cycle/dep validation) |
| `scheduler.py` | `Scheduler`: deterministic DAG normalization — readiness propagation, cancellation cascades, unknown-capability detection, callable-parameter self-heal, `select_final_result`, `build_deadlock_report`, `apply_seed_plan` |
| `critic_handler.py` | `CriticHandler`: applies QA verdicts (`passed`→COMPLETED, `failed`→RERUN/FAILED), auto-declares output files via `set_output_file_cb` |
| `utils.py` | `import_yaml_workflow()` — YAML DAG loading + validation |

### Dead code audit (2026-12-04, verified by reference search)

The following are **DEAD — zero references** anywhere in `src/`, `test/`,
`examples/`. Do not extend them; delete instead (or ask before deleting):

| Module | Why dead |
|---|---|
| `agents/factory.py`, `agents/prebuilt.py` | Stubs, never imported |
| `capabilities/results.py` | `ok_result`/`error_result` unused |
| `capabilities/runner.py` | Legacy runner; all users import `runner_v2` |
| `capability.py`, `capability/` | `Capability` model never imported |
| `example_usage.py` | Never imported |
| `manager/TaskManager.py` | Never imported; fails to parse |
| `specs/`, `skills/` | Empty packages |
| `workflow/yaml.py` | 5-line stub; `load_yaml` never called |
| `tools/tmp_files/trainer.py` | Generated artifact, not a module |
| `backend/` | Empty package |

**Effectively dead** (code exists, nothing consumes it):
- **`memory/` — the whole package.** `MemoryLayer` has zero consumers outside
  `memory/` itself; not wired into any agent, tool, or test.
- `tools/memory_tools.py` — no references.
- `prompts/prompts.py` (legacy) — re-exported by `prompts/__init__.py` only;
  nothing imports from the prompts package. All agents import `prompts_v2`
  directly.

**Dead symbols inside live modules:** `ask_user` and `fetch_url_content`
(exist but wired into no agent), `TaskSpec` / `SubAgentInstruction` models
(no refs outside `models.py`).

### Data models — `src/pydantask/models/models.py`

All core Pydantic models, re-exported from `models/__init__.py` (19 names):
`TaskItem`, `TaskStatus`, `TaskResult`, `TaskQAResult`, `RuntimeState`,
`SupervisorDecision`, `Plan`, `CapabilityDescription`, `TaskRunDeps`,
`SourceRef`, `ArtifactRef`, `OutputFile`, `KnowledgeRecord`, `PydanTaskRunResult`,
`SubAgentInstruction`, `TaskSpec`, `TracingBackend`, `WorkflowYamlConfig`,
`WorkflowTaskConfig`.

### Capabilities — `src/pydantask/capabilities/`

| File | Holds |
|---|---|
| `runner_v2.py` | `as_runner()`, `CapabilityRunner` protocol, `_build_injected_call` signature injection |
| `introspection.py` | `INJECTED_PARAM_NAMES`, `callable_input_schema()`, `format_callable_inputs_for_prompt()`, `unwrap_callable()` |
| `results.py` | **DEAD** — `ok_result()` / `error_result()` builders, unused |
| `runner.py` | **DEAD** — legacy runner (no signature injection) |

### Tools — `src/pydantask/tools/`

| File | Holds |
|---|---|
| `default_tools.py` | `think_tool`, `ask_user`, scratch notes, `get_current_datetime`, `list_completed_tasks`/`get_task_result`, `fetch_url_content` (SSRF-guarded; exists but NOT wired into default agents), filesystem tools (opt-in, not enabled by default) |
| `artifact_tools.py` | Content-addressed store (sha256): `put_artifact`, `get_artifact`, `list_artifacts`, `attach_artifact_to_result`, `store_file_as_artifact`; text vs base64-binary auto-detection |
| `memory_tools.py` | **DEAD** — `list_knowledge` / `get_knowledge` wrappers over `MemoryLayer` |

### Memory — `src/pydantask/memory/`

`core.py` (`MemoryLayer`, SQLite-backed episodic/semantic/procedural memory),
`schemas.py` (models + SCHEMA_SQL), `embedder.py` (sentence-transformers with
hash-based fallback), `tools.py` (8 memory `ToolDef`s).

**DEAD as of audit 2026-12-04**: nothing outside `memory/` imports
`MemoryLayer`; it is wired into no agent, tool, or test. See dead-code audit.

### Supporting subsystems

| Feature | File |
|---|---|
| Checkpointing (event-sourced JSONL) | `manager/checkpointer.py`; replay in `agent.py` |
| Tracing (Langfuse/Logfire/LangSmith) | `observe/tracing.py` |
| Prompts (current) | `prompts/prompts_v2.py` — `COMPRESSED_*` variants are production; also `SUPERVISOR_INPUT_PROMPT`, `BOOTSTRAP_INSTRUCT`, `ORCHESTRATION_INSTRUCT` |
| Prompts (legacy) | `prompts/prompts.py` — **effectively DEAD** (see audit) |
| Artifact size threshold | `ARTIFACT_INLINE_THRESHOLD = 16_000` (`agent.py:95`) — outputs below stay inline, above become `artifact://` pointers |
| YAML workflows | `agents/utils.py` — `import_yaml_workflow(path)` → validated `Plan` |

### Tests — `test/`

| File | Covers |
|---|---|
| `test_agent.py` | Orchestrator, control loop, coercion, checkpoint replay |
| `test_supervisor_tools.py` | DAG mutation tools incl. `create_plan` validation |
| `test_workflow_yaml.py` | `import_yaml_workflow` + DAG validation |
| `test_default_tools_filesystem.py` | Filesystem tools |
| `test_fetch_url_content_tool.py` | URL fetcher |

### Coverage status (measured 2026-12-04: 140 tests passing, 56% overall)

| Area | Coverage | Notes |
|---|---|---|
| `memory/` (all 4 files) | 0% | biggest single gap |
| `capabilities/runner.py`, `results.py`, `tools/memory_tools.py` | 0% | |
| `capabilities/runner_v2.py` | 37% | signature injection untested |
| `tools/artifact_tools.py`, `observe/tracing.py` | ~36% | |
| `manager/checkpointer.py` | 49% | |
| `capabilities/introspection.py` | 51% | |
| `agents/scheduler.py` | 54% | self-heal + deadlock report untested |
| `agents/agent.py` | 58% | `consult_capability` + `run()` tail untested |
| `tools/default_tools.py` | 61% | |
| `agents/executor.py` | 66% | |
| `models/models.py`, `supervisor_tools.py`, `critic_handler.py` | 91–99% | good |

---

## Reference (verified against code)

### Constructor (`PydanTask.__init__`, agent.py:146)

| Parameter | Default | Purpose |
|---|---|---|
| `objective` | (required) | Overall goal; `None` raises `TypeError` |
| `model` | `"gpt-5.2"` | Provider-prefixed string or `pydantic_ai.Model` |
| `default_capabilities_enabled` | `False` | Register research/worker/producer agents |
| `custom_supervisor` | `None` | Replace the built-in supervisor agent |
| `max_steps` | `20` | Control-loop iterations |
| `max_steps_no_progress` | `5` | Idle cycles before abort |
| `max_concurrent_tasks` | `4` | Parallel tasks per iteration |
| `set_token_budget` | `None` | Global token budget |
| `capabilities` | `None` | Extra `CapabilityDescription` list |
| `trace` | `False` | Auto-configure tracing backend |
| `checkpoint` | `False` | Event-sourced checkpointing |
| `checkpoint_dir` | `None` | Auto-created under `_checkpoint/` if omitted |
| `resume_from_checkpoint` | `False` | Requires `checkpoint_dir` |
| `verbose_logging` | `False` | Richer debug logs |
| `output_dir` | `None` | Deprecated — files are not copied |
| `supervisor_context` | `None` | Injected into supervisor system prompt |
| `critic_context` | `None` | Injected into critic system prompt |

`seed_plan` and `planning_mode` parameters exist in code but are **commented
out**; `self.planning_mode = ""` always, so the supervisor always gets the full
toolset. `self.seed_plan = None` with `Scheduler.apply_seed_plan` available.

### Model provider resolution (`_build_model`)

| Prefix | Behavior |
|---|---|
| bare string, `openai:`, `openai_compat:`, `openrouter:` | OpenAI-compatible (`OpenAIChatModel`; openrouter assumes OpenAI-compatible API) |
| `anthropic:` | `AnthropicModel` |
| anything else | raises `ValueError` |
| `Model` instance | used as-is |

All agents share one retrying HTTP client (`AsyncTenacityTransport`, tenacity
retry on rate-limit/transient errors).

### Built-in agents (`_setup_default_capabilities` + constructor)

All use `model_settings={"extra_params": {"cache_prompt": True, "slot_id": -1}}`.

| Agent | `deps_type` | `output_type` | Tools |
|---|---|---|---|
| Supervisor (`_dynamic_Supervisor_Agent`) | `RuntimeState` | `SupervisorDecision` | `update_task_status`, `cancel_task`, `view_qa_report`, `get_current_datetime`, `think_tool` + mutating: `add_task`, `patch_task`, `mark_final_task`, `declare_output_file`, `create_plan`. `end_strategy="exhaustive"` |
| Critic (`_default_Critic_Agent`) | `RuntimeState` | `TaskQAResult` | `get_current_datetime`, `think_tool`, `get_task_result`, `list_artifacts`, `get_artifact` |
| Researcher (`_default_Research_Agent`) | `TaskRunDeps` | `TaskResult` | `think_tool`, scratch notes, `get_current_datetime`, artifact tools (4), `consult_capability`, Tavily or DuckDuckGo search |
| Worker (`_default_General_Worker_Agent`) | `TaskRunDeps` | `TaskResult` | `list_completed_tasks`, `get_task_result`, artifact tools (4), `think_tool`, scratch notes, `get_current_datetime` |
| Producer (`_default_Producer_Agent`) | `TaskRunDeps` | `TaskResult` | `list_completed_tasks`, `get_task_result`, artifact tools (4), `think_tool` |

Capability names: `research_agent`, `worker_agent`, `producer_agent`.

### Checkpoint events (`manager/checkpointer.py`, `CheckpointEventType`)

`task_added`, `task_patched`, `task_status_updated`, `task_result`,
`task_metadata_appended`, `scratch_note_appended`, `supervisor_decision`,
`critic_feedback`, `final_task_set`, `plan_created`.

Append-only `events.jsonl` + `summaries.jsonl`. Replay dispatch is
`agent.py::_apply_event` — new event types need a replay arm there or resume
silently loses them.

### Capability signature injection (`capabilities/`)

`as_runner(obj)` normalizes: `pydantic_ai.Agent` → agent runner; async/sync
callable → runner with injection; existing runner → pass-through.

`INJECTED_PARAM_NAMES` (defined in `introspection.py`):
- Prompt aliases: `prompt`, `text`, `input`, `question`, `query`
- Context: `deps`, `task_deps` (→ `TaskRunDeps`); `runtime_state`, `state`,
  `runtime` (→ `RuntimeState`)
- Plus `task`/`step` (→ `TaskItem`), `usage_limits`/`limits`,
  `parameters`/`params`/`task_parameters`, annotation-based matching, and
  `**kwargs` passthrough of `TaskItem.parameters`.

Unresolvable required param → `TypeError` listing available keys.

### Task statuses

`PENDING` → `READY` → `RUNNING` → `NEEDS_REVIEW` → `COMPLETED` / `RERUN` /
`FAILED` / `ERRORED` / `CANCELLED`. Terminal: `COMPLETED`, `FAILED`,
`CANCELLED` (`ERRORED` is intentionally non-terminal). Only the executor may
set `RUNNING`; the supervisor's `update_task_status` rejects it.

---

## Quick start for any agent working here

1. **Find the feature** using the tables above; read the file before editing.
2. **Trace callers** before changing any shared function (`grep -rn`).
3. **Keep the diff minimal** — match existing style; no new dependencies for
   small things.
4. **Write tests** to the 80% bar; run `pytest --cov` before declaring done.
5. **Plan mutations go through `SupervisorTools`** under `_plan_lock`
   (`RuntimeState.plan_lock`).
6. **Checkpoints are append-only JSONL** — event types are a compatibility
   surface; new events need replay support in `_apply_event`.
7. **Before editing dead/stub files**, confirm they're unused, then delete
   rather than extend.