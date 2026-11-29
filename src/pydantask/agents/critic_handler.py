"""Critic result handling extracted from ``agent.py``.

Extracted so the critic feedback loop (status transitions, checkpoint events,
objective patching) can be unit-tested in isolation.

Design
------
Each method receives only the state it needs: the ``TaskItem`` to update and
the ``TaskQAResult`` from the critic. Checkpoint events are emitted via
callbacks that delegate back to ``DeepAgent``'s checkpointing methods.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from loguru import logger
from pydantic_ai import RunContext

from pydantask.models import ArtifactRef, TaskItem, TaskQAResult, TaskStatus

# Pattern to extract file references from task objectives.
#
# We use ``findall`` (not ``search``) so we can pick the **last** match — the
# actual output file — and discard earlier matches that are likely context
# references (e.g. "Create README.md to understand the codebase and produce
# trainer.py" should auto-declare *trainer.py*, not README.md).
#
# Matches: "write trainer.py", "create README.md", "produce report.json"
_FILE_NAME_RE = re.compile(
    r"""\b(?:write|create|produce|generate|output|build|make|deliver)\s+(?:[a-zA-Z0-9_\- ]*?\s+)?["']?(\w+\.\w+)["']?""",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class CriticHandler:
    """Handle critic QA results for a single task.

    Each method is a thin wrapper around task state mutation and checkpoint
    event emission. Callbacks delegate back to ``DeepAgent`` for checkpointing.

    Typical usage::

        handler = CriticHandler(
            record_event_cb=lambda et, p: ...,
            record_task_status_event_cb=lambda tid, st, **kw: ...,
        )
        # handler.handle_critic_result can be called directly
    """

    def __init__(
        self,
        record_event_cb: Callable,
        record_task_status_event_cb: Callable,
        set_output_file_cb: Callable | None = None,
    ) -> None:
        """Initialize CriticHandler.

        Args:
            record_event_cb: Callback for checkpoint events (delegates to
                ``DeepAgent._record_event``).
            record_task_status_event_cb: Callback for status-change events
                (delegates to ``DeepAgent._record_task_status_event``).
            set_output_file_cb: Optional callback invoked when a task completes
                and should be auto-declared as an output file. Signature:
                ``(task_id: int, filename: str, mime_type: str) -> None``.
        """
        self._record_event_cb = record_event_cb
        self._record_task_status_event_cb = record_task_status_event_cb
        self._set_output_file_cb = set_output_file_cb

        self._tools: dict[str, Callable] = {
            "handle_critic_result": self.handle_critic_result,
        }

    @property
    def handle_critic_result(self) -> Callable:
        """Bound ``handle_critic_result`` method."""
        return self._tools["handle_critic_result"]

    async def handle_critic_result(self, task: TaskItem, review: TaskQAResult) -> None:
        """Apply the critic's QA result to a task and emit checkpoint events.

        Status transitions:
        - ``passed=True`` → ``COMPLETED``
        - ``passed=False`` and ``attempt_count >= max_attempts`` → ``FAILED``
        - ``passed=False`` and ``attempt_count < max_attempts`` → ``RERUN``
          (also patches the ``sub_task_objective`` with feedback).

        Args:
            task: The ``TaskItem`` that was reviewed.
            review: The critic's ``TaskQAResult`` with pass/fail verdict.
        """
        task.attempt_count += 1
        task.task_feedback = review

        await self._record_event_cb(
            "critic_feedback",
            {
                "task_id": task.task_id,
                "feedback": review.model_dump(mode="json"),
                "attempt_count": task.attempt_count,
            },
        )

        if review.passed:
            task.status = TaskStatus.COMPLETED
            task.error_msg = None
            await self._record_task_status_event_cb(task.task_id, task.status)

            # Auto-declare output files when a task completes.
            # This ensures files are exported even if the supervisor forgets.
            await self._auto_declare_output(task)

            return

        if task.attempt_count >= task.max_attempts:
            task.status = TaskStatus.FAILED
            task.error_msg = (
                f"Max retries reached ({task.attempt_count}/{task.max_attempts})."
            )
            await self._record_task_status_event_cb(
                task.task_id, task.status, error_msg=task.error_msg
            )
            return

        task.status = TaskStatus.RERUN
        task.error_msg = None
        task.sub_task_objective = f"{task.sub_task_objective}\n\nPrevious attempt failed review; feedback: {review.reasoning}"
        await self._record_task_status_event_cb(task.task_id, task.status)
        await self._record_event_cb(
            "task_patched",
            {
                "task_id": task.task_id,
                "sub_task_objective": task.sub_task_objective,
            },
        )

    async def _auto_declare_output(self, task: TaskItem) -> None:
        """Auto-declare output files for a completed task.

        Checks three sources in priority order:
        1. Explicit ``output_file`` set in task metadata by the supervisor
           during planning (``create_plan`` or ``add_task``).
        2. Artifacts attached to the task result via ``put_artifact``
           + ``attach_artifact_to_result``.
        3. File name extracted from the task objective (e.g. "write trainer.py").

        Only calls ``set_output_file_cb`` if the file hasn't already been
        declared (avoids duplicates from retries).

        Args:
            task: The completed ``TaskItem``.
        """
        if not self._set_output_file_cb:
            return

        # Gather candidate filenames from each source.
        candidates: list[tuple[str, str]] = []  # (filename, mime_type)

        # Source 1: explicit metadata output_file
        explicit_file = task.metadata.get("output_file")
        if explicit_file and isinstance(explicit_file, str):
            candidates.append((explicit_file, self._guess_mime(explicit_file)))

        # Source 2: artifacts with filenames
        if task.result and task.result.artifacts:
            for ref in task.result.artifacts:
                if isinstance(ref, ArtifactRef) and ref.name:
                    candidates.append((ref.name, ref.mime_type))
                elif isinstance(ref, dict) and ref.get("name"):
                    candidates.append((ref["name"], ref.get("mime_type", "text/plain")))

        # Source 3: extract from objective (only if no explicit metadata was set)
        # and only for tasks marked as deliverable during planning.
        #
        # Auto-declare from objectives is a convenience — the supervisor should
        # declare output files explicitly during planning via create_plan or
        # declare_output_file. Auto-declare only fires for tasks where the
        # supervisor has set metadata.deliverable=True (either explicitly in
        # create_plan or implicitly via mark_final_task).
        #
        # This prevents intermediate tasks (e.g. "Research README.md") from
        # auto-declaring context references as output files.
        if not explicit_file and task.metadata.get("deliverable"):
            all_matches = _FILE_NAME_RE.findall(task.sub_task_objective)
            if all_matches:
                fname = all_matches[-1]  # Last match = actual output
                all_declared = {c[0] for c in candidates}
                if fname not in all_declared:
                    candidates.append((fname, self._guess_mime(fname)))

        # Declare each candidate that hasn't been declared yet.
        declared = {f["filename"] for f in task.metadata.get("output_files", [])}
        for filename, mime_type in candidates:
            if filename in declared:
                continue
            try:
                self._set_output_file_cb(task.task_id, filename, mime_type)
            except Exception:
                logger.warning(
                    f"Auto-declare output failed for task {task.task_id}, "
                    f"file '{filename}': {repr(Exception())}"
                )

    @staticmethod
    def _guess_mime(filename: str) -> str:
        """Guess MIME type from a filename extension."""
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        _EXT_MIME = {
            "py": "text/x-python",
            "md": "text/markdown",
            "txt": "text/plain",
            "json": "application/json",
            "yaml": "text/yaml",
            "yml": "text/yaml",
            "csv": "text/csv",
            "html": "text/html",
            "htm": "text/html",
            "css": "text/css",
            "js": "text/javascript",
            "ts": "application/typescript",
            "xml": "text/xml",
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "gif": "image/gif",
            "svg": "image/svg+xml",
            "webp": "image/webp",
            "pdf": "application/pdf",
            "toml": "text/toml",
            "ini": "text/plain",
            "cfg": "text/plain",
            "sh": "text/x-sh",
            "bash": "text/x-sh",
            "zsh": "text/x-sh",
            "r": "text/x-r",
            "jl": "text/x-julia",
            "lua": "text/x-lua",
            "rb": "text/x-ruby",
            "rs": "text/x-rust",
            "go": "text/x-go",
            "java": "text/x-java",
            "c": "text/x-c",
            "cpp": "text/x-c++",
            "h": "text/x-c",
            "hpp": "text/x-c++",
            "sql": "text/x-sql",
            "proto": "text/x-protobuf",
        }
        return _EXT_MIME.get(ext, "text/plain")
