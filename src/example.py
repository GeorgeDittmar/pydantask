from __future__ import annotations

from pydantask.agents import PydanTask
from dotenv import load_dotenv, find_dotenv
from pathlib import Path
import asyncio

load_dotenv(find_dotenv())

checkpoint_dir = Path("_checkpoint") / "rsi"

da = PydanTask(
    # "Research and write a report on what the JEV system one model is, how decision models work and how to train. Then take the results of the research and use it to build an example python script of training a decision model like JEV. The code example should be in its own trainer.py file, with clear comments and clean code. There should also be a README.md file associated with the python file on how to run.",
   "Research recursive self improvement for models, and agents. Please give me a report and sample code in python that could run and attempt a self improvement loop for an LLM or agent.",
   model="gpt-oss-120",
    trace=True,
    max_steps=15,
    default_capabilities_enabled=True,
    checkpoint=True,
    checkpoint_dir=checkpoint_dir,
)

result = asyncio.run(da.run())

print(f"\nCheckpoint events saved to: {da.checkpoint_path}")

# Print summary of produced artifacts.
# Files are NOT copied to an output directory — use the metadata below
# to locate them in the checkpoint artifact store and copy/process them yourself.
#
# Convenience properties:
#   result.deliverables      — production outputs (what matters to the user)
#   result.intermediate_files — research reports, scaffolding, etc.

print(f"\n{'='*60}")
print(f"Deliverables ({len(result.deliverables)}):")
print(f"{'='*60}")
for of in result.deliverables:
    print(f"  {of.name:<40} task {of.task_id}  ({of.mime_type})")
    print(f"           path: {of.path}")

if result.intermediate_files:
    print(f"\n{'='*60}")
    print(f"Intermediate ({len(result.intermediate_files)}):")
    print(f"{'='*60}")
    for of in result.intermediate_files:
        print(f"  {of.name:<40} task {of.task_id}")

if not result.output_files:
    print("\nNo files were produced. The supervisor needs to use declare_output_file() or agents must use put_artifact().")

# Also print the final result text to console.
final_output = result.final_result.detailed_output if result.final_result else ""
# Resolve artifact:// pointers to readable content.
if final_output and final_output.startswith("artifact://"):
    final_output = "<output stored as artifact — see exported files>"
print(f"\n{final_output or '<no final result>'}")
