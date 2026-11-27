from __future__ import annotations

from pydantask.agents import PydanTask
from dotenv import load_dotenv, find_dotenv
from pathlib import Path
import asyncio

load_dotenv(find_dotenv())

checkpoint_dir = Path("_checkpoint") / "Jev_research_code_latest"
output_dir = Path("Jev_research_code_latest")

da = PydanTask(
    "Research and write a report on what the JEV system one model is, how decision models work and how to train. Then take the results of the research and use it to build an example python script of training a decision model like JEV. The code example should be in its own trainer.py file, with clear comments and clean code. There should also be a README.md file associated with the python file on how to run.",
    # "Write up a survey of Agentic Memory architectures for Self adapting AI assistants. I want clear worked examples of how memory can work, how it can evovle with an agent over time, and basic implementation details.  The report needs to be in markdown with full citations so that the results can be verified. Be sure to make the report clear, succinct, and show concepts from basic to advanced agentic memory architectures.",
    model="gpt-oss-120",
    trace=True,
    max_steps=15,
    default_capabilities_enabled=True,
    output_dir=output_dir,
    checkpoint=True,
    checkpoint_dir=checkpoint_dir,
)

result = asyncio.run(da.run())

print(f"\nCheckpoint events saved to: {da.checkpoint_path}")

# Print summary of exported output files.
if result.output_files:
    print(f"\n{'='*60}")
    print(f"Exported {len(result.output_files)} file(s) to {output_dir}:")
    print(f"{'='*60}")
    for of in result.output_files:
        print(f"  [{of.source:>8}] {of.name}  (task {of.task_id}) -> {of.path}")
        print(f"           mime: {of.mime_type}")
else:
    print("\nNo files were exported. The supervisor needs to use declare_output_file() or agents must use put_artifact().")

# Also print the final result text to console.
final_output = result.final_result.detailed_output if result.final_result else ""
print(f"\n{final_output or '<no final result>'}")
