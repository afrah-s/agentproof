"""Pure, deterministic trace rendering for LLM-judge prompts."""

import json
import re

from agentproof.schema import Case, Trace

_TRACE_TAG_RE = re.compile(r"<\s*(/?)\s*trace\b", re.IGNORECASE)


def _neutralize_trace_tags(text: str) -> str:
    """Neutralize literal ``<trace`` / ``</trace`` sequences in untrusted text."""
    return _TRACE_TAG_RE.sub(lambda match: f"&lt;{match.group(1)}trace", text)


def render_trace(case: Case, trace: Trace) -> str:
    """Render a ``(case, trace)`` pair into a deterministic text block.

    Tool outputs, tool errors, and thoughts are included so the judge can verify
    whether the final answer faithfully reflects tool execution. Any literal
    ``<trace`` or ``</trace`` tag sequences are neutralized so untrusted trace
    text cannot break out of the surrounding ``<trace>`` envelope.
    """
    lines: list[str] = [
        f"Case ID: {case.id}",
        f"Input: {case.input}",
        f"Expected tools: {json.dumps(case.expected_tools)}",
        "Steps:",
    ]

    if not trace.steps:
        lines.append("  (none)")
    else:
        for step in trace.steps:
            call = step.tool_call
            if call is None:
                lines.append(f"[step {step.index}] (no tool call)")
            else:
                args_str = json.dumps(call.args, sort_keys=True, default=str)
                if call.output is not None and call.error:
                    out_str = (
                        f"{json.dumps(call.output, sort_keys=True, default=str)} "
                        f"| ERROR: {call.error}"
                    )
                elif call.error:
                    out_str = f"ERROR: {call.error}"
                else:
                    out_str = json.dumps(call.output, sort_keys=True, default=str)
                lines.append(f"[step {step.index}] tool({call.name}, {args_str}) -> {out_str}")
            if step.thought:
                lines.append(f"  thought: {step.thought}")

    lines.append(f"Final answer: {trace.final_answer}")
    return _neutralize_trace_tags("\n".join(lines))
