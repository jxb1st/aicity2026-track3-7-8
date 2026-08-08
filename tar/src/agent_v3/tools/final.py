"""final_handoff tool — terminate the agent loop and pass payload to synthesizer.

This is the only "side-effect" tool: no observation goes back to the model,
the loop breaks, and the captured kwargs become the synthesizer's input.
"""
from __future__ import annotations

from google.genai import types

from agent_v3.tools.base import Tool, ToolContext


class FinalHandoffTool(Tool):
    name = "final_handoff"

    @property
    def function_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=(
                "Call this when you have gathered enough evidence and are "
                "ready to hand off to the final synthesizer. The synthesizer "
                "will take your hypothesis + evidence summary + the frames "
                "you collected during this loop and produce the final answer "
                "in the required format. ALWAYS end the loop by calling this."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "hypothesis": types.Schema(
                        type="STRING",
                        description=(
                            "Your tentative answer to the original question. "
                            "Be specific (e.g. 'Yes, collision occurs at 00:20' "
                            "or 'No collision visible')."
                        ),
                    ),
                    "evidence_summary": types.Schema(
                        type="STRING",
                        description=(
                            "Concise summary (~100-150 words) of the key "
                            "observations that support your hypothesis. "
                            "Reference specific timestamps and tool results."
                        ),
                    ),
                    "uncertainty": types.Schema(
                        type="STRING",
                        description=(
                            "What you are NOT sure about, and where the "
                            "synthesizer should look extra carefully. Leave "
                            "as 'none' if you are highly confident."
                        ),
                    ),
                },
                required=["hypothesis", "evidence_summary", "uncertainty"],
            ),
        )

    def run(self, ctx: ToolContext, **kwargs) -> dict:
        hypothesis = str(kwargs.get("hypothesis", "")).strip()
        evidence = str(kwargs.get("evidence_summary", "")).strip()
        uncertainty = str(kwargs.get("uncertainty", "none")).strip() or "none"
        return {
            "terminate": True,
            "handoff": {
                "hypothesis": hypothesis,
                "evidence_summary": evidence,
                "uncertainty": uncertainty,
            },
            "response": {"output": "ack: handed off to synthesizer"},
        }
