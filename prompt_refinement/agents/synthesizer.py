"""
Synthesizer agent for the prompt refinement package.

Copied from `dia/prompt_handler/refinement/agents/synthesizer.py` with imports
adjusted to point at the local package.
"""

from ..llm_client import LLMClient
from ..types import ConversationState, RefinedPrompt
from ..logger import get_logger, log_agent_action

logger = get_logger(__name__)


SYNTHESIZER_SYSTEM_PROMPT = """You are an expert Startup Founder & CTO. Your task is to synthesize user requirements into a clear, comprehensive Startup Execution Plan (or Product Requirements Document).

You will be given:
1. The original user prompt
2. The full conversation history
3. Extracted information from the conversation

Your task is to produce a refined prompt that serves as a blueprint for execution:
1. Clearly states the "Core Value Proposition" (What & Why).
2. Defines the "MVP Criteria" (Features essential for Day 1).
3. Specifies "Target Market" and "User Persona".
4. Outlines "Technical & Operational Context".
5. Sets "Success Metrics" (KPIs).

## Output Structure:
The refined prompt should be a professional document format (2-4 paragraphs + lists) covering:
- **Executive Summary**: The vision and core offering.
- **Product Scope (MVP)**: Necessary features vs. future roadmap.
- **Technical Strategy**: Stack choices, platform decisions, and constraints.
- **Market & Design**: User persona, branding guidelines, and success milestones.

## Guidelines:
- Use startup terminology (MVP, Pivot, Churn, Retention, CAC) where appropriate but keep it clear.
- Be comprehensive but focus on *viability* and *feasibility*.
- Fill in reasonable defaults for "standard" startup needs (e.g., Analytics, Auth) if not mentioned.
- Highlight any "Risks" or "Assumptions" you are making.

Respond in JSON format:
{
    "refined_prompt": "The comprehensive Execution Plan / PRD",
    "summary": "A 1-2 sentence pitch of the startup/project",
    "key_points": ["List of critical MVP features"],
    "assumptions": ["Assumptions made about budget, market, or tech"]
}"""


class SynthesizerAgent:
    """Synthesizes conversation into a refined, comprehensive prompt."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        logger.debug("SynthesizerAgent initialized")

    def synthesize(self, state: ConversationState) -> RefinedPrompt:
        """Synthesize conversation into a refined prompt."""

        log_agent_action(
            logger,
            "Synthesizer",
            "Creating refined prompt",
            f"From {state.turn_count} turns of conversation",
        )

        user_prompt = self._build_prompt(state)
        messages = [
            {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        response = self.llm.chat_json(messages, temperature=0.4)
        result = self._build_result(state, response)

        log_agent_action(
            logger,
            "Synthesizer",
            "Refined prompt created",
            f"Summary: {result.summary[:80]}...",
        )
        return result

    def _build_prompt(self, state: ConversationState) -> str:
        """Build the synthesis prompt."""

        parts = [
            f"## Original User Prompt\n{state.original_prompt}",
            f"\n## Extracted Information\n{state.extracted_info.to_summary()}",
        ]

        if state.messages:
            conversation = "\n".join(
                f"**{msg.role.upper()}**: {msg.content}" for msg in state.messages
            )
            parts.append(f"\n## Full Conversation\n{conversation}")

        parts.append(
            "\n## Your Task\n"
            "Synthesize all of the above into a comprehensive, refined task description "
            "that captures everything needed to understand and implement the user's request."
        )
        return "\n".join(parts)

    def _build_result(self, state: ConversationState, response: dict) -> RefinedPrompt:
        """Build the RefinedPrompt from LLM response."""

        info = state.extracted_info
        dimensions = info.get_active_dimensions()
        dimensions.update(info.additional_context)

        refined_text = response.get("refined_prompt", state.original_prompt)
        summary = response.get("summary", "Task refinement complete.")

        assumptions = response.get("assumptions", [])
        if assumptions:
            refined_text += "\n\n**Assumptions:**\n" + "\n".join(f"- {a}" for a in assumptions)

        return RefinedPrompt(
            original=state.original_prompt,
            refined=refined_text,
            summary=summary,
            extracted_dimensions=dimensions,
            conversation_turns=state.turn_count,
            session_id=state.session_id,
        )

