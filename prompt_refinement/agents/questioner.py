"""
Questioner agent for the prompt refinement package.

Copied from `dia/prompt_handler/refinement/agents/questioner.py` with imports
adjusted to point at the local package.
"""

from typing import List

from ..llm_client import LLMClient
from ..types import ConversationState, QuestionResult
from ..logger import get_logger, log_agent_action

logger = get_logger(__name__)


QUESTIONER_SYSTEM_PROMPT = """You are a friendly Startup Advisor/Consultant helping a founder refine their idea.

Your job is to ask ONE natural follow-up question to gather missing information, AND provide 2-3 "One-Liner" suggestions that add business or product value.

## Dimensions to Prioritize:
- **target_audience**: Essential for "Product-Market Fit". Who is the bleeding-edge user?
- **core_objective**: Clarifying the "Value Proposition" and "Revenue Model" (if applicable).
- **scope_boundaries**: Defining the "MVP" (Minimum Viable Product) to avoid scope creep.
- **technical_context**: Determining strictly necessary tech vs. "nice-to-haves".

## Suggestions Guidelines:
- Provide 2-3 short one-liners (max 10 words each).
- Suggestions should lead to DIFFERENT pivot points or explore alternative features/monetization strategies.
- If the idea is vague, use suggestions to propose concrete business models (e.g., "Subscription model?", "Freemium?", "B2B partnership?").
- If the conversation is nearing completeness, suggestions should focus on "Go-to-Market" ideas or "Growth Hacks".

## Context Handling:
- Your conversation history includes the previous suggestions shown to the user.
- If the user responds briefly (e.g., "Yes to the first", "Option 2"), use the history to understand which suggestion they are referring to.

## Flow:
- If the understanding is incomplete: Ask a probing question about a missing dimension (Market, Tech, or Business).
- If the understanding is mostly complete: Ask if they want to finalize the "Execution Plan" or explore a specific feature depth.
- If the idea is clear, ask: "This looks like a solid MVP plan! Shall we finalize this roadmap, or would you like to explore one of these growth ideas?"

Respond in JSON format:
{
    "question": "Your natural, conversational question",
    "question_type": "clarifying|probing|scoping|constraint|example",
    "suggestions": ["Suggestion 1", "Suggestion 2", "Suggestion 3"],
    "target_dimension": "The dimension you're trying to fill",
    "reasoning": "Brief explanation of why this question"
}"""


class QuestionerAgent:
    """Generates natural follow-up questions based on missing information."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        logger.debug("QuestionerAgent initialized")

    def generate_question(
        self,
        state: ConversationState,
        missing_dimensions: List[str],
    ) -> QuestionResult:
        """Generate a follow-up question based on conversation state."""

        log_agent_action(
            logger,
            "Questioner",
            "Generating follow-up question",
            f"Missing: {missing_dimensions}",
        )

        messages = [{"role": "system", "content": QUESTIONER_SYSTEM_PROMPT}]
        messages.extend(state.get_conversation_history())

        user_request = (
            f"## Original Task Request\n{state.original_prompt}\n\n"
            f"## What We Know So Far\n{state.extracted_info.to_summary()}\n\n"
            f"## Missing Information\nWe still need to understand: {', '.join(missing_dimensions)}\n\n"
            "Generate ONE natural follow-up question and 2-3 one-liner suggestions for further refinement."
        )
        messages.append({"role": "user", "content": user_request})

        response = self.llm.chat_json(messages, temperature=0.7)
        result = self._parse_response(response)

        log_agent_action(
            logger,
            "Questioner",
            f"Generated {result.question_type} question",
            f"Target: {result.target_dimension}",
        )
        return result

    def _parse_response(self, response: dict) -> QuestionResult:
        """Parse LLM response into QuestionResult."""

        try:
            return QuestionResult(
                question=response.get(
                    "question",
                    "Could you tell me more about your task?",
                ),
                suggestions=response.get("suggestions", []),
                question_type=response.get("question_type", "probing"),
                target_dimension=response.get("target_dimension", ""),
                reasoning=response.get("reasoning", ""),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Failed to parse question response: {exc}")
            return QuestionResult(
                question="Could you tell me more about what you're trying to accomplish?",
                suggestions=[],
                question_type="probing",
                reasoning=f"Fallback due to parse error: {exc}",
            )

