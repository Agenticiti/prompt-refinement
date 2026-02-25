"""
Main orchestrator for conversational prompt refinement.

This is a direct extraction of `dia/prompt_handler/refinement/refiner.py`
with imports adjusted to point at the local package.
"""

from typing import Optional, Tuple

from .llm_client import LLMClient, get_llm_client
from .types import ConversationState, RefinedPrompt, QuestionResult
from .agents import AnalyzerAgent, QuestionerAgent, SynthesizerAgent
from .logger import get_logger, log_conversation_turn

logger = get_logger(__name__)


class PromptRefiner:
    """
    Orchestrates the prompt refinement conversation.

    Uses three specialized agents:
    - Analyzer: Evaluates completeness and extracts info
    - Questioner: Generates follow-up questions
    - Synthesizer: Produces the final refined prompt
    """

    def __init__(self, llm_client: Optional[LLMClient] = None, max_turns: int = 10) -> None:
        """
        Initialize the PromptRefiner.

        Args:
            llm_client: Optional LLM client, will create one if not provided
            max_turns: Maximum conversation turns before auto-completing
        """

        self.llm = llm_client or get_llm_client()
        self.max_turns = max_turns
        self.analyzer = AnalyzerAgent(self.llm)
        self.questioner = QuestionerAgent(self.llm)
        self.synthesizer = SynthesizerAgent(self.llm)
        logger.info("PromptRefiner initialized")

    def start(self, initial_prompt: str) -> ConversationState:
        """Start a new refinement conversation from an initial prompt."""

        logger.info(f"Starting refinement session for: {initial_prompt[:100]}...")

        state = ConversationState(original_prompt=initial_prompt, max_turns=self.max_turns)
        state.add_user_message(initial_prompt)
        state = self._analyze_and_update(state)
        return state

    def get_next_question(self, state: ConversationState) -> QuestionResult:
        """Get the next question and suggestions for the user."""

        if state.is_complete and state.turn_count >= state.max_turns:
            return QuestionResult(question="", suggestions=[])

        analysis = self.analyzer.analyze(state)
        missing = analysis.missing_dimensions if not analysis.is_complete else []

        question_result = self.questioner.generate_question(state, missing)

        if analysis.is_complete:
            state.is_complete = True

        return question_result

    def process_response(self, state: ConversationState, user_response: str) -> ConversationState:
        """Process a user's response to continue the conversation."""

        log_conversation_turn(logger, state.turn_count + 1, "user", user_response)

        if self._is_done_signal(user_response):
            logger.info("User signaled conversation end")
            state.is_complete = True
            return state

        state.add_user_message(user_response)
        state = self._analyze_and_update(state)
        return state

    def step(
        self,
        state: ConversationState,
        user_response: Optional[str] = None,
    ) -> Tuple[ConversationState, str, list[str]]:
        """
        Perform one step of the conversation loop:
        optionally process a user response, then generate the next question.
        """

        if user_response:
            state = self.process_response(state, user_response)

        if state.is_complete and state.turn_count >= state.max_turns:
            return state, "", []

        question_result = self.get_next_question(state)

        if question_result.question:
            state.add_assistant_message(question_result.question, question_result.suggestions)
            log_conversation_turn(logger, state.turn_count, "assistant", question_result.question)

        return state, question_result.question, question_result.suggestions

    def finalize(self, state: ConversationState) -> RefinedPrompt:
        """Finalize the conversation and produce the refined prompt."""

        logger.info(f"Finalizing refinement after {state.turn_count} turns")
        return self.synthesizer.synthesize(state)

    def refine_single_turn(self, prompt: str) -> RefinedPrompt:
        """Single-turn refinement without a multi-step conversation."""

        logger.info("Performing single-turn refinement")

        state = ConversationState(original_prompt=prompt, max_turns=1)
        state.add_user_message(prompt)
        state = self._analyze_and_update(state)
        state.is_complete = True
        return self.synthesizer.synthesize(state)

    def _analyze_and_update(self, state: ConversationState) -> ConversationState:
        """Run analysis and update state with extracted info."""

        analysis = self.analyzer.analyze(state)
        if analysis.extracted_updates:
            state.extracted_info = self.analyzer.update_extracted_info(
                state.extracted_info,
                analysis.extracted_updates,
            )

        if analysis.is_complete or state.should_stop():
            state.is_complete = True
            logger.info(
                f"Conversation marked complete (score: {analysis.completeness_score:.2f})",
            )
        return state

    def _is_done_signal(self, response: str) -> bool:
        """Heuristic to check if user wants to end the conversation."""

        normalized = response.lower().strip()
        if len(normalized) > 50:
            return False

        exact_done_phrases = [
            "done",
            "that's all",
            "that's it",
            "finish",
            "no more",
            "nothing else",
            "that is all",
            "thats all",
            "stop",
            "enough",
            "let's go",
            "proceed",
            "continue",
            "that's enough",
            "i'm done",
            "im done",
            "skip",
            "good enough",
            "looks good",
            "that works",
            "ok done",
        ]

        for phrase in exact_done_phrases:
            if normalized == phrase or normalized == phrase + ".":
                return True
        return False

