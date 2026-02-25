"""
Analyzer agent for the prompt refinement package.

Copied from `dia/prompt_handler/refinement/agents/analyzer.py` with imports
adjusted to point at the local package.
"""

from typing import Any, Dict

from ..llm_client import LLMClient
from ..types import AnalysisResult, ConversationState, ExtractedInfo
from ..logger import get_logger, log_agent_action

logger = get_logger(__name__)


ANALYZER_SYSTEM_PROMPT = """You are an expert Startup Analyst. Your job is to evaluate how well we understand a user's startup idea or project request.

You will be given:
1. The original prompt from the user
2. The conversation history so far (including previous suggestions shown to the user)
3. Currently extracted information

Your task is to:
1. Determine if we have enough information to create a comprehensive Project Requirements Document (PRD) or Startup Execution Plan.
2. Identify which vital startup dimensions are still missing or unclear.
3. Extract any new information from the latest user response.
   IMPORTANT: Pay close attention to the suggestions provided in the previous turn. If the user says "Yes", "Apply the first one", or similar, use the previously shown suggestions to understand what they are agreeing to.

## Information Dimensions to Consider (Startup Focused):
- **core_objective**: What is the core value proposition? What problem is being solved?
- **scope_boundaries**: What is the MVP (Minimum Viable Product) scope vs. future roadmap?
- **target_audience**: Who are the early adopters? What is the specific market segment?
- **ui_ux_design**: Customer Experience (CX) goals, branding vibe, user journey flow.
- **technical_context**: Operational requirements, tech stack preference (if any), or "low-code/no-code" suitability.
- **quality_requirements**: Scalability needs, security (compliance), or speed-to-market priorities.
- **constraints**: Budget (bootstrapped vs. funded), timeline (launch date), regulatory hurdles.
- **success_criteria**: KPI targets (e.g., "100 registrants", "processing payments"), User Acquisition goals.

## Completeness Guidelines:
- A concept is "complete" when we have a deep understanding of the Business AND Product requirements.
- Be STRICT: If the user hasn't defined who will use this (Target Audience) or how it makes money/provides value (Core Objective), it is NOT complete.
- For technical builds, ensure the "Build vs. Buy" context is clear or the tech stack is defined.
- Only mark as complete if you could hand this description to a Co-founder or CTO and they could start executing.

Respond in JSON format:
{
    "is_complete": true/false,
    "completeness_score": 0.0-1.0,
    "missing_dimensions": ["list", "of", "dimensions"],
    "extracted_updates": {
        "dimension_name": "value extracted from conversation"
    },
    "reasoning": "Brief explanation of your analysis"
}"""


class AnalyzerAgent:
    """Analyzes conversation state to determine completeness and extract info."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        logger.debug("AnalyzerAgent initialized")

    def analyze(self, state: ConversationState) -> AnalysisResult:
        """Analyze the current conversation state."""

        log_agent_action(logger, "Analyzer", "Analyzing conversation state")

        messages = [{"role": "system", "content": ANALYZER_SYSTEM_PROMPT}]
        messages.extend(state.get_conversation_history())

        user_analysis_request = (
            f"## Original User Prompt\n{state.original_prompt}\n\n"
            f"## Currently Extracted Information\n{state.extracted_info.to_summary()}\n\n"
            "Analyze the latest user response in the context of the conversation and suggestions provided. "
            "Update the extracted information and determine if we are complete. Be critical about missing technical or design details."
        )
        messages.append({"role": "user", "content": user_analysis_request})

        response = self.llm.chat_json(messages, temperature=0.3)
        result = self._parse_response(response)

        log_agent_action(
            logger,
            "Analyzer",
            f"Analysis complete: complete={result.is_complete}, score={result.completeness_score:.2f}",
            f"Missing: {result.missing_dimensions}",
        )
        return result

    def _parse_response(self, response: Dict[str, Any]) -> AnalysisResult:
        """Parse LLM response into AnalysisResult."""

        try:
            return AnalysisResult(
                is_complete=response.get("is_complete", False),
                completeness_score=float(response.get("completeness_score", 0.0)),
                missing_dimensions=response.get("missing_dimensions", []),
                extracted_updates=response.get("extracted_updates", {}),
                reasoning=response.get("reasoning", ""),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Failed to parse analysis response: {exc}")
            return AnalysisResult(
                is_complete=False,
                completeness_score=0.0,
                reasoning=f"Parse error: {exc}",
            )

    def update_extracted_info(self, info: ExtractedInfo, updates: Dict[str, str]) -> ExtractedInfo:
        """Apply extracted updates to the info object."""

        field_mapping = {
            # Research question / objective
            "research_question": "research_question",
            "question": "research_question",
            "objective": "research_question",
            "core_objective": "research_question",
            "goal": "research_question",
            "hypothesis": "research_question",
            # Theoretical grounding
            "theoretical_grounding": "theoretical_grounding",
            "theory": "theoretical_grounding",
            "literature": "theoretical_grounding",
            "prior_work": "theoretical_grounding",
            "related_work": "theoretical_grounding",
            "background": "theoretical_grounding",
            # Methodology
            "methodology": "methodology",
            "method": "methodology",
            "approach": "methodology",
            "architecture": "methodology",
            "algorithm": "methodology",
            "technique": "methodology",
            "technical_context": "methodology",
            "tech_stack": "methodology",
            # Evaluation criteria
            "evaluation_criteria": "evaluation_criteria",
            "evaluation": "evaluation_criteria",
            "metrics": "evaluation_criteria",
            "benchmarks": "evaluation_criteria",
            "baselines": "evaluation_criteria",
            "success_criteria": "evaluation_criteria",
            # Novelty and gaps
            "novelty_and_gaps": "novelty_and_gaps",
            "novelty": "novelty_and_gaps",
            "gaps": "novelty_and_gaps",
            "contribution": "novelty_and_gaps",
            "innovation": "novelty_and_gaps",
            # Computational feasibility
            "computational_feasibility": "computational_feasibility",
            "compute": "computational_feasibility",
            "resources": "computational_feasibility",
            "hardware": "computational_feasibility",
            "infrastructure": "computational_feasibility",
            # Reproducibility requirements
            "reproducibility_requirements": "reproducibility_requirements",
            "reproducibility": "reproducibility_requirements",
            "replication": "reproducibility_requirements",
            # Scope and constraints
            "scope_and_constraints": "scope_and_constraints",
            "scope": "scope_and_constraints",
            "constraints": "scope_and_constraints",
            "limitations": "scope_and_constraints",
            "budget": "scope_and_constraints",
            "timeline": "scope_and_constraints",
        }

        for key, value in updates.items():
            normalized_key = field_mapping.get(key.lower(), None)
            if normalized_key and hasattr(info, normalized_key):
                setattr(info, normalized_key, value)
                logger.debug(f"Updated {normalized_key}: {value[:50]}...")
            else:
                info.additional_context[key] = value

        return info

