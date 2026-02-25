"""
Pydantic models for the prompt refinement pipeline.

This is based on `dia/prompt_handler/refinement/types.py` (research-oriented
version) so that the refinement and decomposition stages can share a common
`ExtractedInfo` structure.
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
import uuid

from pydantic import BaseModel, Field


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    suggestions: Optional[List[str]] = None
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class ExtractedInfo(BaseModel):
    """Structured research / project context extracted during refinement."""

    research_question: Optional[str] = None
    theoretical_grounding: Optional[str] = None
    methodology: Optional[str] = None
    evaluation_criteria: Optional[str] = None
    novelty_and_gaps: Optional[str] = None
    computational_feasibility: Optional[str] = None
    reproducibility_requirements: Optional[str] = None
    scope_and_constraints: Optional[str] = None
    additional_context: Dict[str, str] = Field(default_factory=dict)

    def completeness_score(self) -> float:
        fields = [
            self.research_question,
            self.theoretical_grounding,
            self.methodology,
            self.evaluation_criteria,
            self.novelty_and_gaps,
            self.computational_feasibility,
            self.reproducibility_requirements,
            self.scope_and_constraints,
        ]
        filled = sum(1 for f in fields if f is not None and f.strip())
        return filled / len(fields)

    def to_summary(self) -> str:
        parts: List[str] = []
        if self.research_question:
            parts.append(f"**Research Question**: {self.research_question}")
        if self.theoretical_grounding:
            parts.append(f"**Theoretical Grounding**: {self.theoretical_grounding}")
        if self.methodology:
            parts.append(f"**Methodology**: {self.methodology}")
        if self.evaluation_criteria:
            parts.append(f"**Evaluation Criteria**: {self.evaluation_criteria}")
        if self.novelty_and_gaps:
            parts.append(f"**Novelty & Gaps**: {self.novelty_and_gaps}")
        if self.computational_feasibility:
            parts.append(f"**Computational Feasibility**: {self.computational_feasibility}")
        if self.reproducibility_requirements:
            parts.append(f"**Reproducibility**: {self.reproducibility_requirements}")
        if self.scope_and_constraints:
            parts.append(f"**Scope & Constraints**: {self.scope_and_constraints}")
        for key, value in self.additional_context.items():
            parts.append(f"**{key}**: {value}")
        return "\n".join(parts) if parts else "No information extracted yet."

    def get_active_dimensions(self) -> Dict[str, str]:
        dimension_map = {
            "research_question": self.research_question,
            "theoretical_grounding": self.theoretical_grounding,
            "methodology": self.methodology,
            "evaluation_criteria": self.evaluation_criteria,
            "novelty_and_gaps": self.novelty_and_gaps,
            "computational_feasibility": self.computational_feasibility,
            "reproducibility_requirements": self.reproducibility_requirements,
            "scope_and_constraints": self.scope_and_constraints,
        }
        return {k: v for k, v in dimension_map.items() if v and v.strip()}


class ConversationState(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    original_prompt: str
    messages: List[ConversationMessage] = Field(default_factory=list)
    extracted_info: ExtractedInfo = Field(default_factory=ExtractedInfo)
    is_complete: bool = False
    turn_count: int = 0
    max_turns: int = 10

    def add_user_message(self, content: str) -> None:
        self.messages.append(ConversationMessage(role="user", content=content))
        self.turn_count += 1

    def add_assistant_message(self, content: str, suggestions: Optional[List[str]] = None) -> None:
        self.messages.append(
            ConversationMessage(role="assistant", content=content, suggestions=suggestions)
        )

    def get_conversation_history(self) -> List[Dict[str, str]]:
        history: List[Dict[str, str]] = []
        for msg in self.messages:
            content = msg.content
            if msg.role == "assistant" and msg.suggestions:
                suggestions_text = "\nSuggestions:\n- " + "\n- ".join(msg.suggestions)
                content += suggestions_text
            history.append({"role": msg.role, "content": content})
        return history

    def should_stop(self) -> bool:
        return self.is_complete or self.turn_count >= self.max_turns


class AnalysisResult(BaseModel):
    is_complete: bool
    completeness_score: float = Field(ge=0.0, le=1.0)
    missing_dimensions: List[str] = Field(default_factory=list)
    extracted_updates: Dict[str, str] = Field(default_factory=dict)
    reasoning: str = ""


class QuestionResult(BaseModel):
    question: str
    question_type: Literal[
        "clarifying",
        "probing",
        "scoping",
        "constraint",
        "methodological",
        "evaluation",
    ] = "probing"
    suggestions: List[str] = Field(default_factory=list)
    target_dimension: str = ""
    reasoning: str = ""


class RefinedPrompt(BaseModel):
    original: str
    refined: str
    summary: str
    extracted_dimensions: Dict[str, str] = Field(default_factory=dict)
    conversation_turns: int
    session_id: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.refined

