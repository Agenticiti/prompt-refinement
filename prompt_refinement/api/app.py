"""
FastAPI application exposing the prompt refinement workflow over HTTP.

This mirrors the refinement endpoints that previously lived inside the DIA
`prompt_handler` module, but depends only on the `prompt_refinement` package.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from prompt_refinement import PromptRefiner, ConversationState, RefinedPrompt


class StartSessionRequest(BaseModel):
    prompt: str
    max_turns: int = 10


class StartSessionResponse(BaseModel):
    session_id: str
    message: str
    is_complete: bool
    suggestions: List[str] = []


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    message: str
    is_complete: bool
    suggestions: List[str] = []
    turn_count: int


class FinalizeRequest(BaseModel):
    session_id: str


class FinalizeResponse(BaseModel):
    session_id: str
    original_prompt: str
    refined_prompt: str
    summary: str
    turn_count: int
    extracted_dimensions: Dict[str, str]


class SessionInfoResponse(BaseModel):
    session_id: str
    original_prompt: str
    turn_count: int
    is_complete: bool
    created_at: str


class SessionData:
    def __init__(self, state: ConversationState, refiner: PromptRefiner) -> None:
        self.state = state
        self.refiner = refiner
        self.created_at = datetime.now()
        self.last_question: str = ""


app = FastAPI(
    title="Prompt Refinement API",
    description="Conversational prompt refinement / prompt optimisation service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: Dict[str, SessionData] = {}
SESSION_TIMEOUT = timedelta(minutes=30)


def _cleanup_old_sessions() -> None:
    now = datetime.now()
    expired = [
        sid for sid, data in sessions.items() if now - data.created_at > SESSION_TIMEOUT
    ]
    for sid in expired:
        del sessions[sid]


def _get_session(session_id: str) -> SessionData:
    _cleanup_old_sessions()
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]


@app.post("/start", response_model=StartSessionResponse)
async def start_session(request: StartSessionRequest) -> StartSessionResponse:
    refiner = PromptRefiner(max_turns=request.max_turns)
    state = refiner.start(request.prompt)
    state, question, suggestions = refiner.step(state)

    session_data = SessionData(state=state, refiner=refiner)
    session_data.last_question = question
    sessions[state.session_id] = session_data

    return StartSessionResponse(
        session_id=state.session_id,
        message=question
        or "Your prompt looks comprehensive! Ready to generate the refined version.",
        is_complete=state.is_complete,
        suggestions=suggestions,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    session = _get_session(request.session_id)
    state = session.state
    refiner = session.refiner

    state = refiner.process_response(state, request.message)
    if state.is_complete and state.turn_count >= state.max_turns:
        return ChatResponse(
            session_id=request.session_id,
            message=(
                "Thanks! I have enough context. You can now finalize to get your "
                "refined prompt."
            ),
            is_complete=True,
            suggestions=[],
            turn_count=state.turn_count,
        )

    state, question, suggestions = refiner.step(state)
    session.state = state
    session.last_question = question

    return ChatResponse(
        session_id=request.session_id,
        message=question or "Ready to finalize!",
        is_complete=state.is_complete,
        suggestions=suggestions,
        turn_count=state.turn_count,
    )


@app.post("/finalize", response_model=FinalizeResponse)
async def finalize(request: FinalizeRequest) -> FinalizeResponse:
    session = _get_session(request.session_id)
    state = session.state
    refiner = session.refiner

    result: RefinedPrompt = refiner.finalize(state)
    del sessions[request.session_id]

    return FinalizeResponse(
        session_id=request.session_id,
        original_prompt=result.original,
        refined_prompt=result.refined,
        summary=result.summary,
        turn_count=result.conversation_turns,
        extracted_dimensions=result.extracted_dimensions,
    )


@app.get("/session/{session_id}", response_model=SessionInfoResponse)
async def get_session_info(session_id: str) -> SessionInfoResponse:
    session = _get_session(session_id)
    state = session.state
    return SessionInfoResponse(
        session_id=session_id,
        original_prompt=state.original_prompt,
        turn_count=state.turn_count,
        is_complete=state.is_complete,
        created_at=session.created_at.isoformat(),
    )


@app.delete("/session/{session_id}")
async def delete_session(session_id: str) -> Dict[str, str]:
    if session_id in sessions:
        del sessions[session_id]
        return {"message": "Session deleted"}
    raise HTTPException(status_code=404, detail="Session not found")


@app.get("/health")
async def health_check() -> Dict[str, object]:
    return {"status": "healthy", "active_sessions": len(sessions)}

