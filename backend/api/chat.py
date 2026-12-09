from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from backend.orchestration.workflow import run_workflow
from backend.security.authentication import User, get_current_user

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    strategy: Literal["vector", "graph", "hybrid"] = "hybrid"  # adaptive routing is added in week 8


@router.post("/chat")
def chat(req: ChatRequest, request: Request, user: User = Depends(get_current_user)) -> dict:
    return run_workflow(request.app.state.workflow, req.question, user.as_dict(), req.strategy)
