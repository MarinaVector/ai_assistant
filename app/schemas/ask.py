from pydantic import BaseModel, Field

from app.ai.workflow import Category


class ChatRequest(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    thread_id: str


class ChatResponse(BaseModel):
    answer: str
    source_ids: list[int] = Field(
        description="ID использованных документов"
    )
    needs_human_support: bool = Field(
        description="Требуется ли помощь поддержки"
    )


class AgentResponse(BaseModel):
    answer: str
    ticket_id: int | None


class WorkflowResponse(BaseModel):
    category: Category
    answer: str
