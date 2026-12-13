from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langfuse.langchain import CallbackHandler

from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.ai.workflow import build_workflow
from app.db.session import get_db
from app.schemas.ask import AgentRequest, ChatRequest, ChatResponse, WorkflowResponse
from app.services.chat import answer, answer_stream


router = APIRouter()

langfuse_handler = CallbackHandler()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    response = answer(db, payload.question, llm)

    if response.needs_human_support:
        print("Зовём поддержку!")

    return response


@router.post("/ask/stream", response_class=EventSourceResponse)
def ask_stream(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    for text in answer_stream(db, payload.question, llm):
        yield ServerSentEvent(raw_data=text)

    yield ServerSentEvent(event="done", raw_data="done")


@router.post("/agent")
def ask_agent(
    payload: AgentRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)

    results = agent.invoke(
        {"messages": [("human", payload.question)]},
        config={
            "configurable": {
                "thread_id": payload.thread_id
            },
            "callbacks": [langfuse_handler]
        }
    )

    for message in results["messages"]:
        message.pretty_print()

    return results["structured_response"]


@router.post("/workflow")
def ask_agent_graph(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    workflow = build_workflow(db, llm)
    print(workflow.get_graph().draw_mermaid())
    result = workflow.invoke({"question": payload.question})
    return WorkflowResponse(answer=result["answer"], category=result["category"])
