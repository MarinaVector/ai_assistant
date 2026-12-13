


from typing import Literal, TypedDict, NotRequired

from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import START, END, StateGraph
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.ai.prompts import ANSWER_AGENT_PROMPT, CLASSIFY_PROMPT, NO_ANSWER
from app.services.billing import read_payment_history, read_subscription
from app.services.knowledge import get_context


Category = Literal["knowledge", "billing"]


class WorkflowState(TypedDict):
    question: str
    category: NotRequired[Category]
    context: NotRequired[list[dict] | dict]
    answer: NotRequired[str]


class RequestCategory(BaseModel):
    category: Category


def build_workflow(db: Session, llm: BaseChatModel):
    def classifier(state: WorkflowState) -> dict:
        structured_llm = llm.with_structured_output(RequestCategory)
        result: RequestCategory = structured_llm.invoke([
            ("system", CLASSIFY_PROMPT),
            ("human", state["question"])
        ])
        print("classifier ->", result.category)
        return {"category": result.category}
    
    def search_knowledge(state: WorkflowState):
        return {"context": get_context(db, state["question"])}
    
    def get_billing_info(state: WorkflowState):
        subscription = read_subscription()
        billing_id = subscription.pop("billing_id")
        payments = read_payment_history(billing_id)

        return {"context": {"subscription": subscription, "payments": payments}}
    
    def generate_answer(state: WorkflowState):
        context = state["context"]
        if not context:
            return {"answer": NO_ANSWER}
        
        result = llm.invoke([
            ("system", ANSWER_AGENT_PROMPT),
            ("human", f"Контекст: {context}\nВопрос: {state["question"]}")
        ])

        return {"answer": result.text}
    

    graph = StateGraph(WorkflowState)
    graph.add_node("classifier", classifier)
    graph.add_node("search_knowledge", search_knowledge)
    graph.add_node("get_billing_info", get_billing_info)
    graph.add_node("generate_answer", generate_answer)

    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", lambda state: state["category"],
        {
            "knowledge": "search_knowledge",
            "billing": "get_billing_info"
        }
    )
    graph.add_edge("search_knowledge", "generate_answer")
    graph.add_edge("get_billing_info", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile()
