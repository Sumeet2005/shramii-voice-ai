"""Unified LangGraph StateGraph construction, compilation, and Mermaid export."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from agents.llm_config import configure_langsmith_tracing
from graph.checkpointer import create_in_memory_checkpointer, get_postgres_checkpointer
from graph.nodes import WorkflowNodeFactory
from graph.routing import (
    NODE_CALLING,
    NODE_DECISION,
    NODE_DETAIL,
    NODE_END,
    NODE_HUMAN_HANDOFF,
    NODE_RAG,
    route_from_calling_agent,
    route_from_decision_agent,
    route_from_detail_agent,
    route_from_dispatcher,
    route_from_rag_agent,
)
from graph.state import ShramiiWorkflowState
from rag.qa_service import RAGService
from services.call_service import CallService
from services.decision_service import DecisionService
from services.detail_service import DetailService

DEFAULT_MERMAID_PATH = Path(__file__).resolve().parent.parent / "docs" / "agent_workflow.mmd"


def build_workflow_graph(
    *,
    call_service: CallService | None = None,
    detail_service: DetailService | None = None,
    rag_service: RAGService | None = None,
    decision_service: DecisionService | None = None,
    session_getter: Callable[[], Session | None] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    use_postgres_checkpointer: bool = True,
) -> Any:
    """Build and compile the unified Shramii Voice AI LangGraph `StateGraph`.

    Graph topology:
        START -> dispatcher
        dispatcher --(cond)--> calling_agent | detail_agent | rag_agent | decision_agent | end_node
        calling_agent --(cond)--> detail_agent | rag_agent | decision_agent | end_node
        detail_agent --(cond)--> decision_agent | end_node
        rag_agent --(cond)--> decision_agent | end_node
        decision_agent --(cond)--> human_handoff | end_node
        human_handoff --> end_node
        end_node --> END
    """
    configure_langsmith_tracing()

    factory = WorkflowNodeFactory(
        call_service=call_service,
        detail_service=detail_service,
        rag_service=rag_service,
        decision_service=decision_service,
        session_getter=session_getter,
    )

    builder: StateGraph[ShramiiWorkflowState] = StateGraph(ShramiiWorkflowState)

    builder.add_node("dispatcher", factory.dispatcher_node)
    builder.add_node(NODE_CALLING, factory.calling_agent_node)
    builder.add_node(NODE_DETAIL, factory.detail_agent_node)
    builder.add_node(NODE_RAG, factory.rag_agent_node)
    builder.add_node(NODE_DECISION, factory.decision_agent_node)
    builder.add_node(NODE_HUMAN_HANDOFF, factory.human_handoff_node)
    builder.add_node(NODE_END, factory.end_node)

    builder.add_edge(START, "dispatcher")

    builder.add_conditional_edges(
        "dispatcher",
        route_from_dispatcher,
        {
            NODE_CALLING: NODE_CALLING,
            NODE_DETAIL: NODE_DETAIL,
            NODE_RAG: NODE_RAG,
            NODE_DECISION: NODE_DECISION,
            NODE_END: NODE_END,
        },
    )

    builder.add_conditional_edges(
        NODE_CALLING,
        route_from_calling_agent,
        {
            NODE_DETAIL: NODE_DETAIL,
            NODE_RAG: NODE_RAG,
            NODE_DECISION: NODE_DECISION,
            NODE_END: NODE_END,
        },
    )

    builder.add_conditional_edges(
        NODE_DETAIL,
        route_from_detail_agent,
        {
            NODE_DECISION: NODE_DECISION,
            NODE_END: NODE_END,
        },
    )

    builder.add_conditional_edges(
        NODE_RAG,
        route_from_rag_agent,
        {
            NODE_DECISION: NODE_DECISION,
            NODE_END: NODE_END,
        },
    )

    builder.add_conditional_edges(
        NODE_DECISION,
        route_from_decision_agent,
        {
            NODE_HUMAN_HANDOFF: NODE_HUMAN_HANDOFF,
            NODE_END: NODE_END,
        },
    )

    builder.add_edge(NODE_HUMAN_HANDOFF, NODE_END)
    builder.add_edge(NODE_END, END)

    active_checkpointer = checkpointer
    if active_checkpointer is None:
        active_checkpointer = (
            get_postgres_checkpointer()
            if use_postgres_checkpointer
            else create_in_memory_checkpointer()
        )

    return builder.compile(checkpointer=active_checkpointer)


def export_workflow_mermaid(
    output_path: Path | str | None = None,
    *,
    compiled_graph: Any | None = None,
) -> str:
    """Generate Mermaid source from the actual compiled graph and save it to disk."""
    graph = (
        compiled_graph
        if compiled_graph is not None
        else build_workflow_graph(use_postgres_checkpointer=False)
    )
    mermaid_src: str = graph.get_graph().draw_mermaid()

    target = Path(output_path) if output_path is not None else DEFAULT_MERMAID_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(mermaid_src.rstrip() + "\n", encoding="utf-8")
    return mermaid_src
