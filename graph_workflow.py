"""LangGraph workflow definition — orchestrates the multi-agent pipeline."""

from langgraph.graph import StateGraph, START, END
from state import AgentState

from agents.task_decomposer import task_decomposer
from agents.info_retriever import info_retriever
from agents.data_analyzer import data_analyzer
from agents.strategy_generator import strategy_generator


async def task_decomposer_node(state: AgentState) -> AgentState:
    """Node 1: Decompose user query into sub-tasks."""
    return await task_decomposer(state)


async def info_retriever_node(state: AgentState) -> AgentState:
    """Node 2: Fetch market data, news, and fundamentals."""
    return await info_retriever(state)


async def data_analyzer_node(state: AgentState) -> AgentState:
    """Node 3: Compute technical indicators and analyze."""
    return await data_analyzer(state)


async def strategy_generator_node(state: AgentState) -> AgentState:
    """Node 4: Generate investment strategy recommendations."""
    return await strategy_generator(state)


def should_skip_retrieval(state: AgentState) -> str:
    """Conditional routing: skip retrieval if tasks don't need it."""
    for t in state.get("sub_tasks", []):
        if t["agent"] in ("market_data", "news", "fundamental"):
            return "info_retriever"
    return "data_analyzer"


def should_skip_analysis(state: AgentState) -> str:
    """Conditional routing: skip analysis if no technical task."""
    for t in state.get("sub_tasks", []):
        if t["agent"] == "technical":
            return "data_analyzer"
    return "strategy_generator"


def build_workflow() -> StateGraph:
    r"""Build and compile the multi-agent LangGraph workflow.

    Workflow structure:
        START
          |
    task_decomposer
          |
    (conditional: needs retrieval?)
       /        \
    info     data_analyzer
    retriever      |
       \         /
    (conditional: needs technical?)
         /      \
    data       strategy
    analyzer   generator
         \      /
    strategy_generator
          |
         END
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("task_decomposer", task_decomposer_node)
    workflow.add_node("info_retriever", info_retriever_node)
    workflow.add_node("data_analyzer", data_analyzer_node)
    workflow.add_node("strategy_generator", strategy_generator_node)

    # Define edges
    workflow.add_edge(START, "task_decomposer")

    workflow.add_conditional_edges(
        "task_decomposer",
        should_skip_retrieval,
        {
            "info_retriever": "info_retriever",
            "data_analyzer": "data_analyzer",
        },
    )

    workflow.add_conditional_edges(
        "info_retriever",
        should_skip_analysis,
        {
            "data_analyzer": "data_analyzer",
            "strategy_generator": "strategy_generator",
        },
    )

    workflow.add_edge("data_analyzer", "strategy_generator")
    workflow.add_edge("strategy_generator", END)

    return workflow.compile()


# Singleton compiled graph
app = build_workflow()
