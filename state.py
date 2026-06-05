"""LangGraph state definition for the multi-agent financial decision system."""

from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages


class MarketDataItem(TypedDict, total=False):
    code: str
    name: str
    price: float
    change_pct: float
    volume: float
    high: float
    low: float
    open: float
    pre_close: float
    pe: Optional[float]
    pb: Optional[float]
    market_cap: Optional[float]


class SubTask(TypedDict):
    id: int
    description: str
    agent: str
    status: str
    result: Optional[str]


class AnalysisResult(TypedDict, total=False):
    trend_analysis: str
    technical_indicators: dict
    risk_assessment: str
    sector_analysis: str
    recommendation_score: float


class AgentState(TypedDict, total=False):
    """State shared across all agents in the workflow."""

    messages: Annotated[list, add_messages]
    user_query: str

    stock_pool: list[dict]

    sub_tasks: list[SubTask]

    market_data: dict[str, MarketDataItem]

    analysis: AnalysisResult

    strategy: str
    strategy_summary: str

    data_source: str

    current_step: str

    error: str

    final_response: str
