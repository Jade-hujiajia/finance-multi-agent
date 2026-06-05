"""Strategy Generation Agent — generates investment strategy recommendations."""

from functools import cached_property
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState
from config import config
from interfaces import Agent

SYSTEM_PROMPT = """你是一个资深投资策略顾问。结合市场数据、技术分析结果和用户股票池，生成个性化的投资策略建议。

## 策略生成原则
1. 基于技术面和基本面的客观数据进行分析
2. 考虑持仓分散化，控制单只股票风险敞口
3. 区分短期（1-4周）、中期（1-3月）、长期（3-12月）策略
4. 明确风险提示，不构成投资建议
5. 使用中文，语言专业但易于理解

## 输出格式
请按以下结构组织你的回复：
### 市场概况
### 个股推荐（含评分和理由）
### 策略建议（区分短中长期）
### 风险提示
"""


class StrategyGeneratorAgent(Agent):
    """Generates investment strategy based on all upstream analysis."""

    @property
    def name(self) -> str:
        return "strategy_generator"

    @cached_property
    def llm(self):
        return ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            model=config.LLM_MODEL,
            temperature=0.3,
        )

    async def __call__(self, state: AgentState) -> AgentState:
        user_query = state.get("user_query", "")
        stock_pool = state.get("stock_pool", [])
        market_data = state.get("market_data", {})
        analysis = state.get("analysis", {})
        sub_tasks = state.get("sub_tasks", [])

        pool_text = "\n".join(
            f"- {s['name']}({s['code']})" for s in stock_pool
        )

        quote_text = "\n".join(
            f"- {v.get('name', k)}: 最新价{v.get('price', '-')} 涨跌幅{v.get('change_pct', '-')}% PE{v.get('pe', '-')}"
            for k, v in market_data.items()
        ) if market_data else "暂无行情数据"

        analysis_text = analysis.get("trend_analysis", "暂无技术分析") if isinstance(analysis, dict) else str(analysis)

        score_info = ""
        if isinstance(analysis, dict) and analysis.get("recommendation_score"):
            score_info = f"\n综合技术评分: {analysis['recommendation_score']:.1f}/100"

        user_msg = f"""用户问题：{user_query}

## 股票池
{pool_text}

## 实时行情
{quote_text}

## 技术分析结果
{analysis_text}
{score_info}

请基于以上信息生成投资策略建议。"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])
            strategy = response.content.strip()
        except Exception:
            strategy = "策略生成暂时不可用。请检查API配置后重试。"

        summary = strategy[:200] + "..." if len(strategy) > 200 else strategy

        updated_tasks = []
        for t in sub_tasks:
            t = dict(t)
            if t["agent"] == "strategy":
                t["status"] = "completed"
                t["result"] = strategy
            updated_tasks.append(t)

        return AgentState(
            strategy=strategy,
            strategy_summary=summary,
            sub_tasks=updated_tasks,
            current_step="strategy_generator",
            final_response=strategy,
        )


strategy_generator = StrategyGeneratorAgent()
