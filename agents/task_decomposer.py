"""Task Decomposition Agent — breaks user queries into executable sub-tasks."""

import json
from functools import cached_property
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState, SubTask
from config import config
from interfaces import Agent

VALID_AGENTS = {"market_data", "fundamental", "technical", "news", "strategy"}

AGENT_ALIAS_MAP: dict[str, str] = {
    "行情": "market_data", "行情数据": "market_data", "实时行情": "market_data",
    "市场数据": "market_data", "market": "market_data",
    "基本面": "fundamental", "估值": "fundamental", "财务": "fundamental",
    "fundamentals": "fundamental",
    "技术分析": "technical", "技术指标": "technical", "技术": "technical",
    "tech": "technical", "technicals": "technical",
    "新闻": "news", "资讯": "news", "舆情": "news", "消息": "news",
    "news_feed": "news",
    "策略": "strategy", "投资建议": "strategy", "建议": "strategy",
    "strategic": "strategy",
}

SYSTEM_PROMPT = """你是一个金融投资任务拆解专家。你的职责是将用户的投资分析问题拆解为可执行的具体子任务。

## 子任务类型
- market_data: 获取市场行情数据（实时价格、涨跌幅、成交量等）
- fundamental: 获取基本面数据（PE、PB、市值等估值指标）
- technical: 技术指标分析（均线、MACD、RSI、布林带、KDJ等）
- news: 获取相关新闻资讯
- strategy: 基于分析结果生成投资策略建议

## 输出格式
请严格按照以下JSON格式输出（不要包含其他内容）：
```json
{
  "tasks": [
    {"id": 1, "description": "具体任务描述（中文）", "agent": "任务类型"}
  ]
}
```

## 示例
用户问："我的股票池里哪些股票今天表现最好？"
输出：
```json
{
  "tasks": [
    {"id": 1, "description": "获取股票池中所有股票的实时行情数据，包括最新价、涨跌幅、成交量", "agent": "market_data"},
    {"id": 2, "description": "基于实时行情数据，筛选表现最好的前3只股票", "agent": "technical"},
    {"id": 3, "description": "对表现最好的股票提供投资策略参考", "agent": "strategy"}
  ]
}
```
"""


def _validate_tasks(data: dict) -> list[dict]:
    """Validate and auto-repair LLM-generated sub-tasks.

    Checks: list not empty, id is int, agent is valid enum, description exists.
    Auto-repairs: agent aliases, string→int id, missing descriptions.
    Raises ValueError if unfixable.
    """
    tasks = data.get("tasks", [])
    if not tasks:
        raise ValueError("empty tasks list")

    repaired: list[dict] = []
    for i, t in enumerate(tasks):
        if not isinstance(t, dict):
            continue

        # Repair id
        tid = t.get("id", i + 1)
        if isinstance(tid, str):
            tid = int(tid) if tid.isdigit() else i + 1
        elif not isinstance(tid, int):
            tid = i + 1

        # Repair agent
        agent = str(t.get("agent", "")).strip().lower()
        if agent in AGENT_ALIAS_MAP:
            agent = AGENT_ALIAS_MAP[agent]
        if agent not in VALID_AGENTS:
            # Fuzzy match
            best = None
            for valid in VALID_AGENTS:
                if valid.startswith(agent) or agent.startswith(valid):
                    best = valid
                    break
            if not best:
                raise ValueError(f"unrepairable agent: {t.get('agent')}")
            agent = best

        # Repair description
        desc = t.get("description", "")
        if not desc or not str(desc).strip():
            desc = f"执行{agent}相关任务"

        repaired.append({
            "id": tid,
            "description": str(desc).strip(),
            "agent": agent,
        })

    if not repaired:
        raise ValueError("no valid tasks after repair")
    return repaired


class TaskDecomposerAgent(Agent):
    """Decomposes user query into a sequence of executable sub-tasks."""

    @property
    def name(self) -> str:
        return "task_decomposer"

    @cached_property
    def llm(self):
        return ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            model=config.LLM_MODEL,
            temperature=0.1,
        )

    async def __call__(self, state: AgentState) -> AgentState:
        query = state.get("user_query", "")
        stock_pool = state.get("stock_pool", [])

        pool_context = "\n".join(
            f"- {s['name']}({s['code']}) {s.get('market', '')}" for s in stock_pool
        ) if stock_pool else "（股票池为空）"

        user_msg = f"""用户问题：{query}

用户股票池：
{pool_context}

请将上述用户问题拆解为具体的子任务。"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])

            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            data = json.loads(content)
            validated = _validate_tasks(data)
            sub_tasks: list[SubTask] = []
            for t in validated:
                sub_tasks.append(SubTask(
                    id=t["id"],
                    description=t["description"],
                    agent=t["agent"],
                    status="pending",
                    result=None,
                ))

            return AgentState(
                sub_tasks=sub_tasks,
                current_step="task_decomposer",
            )
        except Exception:
            # Fallback: create default sub-tasks
            default_tasks: list[SubTask] = [
                SubTask(id=1, description="获取股票池实时行情数据", agent="market_data", status="pending", result=None),
                SubTask(id=2, description="进行技术指标分析", agent="technical", status="pending", result=None),
                SubTask(id=3, description="生成投资策略建议", agent="strategy", status="pending", result=None),
            ]
            return AgentState(
                sub_tasks=default_tasks,
                current_step="task_decomposer",
            )


task_decomposer = TaskDecomposerAgent()
