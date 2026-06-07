# 多 Agent 金融决策系统

基于 **LangGraph** 的多 Agent 协作式投资分析系统，通过任务拆解、信息检索、技术分析与策略生成四个 Agent 协同工作，结合用户自定义股票池，提供个性化投资决策支持。

## 架构概览

```
START → 任务拆解Agent → 条件路由 → 信息检索Agent → 条件路由 → 数据分析Agent → 策略生成Agent → END
                              │                        │
                       有数据任务则执行              有技术任务则执行
                              │                        │
                              ├── RAG 混合检索         │
                              │   ├── BM25 关键词      │
                              │   ├── ChromaDB 向量    │
                              │   ├── 时间衰减权重     │
                              │   └── LLM 重排         │
                              │                        │
                              └── 4-tier 数据源降级    │
                                  search_api → akshare │
                                  → scraper → local    │
```

## 功能特性

| 模块 | 能力 |
|------|------|
| **任务拆解 Agent** | LLM 将自然语言查询拆解为结构化子任务（JSON），含 Schema 校验 + 自动修复 + Fallback 降级 |
| **信息检索 Agent** | 4 级数据源级联（搜索API → 实时行情 → 网页抓取 → 本地数据）；实时行情、基本面、新闻全覆盖 |
| **数据分析 Agent** | MA/MACD/RSI/布林带/KDJ 技术指标计算 + LLM 综合解读 + 0-100 综合评分 |
| **策略生成 Agent** | 整合全部上游数据，生成市场概况 → 个股推荐 → 短/中/长期策略 → 风险提示四段式报告 |
| **RAG 知识增强** | BM25 关键词 + 向量语义混合召回 + 时间衰减 + LLM 逐条重排，新闻去重持久化 |
| **突发消息检测** | 价格异动 + 成交量异常 + 标题关键词三重信号联合判定 |

## 技术栈

- **LLM**: DeepSeek API（兼容 OpenAI SDK）
- **编排框架**: LangGraph（显式状态机 + 条件路由）
- **向量库**: ChromaDB（PersistentClient, cosine 距离）
- **向量模型**: BAAI/bge-small-zh-v1.5
- **关键词检索**: rank-bm25
- **数据源**: Tavily 搜索 API / akshare / 东方财富 / 本地离线数据
- **存储**: SQLite（行情、会话、新闻摄入追踪）
- **Web 界面**: FastAPI + Jinja2

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 API Key
```

`.env` 文件内容：

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-v4-pro

# 可选：搜索 API（最高优先级数据源）
SEARCH_API_KEY=tvly-your-tavily-key
SEARCH_API_PROVIDER=tavily
```

### 3. 运行

```bash
# 交互模式
python main.py

# 单次查询
python main.py --query "分析我的股票池，推荐值得关注的股票"

# 演示模式（无需 API Key，纯规则引擎）
python main.py --demo
```

### 4. 交互命令

| 命令 | 说明 |
|------|------|
| `/query <问题>` | 向系统提问 |
| `/pool` | 查看当前股票池 |
| `/add <代码> <名称> [市场]` | 添加股票 |
| `/remove <代码>` | 移除股票 |
| `/quote` | 查看实时行情 |
| `/indices` | 查看大盘指数 |
| `/analyze` | 深度分析股票池 |
| `/history` | 查看历史对话 |
| `/help` | 显示帮助 |

### 5. Web 界面

```bash
python web_app.py
# 浏览器打开 http://localhost:8000
```

## 项目结构

```
├── agents/                  # 四个 Agent 实现
│   ├── task_decomposer.py   # 任务拆解（含 Schema 校验）
│   ├── info_retriever.py    # 信息检索（含 RAG 集成）
│   ├── data_analyzer.py     # 技术分析
│   └── strategy_generator.py # 策略生成
├── tools/                   # 工具模块
│   ├── news_rag.py          # RAG 管线（BM25 + 向量 + 重排）
│   ├── search_api.py        # Tavily 搜索 API
│   ├── market_data.py       # akshare 实时行情
│   ├── scraper.py           # 东方财富网页抓取
│   ├── local_data.py        # 本地离线模拟数据
│   ├── indicators.py        # 技术指标计算
│   ├── stock_pool.py        # 股票池管理
│   └── data_store.py        # SQLite 持久化
├── graph_workflow.py        # LangGraph 状态图定义
├── state.py                 # AgentState 共享状态
├── interfaces.py            # 抽象接口（DataProvider, Agent）
├── config.py                # 配置管理
├── main.py                  # CLI 入口
├── web_app.py               # Web 入口
└── requirements.txt         # 依赖清单
```

## 降级机制

系统设计了三层降级，确保任何异常下都能产出结果：

1. **Agent 级**：每个 Agent 内部 try/except，LLM 失败时返回硬编码兜底输出，状态机不中断
2. **数据源级**：4 级优先级链自动降级（搜索API → 实时行情 → 网页抓取 → 本地离线），下游无感知
3. **顶层**：LangGraph 图执行失败时自动切到纯规则引擎（启发式评分 + 固定模板），无需 LLM

## License

MIT
