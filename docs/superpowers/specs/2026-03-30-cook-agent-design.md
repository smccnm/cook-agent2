# Cook Agent Design

## Goal

构建一个可本地运行的私人排菜 Agent MVP，包含 FastAPI SSE 后端、Streamlit 桌面 Web 前端、分阶段流式可观测交互，以及可降级的多策略菜谱检索链路。

## Scope

第一版覆盖以下能力：

- 接收用户自然语言输入并解析为结构化约束
- 自动生成 4 到 8 个扩展搜索关键词
- 并发执行多 query 检索并按策略瀑布流降级
- 对检索卡片去重，并尽量补齐结果数量
- 将规划结果、检索过程、检索内容、最终喂给模型的上下文实时展示在前端
- 通过 SSE 将 Node 1、Node 2、Node 3 的状态和最终菜谱流式推送给前端

第一版不强制打通但会预留完整接口的能力：

- Bing Search API 真正调用
- 依赖登录态的站点抓取

## Architecture

系统按六层划分：

1. `models.py`
   负责 Pydantic v2 数据模型，包括 Node 1 输入输出、Node 2 统一检索结果、Node 3 最终菜单结果、SSE 事件负载模型。

2. `llm/`
   负责模型适配与 Prompt 编排。
   `provider.py` 暴露统一接口，默认优先支持 Gemini，接口形状保持兼容 OpenAI 风格；
   `planner.py` 执行 Node 1 结构化提取；
   `chef.py` 执行 Node 3 流式生成。

3. `retrieval/`
   负责 Node 2 的瀑布流检索与去重。
   采用策略模式实现 `MCP -> Schema -> Bing -> Playwright` 顺序降级。

4. `agent.py`
   负责主编排函数 `process_agent_stream(user_input: str)`，串联三阶段流程并生成 SSE 事件。

5. `main.py`
   负责 FastAPI 路由和 SSE 输出，以及链路独立测试接口。

6. `app.py`
   负责 Streamlit 前端交互、状态展示、SSE 消费和流式菜谱展示。

## Data Flow

### Node 1: Planning

- 输入用户原始自然语言
- 调用详细规划 Prompt
- 输出 `UserMenuConstraints`
- 立刻推送 `planning_done` 事件

Node 1 需要重点保证：

- 搜索关键词数量充足，默认产出 4 到 8 个 query
- 不只复述原始食材，还要进行经典菜品猜想和场景扩词
- 每个 query 都应尽量绑定用户偏好和红线约束
- 前端必须展示模型最终生成的全部 search queries，便于人工核查是否扩词充分

`UserMenuConstraints` 需要包含以下核心字段：

- `available_ingredients`
- `allergies_and_dislikes`
- `flavor_preferences`
- `portion_size`
- `global_requests`
- `search_queries`

### Node 2: Retrieval

- 遍历 `search_queries`
- 每个 query 使用统一检索服务执行
- 服务内部按策略顺序降级
- 所有 query 通过 `asyncio.gather` 并发
- 每个 query 完成后推送 `retrieval_update`
- 成功结果统一标准化、去重、聚合
- 如结果不足最小数量，则基于剩余 query 候选继续补检索

### Node 3: Chef

- 将库存、忌口、宏观需求、检索卡片内容、去重后的参考数据整理为最终上下文
- 通过流式 LLM 调用持续输出 Markdown 文本块
- 每个文本块推送 `recipe_stream`
- 可选在流结束后补发结构化 `final_structured` 结果

`FinalMealPlan` 第一版固定包含以下字段：

- `plan_summary`
- `recipes`
- `inventory_audit`
- `servings`

## Retrieval Strategy Design

### Strategy 1: MCP

- 作为优先策略，封装独立 `McpRecipeRetriever`
- 第一版先完成 client 抽象、配置项、调用接口和独立测试入口
- 若本地环境缺失服务或连接失败，则平滑降级到 Schema

### Strategy 2: Schema

- 优先抓取 `xiachufang.com`
- 备选 `meishij.net`、`douguo.com`
- 不依赖 CSS class 遍历
- 只解析 HTML `head` 中的 `application/ld+json`
- 目标字段优先提取：
  - `name`
  - `recipeIngredient`
  - `recipeInstructions`
  - `url`
- 若 `recipeInstructions` 为对象数组，则转换为可读文本

### Strategy 3: Bing

- 通过 Bing Web Search API 查询 `site:xiaohongshu.com`
- 仅保留 `title` 和 `snippet`
- 禁止对返回结果做二跳访问
- 若未配置 API Key，则策略直接标记 unavailable 并降级

### Strategy 4: Playwright

- 仅在显式配置启用时执行
- 注入 stealth 和随机 User-Agent
- 动作间严格异步随机等待
- 检测 `secsdk-captcha`、`verify-bar` 等风控标记
- 一旦命中验证码或连续失败阈值，立刻熔断当前 query

## Deduplication

检索去重采用两级策略：

1. 标题标准化去重
   去除空白、全半角差异、常见装饰词、大小写差异

2. URL 指纹去重
   对标准化 URL 做指纹比对

若同一标题来自不同来源且正文内容差异显著，则保留信息更完整的一条。

## SSE Event Contract

第一版定义以下事件：

- `planning_done`
- `retrieval_update`
- `recipe_stream`
- `final_structured`
- `debug_context`
- `error`
- `done`

其中：

- `planning_done` 发送结构化约束与关键词
- `retrieval_update` 发送 query、策略、状态、卡片标题、链接、提取正文
- `debug_context` 发送喂给 Node 3 的聚合参考上下文
- `recipe_stream` 发送流式 Markdown 文本块，作为前端主展示通道
- `final_structured` 可选发送 `FinalMealPlan` JSON，供程序消费或调试
- `error` 发送可展示错误信息
- `done` 用于前端结束本次流

## Frontend Design

Streamlit 页面包括：

- 顶部输入框与提交按钮
- 会话历史区
- `Node 1 规划结果` 折叠面板
- `Node 2 检索过程` 折叠面板
- `Node 3 模型输入上下文` 折叠面板
- 主输出区用于打字机效果展示最终菜谱

前端需展示：

- 用户原始输入
- 模型提取出的结构化 JSON
- 扩展搜索关键词
- 每个 query 的检索状态
- 卡片标题超链接
- 卡片正文或摘要
- 最终输入给 Node 3 的参考内容
- 最终生成的流式 Markdown 菜谱
- 如存在 `final_structured`，可在折叠面板中展示结构化结果

## Error Handling

- 任一 query 单独失败不影响其他 query
- 高优先策略失败自动降级
- 节点级异常转为 `error` SSE 事件
- 前端在折叠面板中显示可读失败原因
- 若所有检索均失败，Node 3 仍可基于库存和用户需求生成保守菜单

## Testing Strategy

测试分为四类：

1. 单元测试
   - 模型校验
   - 去重逻辑
   - 指令与摘要标准化
   - 检索策略降级顺序

2. 集成测试
   - Agent 三阶段事件顺序
   - SSE 输出格式
   - Streamlit 消费 SSE 的解析流程

3. 链路测试
   - MCP 独立测试入口
   - Schema 独立测试入口
   - Bing 独立测试入口
   - Playwright 独立测试入口
   - Provider 独立测试入口

要求：

- 每一条检索链路都需要有独立测试入口，不仅是 MCP
- 链路测试结果需要明确展示是否拿到标题、链接、正文或摘要
- 允许非 MCP 链路失败，但测试入口必须存在，便于单独验证和排障

4. 手工验证
   - 输入复杂食材和忌口
   - 查看前端是否完整展示 Node 1/2/3 过程
   - 验证打字机效果和历史记录

## Configuration

`.env.example` 预留以下变量：

- `GEMINI_API_KEY`
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `MODEL_PLANNER`
- `MODEL_CHEF`
- `MCP_BASE_URL`
- `BING_SEARCH_API_KEY`
- `BING_SEARCH_ENDPOINT`
- `ENABLE_PLAYWRIGHT_FALLBACK`
- `PLAYWRIGHT_HEADLESS`
- `XHS_COOKIE`
- `XCF_COOKIE`
- `REQUEST_TIMEOUT_SECONDS`

## Non-Goals For MVP

- 多用户鉴权
- 数据库存储
- 复杂营养学精算
- 全站通用爬虫平台化
- 自动化登录流程

## Implementation Notes

- Node 1 与 Node 3 Prompt 保持详细，不做过度删减，优先保留用户给出的长版约束
- Node 1 必须强化“经典菜品猜想扩词”，并在 prompt 中明确要求 4 到 8 个混合维度 query
- Node 3 必须包含库存分配自审文案
- Node 3 主输出采用流式 Markdown，可选追加结构化尾事件，不强制前端主区直接展示 JSON
- 所有可运行链路都需要暴露独立测试入口
- 当前仓库为空目录，第一版按新项目骨架创建
