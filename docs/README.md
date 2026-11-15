# game-autopilot 设计文档

> 项目：`H:\AI\game-autopilot`（uv + pyproject）
> 分层：`core/`（与游戏无关）、`games/<name>/`（游戏插件）、`app/`（CLI 与组装）
> 文档按职责拆分：本文件记录项目级目标与决策，具体架构见 `core/`，DNF 规则见 `games/dnf/`。

## 1. 目标

1. `core/` 对具体游戏零知识：换游戏只替换 `games/<name>/`，不改运行时。
2. 新游戏接入 = 实现 4 个协议（`Perception` / `Policy` / `Workflow` / `GamePlugin`）+ 一份 pydantic 配置模型。
3. 命名统一：英文全称、无拼音缩写、魔法字符串全部枚举化。
4. 长流程改为逐帧推进，暂停与热键随时生效。
5. 配置强类型：YAML 写错在启动时报错，而不是运行到一半 `AttributeError`。

**非目标**：行为树、强化学习、端到端模型决策；模型训练与标注链路不放在本仓库。

## 2. 设计原则

- **依赖方向单一**：`app → games/<name> → core`，`core` 不反向依赖。
- **语义优先**：策略只产出 `Move` / `Attack` / `Press` 这类语义动作，按键名只来自 `KeyMap`。
- **感知与决策分离**：模型类别在插件里映射成语义 `Observation`，核心不认识具体游戏标签。
- **等待不阻塞**：所有超时、重试、延迟使用 `Timers`，由主循环逐帧推进。
- **配置即契约**：pydantic 模型定义字段、默认值和跨字段约束；未知字段直接报错。
- **可观测**：中文结构化日志 + 每帧 JSONL telemetry + 分段耗时统计。

## 3. 关键决策

### 3.1 核心与游戏分离

`core` 只提供捕获、输入、视觉适配、状态机、工作流、执行和恢复；所有游戏规则放在 `games/<name>/`。新增游戏不需要修改核心运行时。

### 3.2 逐帧工作流

进图、换角色、通关结算、商店、背包、翻牌等长流程统一实现为 `Workflow.step()`，返回 `RUNNING` / `DONE` / `FAILED`。主循环每帧推进一次，暂停与停止热键随时生效，不存在 `sleep` 式阻塞。

### 3.3 配置使用 pydantic v2

核心配置与游戏配置分开：`core/config.py` + `games/<name>/config.py`。启用 `extra="forbid"` 和跨字段校验，默认值集中在模型里，业务代码不再写 `getattr(..., default)` 兜底。

### 3.4 轻量验证

当前以实机验证 + 行为清单 + JSONL telemetry 为主，不引入重型测试框架。冒烟脚本位于 `tools/`，覆盖导入、运行时、流程和策略装配。

## 4. 文档索引

**core（与游戏无关）**

| 文档 | 内容 |
|---|---|
| [core/architecture.md](./core/architecture.md) | 分层、目录、依赖规则、模块职责、命名规范、组装顺序 |
| [core/contracts.md](./core/contracts.md) | 协议、动作代数、观测模型、运行时、工作流、配置组合、telemetry |

**DNF 专属文档（本地维护，不入库）**

- `docs/games/dnf/domain.md`：枚举、标签映射、状态转移、按键表、刷图策略、工作流、配置
- `docs/games/dnf/behaviors.md`：行为约束与实机踩坑清单

## 5. 工具链

- Python `>= 3.10`
- 依赖管理：`uv`，`pyproject.toml` + `uv.lock`
- 可选依赖组：`gpu`（CUDA + Ultralytics）、`cpu`（ONNX Runtime）
- 包布局：`src/game_autopilot/`，可编辑安装
- 入口：`autopilot = "game_autopilot.app.cli:main"`
- 冒烟脚本：`tools/smoke_*.py`

## 6. 关键术语

| 术语 | 含义 |
|---|---|
| `Observation` | 一帧的语义化结果：玩家、敌人、出口、拾取物、UI 标记 |
| `Policy` | 根据观测和状态产出语义动作 |
| `Workflow` | 逐帧推进的长流程 |
| `GamePlugin` | 组装某个游戏的感知、策略、工作流和配置 |
| `Action` | 语义动作，如 `Move` / `Attack` / `UseAbility` / `Press` / `Click` |
| `RoomProgress` | 白图的房间层状态：清怪、推进、Boss |
| `WhiteMapDoorPolicy` | 白图门导航：小地图 + 地面传送圆环 |
