# core 架构

本文只描述与游戏无关的部分。DNF 的域模型与行为规则见 `docs/games/dnf/`（本地维护）。

## 1. 依赖方向

只允许一个方向：

```
app  ──▶  games/<name>  ──▶  core
```

- `core` 不 import `games` / `app`，不知道 "dnf"、"深渊"、"F10" 这些词。
- `games/<name>` 可以 import `core` 的协议与工具。
- `app` 负责选择插件、加载配置、组装对象、处理 CLI。
- 插件之间不互相 import。

`core` 保持零游戏知识是这份设计的唯一硬约束。任何"就一个特判"的改动都应该放进 `games/<name>/`。

## 2. 目录

```
game-autopilot/
├── pyproject.toml
├── uv.lock
├── config/
│   ├── default.yaml              # 通用默认值（不含游戏配置）
│   ├── profiles/
│   │   ├── high.yaml             # CUDA + ultralytics
│   │   └── cpu.yaml              # ONNX Runtime
│   └── games/
│       └── dnf/
│           ├── default.yaml      # DNF 默认配置
│           └── profiles/
│               └── cpu.yaml      # DNF 的 CPU 覆盖
├── docs/
│   ├── README.md                 # 项目级：目标、决策、索引
│   ├── core/
│   │   ├── architecture.md
│   │   └── contracts.md
│   └── games/dnf/                # 本地维护，不入库
│       ├── domain.md
│       └── behaviors.md
├── src/game_autopilot/
│   ├── core/
│   │   ├── capture/              # base.py（协议）、window.py、mss.py、dxgi.py
│   │   ├── controls/             # base.py、keyboard_mouse.py、movement.py
│   │   ├── vision/               # base.py、ultralytics.py、onnx.py、ocr.py
│   │   ├── recovery/stuck.py
│   │   ├── actions.py
│   │   ├── observation.py
│   │   ├── state_machine.py
│   │   ├── workflow.py
│   │   ├── execution.py
│   │   ├── telemetry.py
│   │   ├── types.py
│   │   ├── logging.py
│   │   ├── config.py
│   │   ├── ports.py
│   │   └── runtime.py
│   ├── games/
│   │   └── dnf/
│   │       ├── plugin.py
│   │       ├── config.py
│   │       ├── perception.py
│   │       ├── states.py
│   │       ├── keymap.py
│   │       ├── rotation.py
│   │       ├── policies/
│   │       │   ├── abyss.py
│   │       │   ├── white_map_doors.py
│   │       │   ├── white_map.py
│   │       │   └── room_progress.py
│   │       ├── flows/
│   │       │   ├── continue_prompt.py
│   │       │   ├── dungeon_entry.py
│   │       │   ├── character_switch.py
│   │       │   ├── mystery_shop.py
│   │       │   ├── bag_cleaner.py
│   │       │   └── card_flip.py
│   │       └── nav/
│   │           ├── minimap.py
│   │           └── doors.py
│   └── app/
│       ├── cli.py
│       ├── bootstrap.py          # 组装 runtime
│       ├── config_loader.py      # 合并 profile + 交给插件校验
│       └── hardware.py
├── tools/                        # 冒烟脚本与工具
```

注意命名：`controls/` 而不是 `input/`，避免与内置 `input` 混淆；执行层叫 `execution.py`，不叫 `io.py`。

## 3. 模块职责

| 模块 | 职责 | 明确不做 |
|---|---|---|
| `core/capture` | 抓取窗口客户区，返回 `Frame`；窗口查找与前台判断 | 不认识游戏画面内容 |
| `core/controls` | 键鼠注入、人性化延迟、贝塞尔鼠标、像素→按住时长 | 不决定按什么键 |
| `core/vision` | 检测器/OCR 适配，返回带标签的原始结果 | 不做标签→语义角色的映射（在插件里） |
| `core/actions` | 语义动作定义 | 不含任何按键名 |
| `core/observation` | 通用观测模型与几何查询（最近目标、边缘距离、方向） | 不含具体游戏字段 |
| `core/state_machine` | 通用状态机：转移规则 + 进入/退出钩子 | 不含具体状态定义 |
| `core/workflow` | 长流程协议、Runner、超时/重试/优先级、`Timers` | 不含具体流程 |
| `core/execution` | `ActionExecutor`：动作 → 键鼠调用；前台守卫 | 不做决策 |
| `core/recovery/stuck` | 帧差卡住检测 + 分级恢复 | 不知道当前是"卡门"还是"卡怪" |
| `core/runtime` | 主循环、暂停、热键、焦点、统计、telemetry | 不含任何游戏分支 |
| `core/config` | 通用配置模型（window/capture/detection/controls/debug/logging） | 不含具体游戏字段 |
| `games/<name>/*` | 该游戏的全部知识 | 不直接操作屏幕/键盘（通过 core 能力） |
| `app/*` | 选择插件、配置合并与校验、CLI、组装 | 不含策略逻辑 |

## 4. 命名规范

**文件**

- 全小写 snake_case，名词或名词短语：`mystery_shop.py`、`character_switch.py`
- 一个文件一个主类；工厂函数放同文件，命名 `create_xxx`
- 禁止拼音（`xunli`）、缩写（`dgn`）、无意义前缀（`new_` / `old_`）

**类**

- 角色后缀：`Perception` / `Policy` / `Workflow` / `Detector` / `Handler` / `Settings`
- 数据类无后缀：`Observation`、`Entity`、`Action`

**方法**

- 动词开头：`observe`、`tick`、`step`、`enter_dungeon`、`switch_character`
- 布尔：`is_` / `has_` / `can_` / `should_`
- 事件钩子：`on_enter` / `on_exit` / `on_run_start`，不要 `_on_xxx_action` 这类混合命名

**枚举**

- 成员全大写，取语义而不是画面文字：`CONTINUE_PROMPT` 而不是 `MENU`

**配置键**

- 与字段名 1:1，全部 snake_case；后端用 `backend` 而不是 `method`
- 方向统一 `Direction.LEFT/RIGHT/UP/DOWN`，不再用 `'left'` 字符串

规则：动作只按"策略每帧产出"和"工作流逐帧推进"两种形态存在，不再用一帧内的大分支方法。

## 5. 组装顺序（bootstrap）

```
load yaml
  └─ merge profile (high/cpu)
  └─ CoreConfig.validate
  └─ plugin.config_model.validate(raw[plugin.id])
build services
  ├─ WindowInfo, ScreenSource, Detector, OcrEngine
  └─ InputDevice, ActionExecutor
plugin.create(GameDeps)
  └─ Perception, StateMachine, Policy, Workflows, KeyMap
GameRuntime(core_cfg, game_components, services)
  └─ run()
```

依赖全部显式传入，任何组件不得在构造函数里自行读配置文件或 compute 全局单例。
