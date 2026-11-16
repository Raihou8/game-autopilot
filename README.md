# game-autopilot

基于计算机视觉的 PC 游戏自动化运行时。核心运行时与具体游戏解耦，游戏差异通过插件接入；当前内置 **DNF（地下城与勇士：创新世纪）** 插件。

## 为什么用它

- **核心零游戏知识**：`core/` 只负责捕获、输入、视觉、状态机、工作流和执行；键位、技能、地图、UI 全部隔离在插件里（DNF 是 `games/dnf/`）。换游戏不改运行时。
- **接新游戏是写插件**：实现 4 个协议（`Perception` / `Policy` / `Workflow` / `GamePlugin`）加一份 pydantic 配置模型即可，`core` 不用动。
- **长流程不阻塞主循环**：进图、换角色、结算这类多秒流程都是逐帧 `step()` 推进，不用 `sleep`；暂停/停止热键随时生效。
- **自动选硬件档**：启动时探测 GPU，显存 ≥ 4GB 用 `high`（CUDA + Ultralytics），否则用 `cpu`（ONNX Runtime）；`--profile` 可手动指定。
- **失焦即停**：窗口不在前台时释放按键并丢弃输入，不会往别的窗口发按键。
- **可观测**：中文结构化日志；`--telemetry` 每帧写一行 JSONL（state / 实体数 / 动作），排查时直接回放。

## DNF 自动化能力

DNF 是内置插件，代码在 `games/dnf/`。目前支持深渊和白图。

```bash
uv run autopilot --mode white_map                         # 默认 doors：找门
uv run autopilot --mode white_map --white-map-nav rooms   # 房间推进 + 规划器
```

白图默认 `doors`（小地图 + 地面传送圆环）；普通房间推进用 `rooms`。两者都归 `white_map`，进图/回城/换人按 `dnf.white_map.dungeon_name` 校验是否在图内。

- **战斗**：最近目标选择、边缘距离判断、技能冷却调度、普攻兜底、目标短暂丢失记忆、方向锁定抗抖
- **深渊**：清房 → 推进 → Boss → 通关提示 → 拾取 → F10 继续
- **通关流程**：OCR 确认提示 → 背包分解 / 神秘商店 / 疲劳检查 → 拾取 → F10
- **进图**：疲劳预检、选图界面 OCR 定位目标副本、画面反馈决定走位、回城自愈
- **多角色**：选角页面按疲劳和名望筛选、当日已刷记录、自动切换技能表和移动速度
- **背包/商店/翻牌**：背包满自动分解、神秘商店自动购买并关店、结算自动翻牌
- **卡住恢复**：帧差检测 + 四级确定性恢复（反向脱离 → 换向绕行 → 原方向点按 + 跳跃 → 释放所有键）

## 架构

每个 tick 恰好捕获一帧、检测一次，策略与工作流共享这一帧：

```
捕获窗口客户区 ─▶ YOLO / ONNX 检测 ─▶ Observation（实体 / UI 标记 / 玩家位置）
                                      ▼
                                状态机更新（每帧，防抖 + 优先级）
                                      ▼
                        工作流活跃？── 是 ─▶ 工作流 step()（优先接管动作）
                                      │ 否
                                      ▼
                                策略 tick() ─▶ 语义动作
                                      ▼
                        ActionExecutor（前台守卫）─▶ 键鼠注入
```

核心约束：

- `core` 不 import `games` / `app`；游戏名词只出现在 `games/<name>/`
- 策略不直接按键，只产出语义动作（`Move` / `Attack` / `UseAbility` / `Press` / `Click`）
- 工作流互斥于策略；所有等待使用 `Timers`，不阻塞主循环
- 感知输出语义化的 `Observation`，核心不认识具体的模型类别

### 模仿学习（可选）

`learn/` 提供"用人工演示学刷图过程"的完整链路，与语义动作并存、可 A/B、可整体关闭。它学的是**刷图过程**（战斗 + 推进）；通关、换人、结算、商店等宏流程仍由确定性的 `flows/` 负责，不进模型。

为什么需要它：语义动作每帧只能表达一个动作，无法表达"跑动中同时丢技能 / 斜向走位 / 技能取消后摇"，所以手工策略的节奏必然是均匀的。学习层改用**原始按键级动作**（每帧按住哪些键 + 按下沿），这类操作才表达得出来。

| 阶段 | 入口 | 说明 |
|---|---|---|
| 录制 | `tools/record_demos.py` | 低级键盘钩子按时间戳记原始按键，过滤注入事件；逐帧复用同一套感知提特征 |
| 建库 | `tools/build_dataset.py` | 切窗口、估计动作对齐偏移（人的反应延迟）、算归一化统计 |
| 训练 | `game_autopilot.learn.train` | 双头（方向分类 + 按键多标签）、动作分块 + 历史帧；**独立 venv，不进运行时依赖** |
| 推理 | `game_autopilot.learn.policy` | ONNX Runtime，只发按键差量；置信度低或加载失败时回退确定性策略 |

一致性要求（改错会静默出问题，不会报错）：

- 特征顺序写进模型元数据，加载时与当前代码比对，不一致直接拒绝加载
- 推理必须套用训练时的 `mean`/`std`，否则表现成"模型很笨"而不是报错
- 窗口尺寸与系统缩放录制和推理必须一致，坐标是归一化的
- 动作空间不含 `F10`/`F11`/`F12`/`ESC`，误按会吞掉一次通关

```bash
uv run python tools/record_demos.py      # 录制（F8 开/关一局，F9 丢弃）
uv run python tools/build_dataset.py     # 建库
uv run python tools/smoke_learn.py       # 不依赖 torch/游戏的契约自检
```

小地图通道是否纳入特征由 `white_map.navigation` 决定（`doors` 需要），录制、推理、感知共用 `perception.needs_minimap()` 这一个判据——用命令行开关会让录制的特征维度和推理对不上。

`config/games/dnf/default.yaml` 的 `learned.enabled` 打开后接管刷图；`learned.mimic: true` 是影子模式，只推理不发键、只记分歧率，用来判断数据够不够。

## DNF 自动化能力

### 扩展点

| 协议 | 职责 |
|---|---|
| `Perception` | 把一帧转成 `Observation`：玩家、敌人、出口、拾取物、UI 标记 |
| `Policy` | 根据 `Observation` + 状态产出语义动作；不关心按键名 |
| `Workflow` | 逐帧推进的长流程（进图、结算这类） |
| `GamePlugin` | 组装游戏组件、配置模型和感知/策略/工作流 |

## 视觉与输入

- **检测**：Ultralytics（`.pt`）或 ONNX Runtime（`.onnx`），支持单模型/多模型；阈值、IOU、类别过滤全部可配
- **OCR**：RapidOCR，支持 GPU（CUDA 环境）；用于读屏上的文字信息（如提示、数值、按钮）
- **模板匹配**：固定 UI 图标匹配，支持低阈值 + 局部区域
- **捕获**：DXGI（bettercam）优先，失败自动回退 mss；只截游戏客户区
- **输入**：扫描码注入 + 随机延迟；方向键按住/松开由 `MovementController` 统一管理
- **前台守卫**：窗口失焦时释放按键并丢弃输入

## 模型

模型权重不入库，避免仓库历史被几十 MB 的 `.pt` / `.onnx` 持续撑大。把当前模型放到 `models/`，文件名与 `config/games/dnf/default.yaml` 里的 `detection.models.main.path` 保持一致；更新模型时替换文件并更新配置即可。详见 `models/README.md`。

## 快速开始

环境：Windows + Python ≥ 3.10，依赖管理使用 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync --extra gpu          # CUDA + ultralytics（高配）
uv sync --extra cpu          # ONNX Runtime（低配）

uv run autopilot --check-config     # 校验配置并打印摘要
uv run autopilot --list-windows     # 列出可见窗口标题
uv run autopilot                    # 启动（自动探测硬件选 profile）
uv run autopilot --mode abyss       # 深渊（默认）
uv run autopilot --mode white_map   # 白图
uv run autopilot --dry-run          # 只跑感知/决策/遥测，不发送输入
uv run autopilot --no-enter         # 不自动进图
```

如果 `--extra gpu` 装到的是 CPU 版 torch，需要按 PyTorch 官方说明安装对应 CUDA 版本的 wheel。

常用覆盖：

```bash
uv run autopilot -d cpu -f 10
uv run autopilot --profile cpu
uv run autopilot -c config/profiles/cpu.yaml
uv run autopilot --white-map-nav doors
```

热键：`F1` 开始/恢复，`F2` 暂停/恢复，`F3` 停止；可在 `config/default.yaml` 的 `controls.hotkeys` 修改。

## 配置

核心配置与游戏配置分离：

```
config/
├── default.yaml                    # 核心：window / runtime / capture / detection / controls / debug / logging
├── profiles/
│   ├── high.yaml                   # CUDA + ultralytics
│   └── cpu.yaml                    # ONNX Runtime
└── games/
    └── dnf/
        ├── default.yaml            # DNF：键位、角色、地下城、战斗、白图、商店、背包、翻牌、OCR
        └── profiles/
            └── cpu.yaml            # DNF 的 CPU 覆盖
```

加载顺序（后面的覆盖前面的）：

1. `config/default.yaml`
2. `config/profiles/<profile>.yaml`
3. `config/games/<plugin_id>/default.yaml`
4. `config/games/<plugin_id>/profiles/<profile>.yaml`（存在才合并）
5. `--config` / `-c` 显式覆盖

- `profile: high`（CUDA）/ `cpu`（ONNX Runtime），启动时按显存自动选择
- `detection.backend`：`ultralytics` | `onnxruntime`
- `capture.backend`：`dxgi` | `mss`
- `debug.telemetry: true` 时每帧写一行 JSONL 到 `logs/telemetry.jsonl`
- 游戏配置由对应插件的 pydantic 模型校验，未知字段直接报错；各字段含义见 yaml 里的注释

## 接入新游戏

1. 新建 `src/game_autopilot/games/<name>/`，实现 `perception.py`、`policies/`、`flows/`、`plugin.py`
2. 在 `config.py` 定义 pydantic 配置模型（默认值 + 校验）
3. 在 `config/games/<name>/default.yaml` 放默认配置
4. 在 `app/config_loader.py` 的 `PLUGIN_CONFIGS` / `PLUGIN_CLASSES` 注册插件
5. 通过 `plugin: <name>` 切换游戏；`core` 不需要任何改动

## 目录结构

```
src/game_autopilot/
├── core/                     # 游戏无关运行时
│   ├── capture/              # 窗口、DXGI、mss
│   ├── controls/             # 键鼠注入、移动控制、按键映射
│   ├── vision/               # Ultralytics、ONNX、OCR、模板匹配
│   ├── recovery/stuck.py     # 卡住检测与分级恢复
│   ├── actions.py            # 语义动作
│   ├── observation.py        # 语义观察
│   ├── state_machine.py      # 防抖 + 优先级状态机
│   ├── workflow.py           # 逐帧工作流
│   ├── execution.py          # 动作执行 + 前台守卫
│   ├── runtime.py            # 主循环
│   ├── telemetry.py          # JSONL 遥测
│   └── ports.py              # Perception / Policy / Workflow / GamePlugin 协议
├── games/dnf/                # DNF 插件
│   ├── perception.py         # 模型类别 → 语义观察
│   ├── policies/             # 各模式的推进/目标选择（深渊、白图两种导航）
│   ├── flows/                # 进图、换人、结算、商店、背包、翻牌、回城等逐帧流程
│   ├── nav/                  # 小地图、门/传送圆环、路径规划
│   └── plugin.py             # 组件组装
└── app/                      # CLI、配置加载、硬件探测、bootstrap

config/                       # 核心配置 + profiles + games/<plugin_id>/
models/                       # 本地模型权重（不入库，见 models/README.md）
data/                         # 类别表、UI/商店模板、当日角色记录
tools/                        # 工具脚本
```

## 文档

- 核心架构：`docs/core/architecture.md`
- 核心契约：`docs/core/contracts.md`

## 技术栈

Python ≥ 3.10 · pydantic v2 · Ultralytics / ONNX Runtime · RapidOCR · OpenCV · mss / bettercam（DXGI） · pydirectinput / pywin32（扫描码注入） · PyYAML · uv

## 声明

- 本项目仅用于学习和交流，研究计算机视觉、自动化测试和输入模拟相关技术。
- 本项目与游戏开发商、发行商、运营方无关联，也未获其授权或认可；游戏名称、商标、素材归各自权利人所有。
- 实现方式仅为屏幕捕获 + 键鼠模拟，不修改游戏客户端、不读写游戏内存、不拦截或修改网络数据、不绕过反作弊或安全检查。
- 请勿用于违反游戏用户协议、当地法律法规或损害他人权益的用途；请勿用于付费代练、工作室、竞技/排行榜等场景。由此产生的账号封禁、财产损失、法律责任等后果由使用者自行承担。
- 软件按“现状”提供，不保证功能正确、稳定或持续可用；识别误差可能导致误操作，请先在安全环境验证并全程留意。
- 本项目不收集或上传数据；日志、截图、模型与角色记录仅保存在本地。第三方依赖、模型与素材遵循各自许可证。
