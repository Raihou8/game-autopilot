# 快速启动

目标：从干净环境到自动刷图跑起来，尽量少踩坑。完整架构见 [README.md](README.md)。

## 0. 前提

- Windows（捕获 / 注入依赖 Win32）
- 已安装 [uv](https://docs.astral.sh/uv/)
- 游戏已安装，能正常进城镇；首次建议窗口化 / 无边框，方便确认捕获区域
- `models/` 下模型文件齐全（高配用 `.pt`，低配用 `.onnx`）

## 1. 安装依赖

二选一：

```bash
# 高配：CUDA + ultralytics
uv sync --extra gpu

# 低配：ONNX Runtime（CPU）
uv sync --extra cpu
```

校验安装：

```bash
uv run autopilot --check-config
```

能看到插件、profile、窗口、模型、目标副本、角色列表，说明配置没问题。

## 2. 配置要点

默认核心配置 `config/default.yaml`，游戏配置在 `config/games/dnf/default.yaml`；核心 profile 覆盖在 `config/profiles/{high,cpu}.yaml`，游戏 profile 覆盖在 `config/games/dnf/profiles/<name>.yaml`（存在才合并）。启动时按显存自动选档（≥ 4 GiB 选 high），也可手动覆盖。

必须确认的几项：

1. `window.title`：游戏窗口标题，默认 `地下城与勇士：创新世纪`。先确认实际标题：

   ```bash
   uv run autopilot --list-windows
   ```

2. `detection`：
   - 高配：`backend: ultralytics`，`device: cuda`
   - 低配：必须 `backend: onnxruntime` 且 `device: cpu`，模型为 `.onnx`

3. `capture.backend`：`dxgi`（默认）或 `mss`；DXGI 初始化失败会自动回退 mss
4. `dnf.dungeon.target`：目标副本名，必须能在选图界面 OCR 到，否则不会进图
5. `dnf.characters.roles`：角色列表；技能键、移速、疲劳下限都从这里读
6. `dnf.dungeon.mode`：支持 `abyss`（深渊）/ `white_map`（白图）；生命巡礼/风暴逆鳞也用 `white_map`。白图默认 `dnf.white_map.navigation: doors`（找门），并用 `dnf.white_map.dungeon_name` 校验副本名（如「生命巡礼」）；要对比普通房间推进用 `rooms` 或 `--white-map-nav rooms`
7. `controls.hotkeys`：`start=F1`、`pause=F2`、`stop=F3`

命令行覆盖（不改 YAML）：

```bash
uv run autopilot -w "窗口标题" -d cuda -f 30
uv run autopilot -c config/profiles/cpu.yaml
uv run autopilot --profile cpu
uv run autopilot --mode white_map --white-map-nav rooms
uv run autopilot --mode white_map --white-map-nav doors
uv run autopilot -m models/best_7cls_v4.pt
```

## 3. 第一次运行（建议顺序）

### 3.1 只验证感知和决策，不按键

```bash
uv run autopilot --dry-run --telemetry
```

- 不发送任何键鼠输入
- 遥测写到 `logs/telemetry.jsonl`，可逐帧看 state / actions / input_blocked
- 确认窗口能找到、模型能加载、状态机在动，再继续

### 3.2 确认安全后，真正运行

```bash
uv run autopilot
```

运行后：

- 游戏窗口必须在前台，否则不会发任何输入（`input_blocked`）
- `F2` 暂停 / 恢复，`F3` 停止
- 不想自动进图时加 `--no-enter`

### 3.3 首次实机建议

1. 先 `--dry-run` 看一段时间，确认怪物 / 门 / 玩家位置大致正确
2. 再正常跑，但把 `dnf.dungeon.max_runs` 临时改小（如 1），避免一次刷太多
3. 关注日志：`logs/autopilot.log`

## 4. 验收

```bash
uv run autopilot --check-config   # 配置正确性
```

无头冒烟脚本（不需游戏在前台，不发真实输入）：

```bash
uv run python tools/smoke_imports.py   # 导入 / 装配 / 动作分发
uv run python tools/smoke_runtime.py   # 运行时主循环
uv run python tools/smoke_flows.py     # 各工作流
uv run python tools/smoke_phase34.py   # 阶段 3/4 流程
```

## 5. 常见问题

| 现象 | 处理 |
|---|---|
| `未找到游戏窗口` | `uv run autopilot --list-windows` 核对标题，或用 `-w` 指定 |
| 启动报模式错误 | `dnf.dungeon.mode` 只能是 `abyss` 或 `white_map` |
| ONNX 报 device 错 | cpu profile 下必须 `device: cpu` + `.onnx` 模型 |
| DXGI 初始化失败 | 自动回退 mss；或显式 `capture.backend: mss` |
| F10 从不按下 | 通关提示必须 OCR 确认；先看日志里 OCR 是否识别到「是否继续?」 |
| 角色技能没按 | 检查 `dnf.characters.roles[*].abilities` 的键和冷却；换角色后按键表会重载 |
| 疲劳不足 / 卡在城镇 | 看日志里 `town_recovery` 和换人流程的处理记录 |
| 背包 / 商店不触发 | 它们只在"通关提示"前检查一次；阈值见 `bag_cleaner` / `mystery_shop` |
| 游戏切后台后按键失效 | 设计如此：前台守卫会丢弃整批输入 |
| 缩放屏上点击偏移 | 启动时已设 DPI 感知（per-monitor v2），仍偏则检查系统缩放档位 |

## 6. 停止 / 退出

- `F3` 停止（推荐）
- `Ctrl+C` 中断（会 release 所有按键）
- 退出时自动：释放按键 → 关闭捕获 → flush telemetry → 记录当日角色刷图数

## 7. 目录与文档索引

- 入口：`src/game_autopilot/app/cli.py`
- 组装：`src/game_autopilot/app/bootstrap.py`
- 运行时主循环：`src/game_autopilot/core/runtime.py`
- DNF 插件装配：`src/game_autopilot/games/dnf/plugin.py`
- 架构与契约：`docs/core/architecture.md`、`docs/core/contracts.md`
