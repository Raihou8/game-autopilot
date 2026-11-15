# 契约（core/ports.py 与运行时）

本文是 `core` 与 `games/*` 之间的唯一接口规格。所有代码为设计草案，实现时以本文为准、再更新本文。

## 1. 核心原则

1. `core` 不认识任何游戏名词（深渊、F10、怪物、翻牌都不行）。
2. 所有动作是**瞬时且可重入**的：一帧内执行完毕，不存在 `sleep` 类动作。等待一律用 `Timers`。
3. 每个 tick 恰好捕获一帧、检测一次；策略与流程共享这一帧。
4. 工作流活跃时，不执行策略（二者互斥）。
5. 所有输入经 `ActionExecutor`，它负责前台守卫与释放。
6. 配置只从 pydantic 模型读，禁止 `getattr(config, ..., default)`。

## 2. 基础类型

```python
# core/types.py
Point = tuple[int, int]
Size = tuple[int, int]
BBox = tuple[int, int, int, int]          # x1, y1, x2, y2

@dataclass(frozen=True)
class Frame:
    image: np.ndarray                     # BGR
    index: int
    captured_at: float                    # time.monotonic()

class Direction(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
```

## 3. 动作代数（core/actions.py）

策略只能产出下面这些动作，不能直接按键：

```python
@dataclass(frozen=True)
class Stop: ...

@dataclass(frozen=True)
class Move:
    direction: Direction
    distance: float | None = None         # None=持续按住；数值=按距离靠近

@dataclass(frozen=True)
class Attack: ...                         # 技能优先，否则普攻；由 CombatHandler 决定

@dataclass(frozen=True)
class UseAbility:
    count: int = 1                        # 按技能队列轮转释放

@dataclass(frozen=True)
class Press:
    key: str                              # 语义键名，经 KeyMap 翻译；仅界面流程使用

@dataclass(frozen=True)
class Click:
    point: Point
    double: bool = False

Action = Stop | Move | Attack | UseAbility | Press | Click
```

**没有 `Wait` 动作。** 需要等待时，策略/流程记录 `timers.wait(tag, seconds)` 并在下一帧检查 `timers.ready(tag)`，期间返回空动作或 `Stop()`。

## 4. 观测（core/observation.py）

```python
class EntityRole(str, Enum):
    ENEMY = "enemy"
    NPC = "npc"
    PICKUP = "pickup"
    EXIT = "exit"
    PLAYER = "player"
    UI = "ui"

@dataclass(frozen=True)
class Entity:
    label: str                            # 原始类别名，例如 "monster"、"boss_minimap"
    role: EntityRole
    confidence: float
    bbox: BBox
    center: Point
    size: Size

@dataclass(frozen=True)
class Observation:
    frame_index: int
    screen: Size
    player: Entity | None
    entities: Mapping[EntityRole, tuple[Entity, ...]]
    ui: frozenset[str]                    # 界面标记，由插件定义枚举后转字符串
    raw: Mapping[str, tuple[Entity, ...]] # 按模型名分组的原始结果，调试用
```

- `ui` 在 core 里就是字符串集合，core 不定义具体标记。
- `labels` / `role` 的映射完全在插件里（例如 [dnf/domain.md](../games/dnf/domain.md)）。
- `player` 允许为 `None`（模型漏检），策略必须处理这种情况。

几何查询放 core 的自由函数，避免各策略各写一份：

```python
def nearest(entities: Sequence[Entity], origin: Point) -> Entity | None: ...
def distance(a: Point, b: Point) -> float: ...
def edge_gap_x(a: Entity, b: Entity) -> float: ...    # 忽略宽度后的水平间距
def direction_towards(origin: Point, target: Point, deadzone: float) -> Direction: ...
```

## 5. 感知（core/ports.py）

```python
class Perception(Protocol):
    def observe(self, frame: Frame) -> Observation: ...
    def reset(self) -> None: ...
```

实现位置：插件的 `Perception`（例如 `games/dnf/perception.py`）。它负责：

- 调用 `core.vision.Detector` 得到原始结果；
- 把原始类别映射到 `EntityRole`；
- 计算玩家位置（含漏检兜底）；
- 生成 `ui` 标记（如 `CONTINUE_PROMPT`、`CARD_FLIP`、`SHOP`）；
- 过滤小地图区域内的误检。

## 6. 策略（core/ports.py）

```python
class Policy(Protocol):
    def tick(self, ctx: StepContext) -> Sequence[Action]: ...
    def on_enter_state(self, state: str, ctx: StepContext) -> None: ...
    def on_exit_state(self, state: str, ctx: StepContext) -> None: ...
    def on_run_start(self) -> None: ...
    def on_run_end(self, reason: str) -> None: ...
```

- `tick` 每帧调用一次，必须无阻塞、无 IO 直连（只能通过 `ctx`）。
- 状态名由插件定义，core 只当作字符串传递。
- 策略内部可以持有历史、防抖、目标记忆等状态，但必须实现 `on_run_start` 重置。

## 7. 工作流（core/workflow.py）

```python
class WorkflowStatus(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

@dataclass(frozen=True)
class WorkflowPolicy:
    priority: int = 0
    timeout: float | None = None          # 从首次 RUNNING 开始计
    max_attempts: int = 1
    cooldown: float = 0.0                 # 结束后多久不再触发

class Workflow(Protocol):
    id: str
    policy: WorkflowPolicy
    def is_active(self, ctx: StepContext) -> bool: ...
    def step(self, ctx: StepContext) -> WorkflowStatus: ...
    def reset(self) -> None: ...
```

语义：

- `is_active` 每帧按 `priority` 从高到低询问；返回 True 即接管本帧。
- `step` 必须立即返回：`RUNNING` 表示下一帧继续；`DONE` / `FAILED` 由 Runner 处理收尾与重试。
- **不允许**在 `step` 里循环、sleep、连续按一串键。需要"按一下、等 0.6 秒、再看画面"时，返回 `RUNNING` 并用 `timers`。
- `timeout` 到期自动判 `FAILED`，避免用 `for retry in range(3)` + `sleep` 阻塞主循环。
- `cooldown` 用于避免同一个流程每帧反复触发。

`WorkflowRunner` 负责：选择、超时、重试、失败计数、日志、telemetry 标注。工作流内部不再自己写"连续失败几次停程序"。

## 8. 运行上下文与服务

```python
@dataclass(frozen=True)
class Services:
    window: WindowInfo
    capture: ScreenSource
    detector: Detector | None
    ocr: OcrEngine | None

@dataclass
class StepContext:
    frame: Frame
    obs: Observation
    state: str
    services: Services
    io: GameIO
    timers: Timers
    log: logging.Logger
    stop_requested: bool = False

    def request_stop(self, reason: str) -> None: ...
```

```python
class Timers:
    def wait(self, tag: str, seconds: float) -> None: ...
    def ready(self, tag: str) -> bool: ...
    def elapsed(self, tag: str) -> float: ...
    def clear(self, tag: str | None = None) -> None: ...
```

`Timers` 基于 `ctx.frame.captured_at`，不读系统时间，回放时可注入。

## 9. 执行器（core/execution.py）

```python
class GameIO(Protocol):
    def execute(self, actions: Sequence[Action]) -> None: ...
    def press(self, key: str) -> bool: ...          # 返回是否真的发出
    def hold(self, direction: Direction) -> None: ...
    def approach(self, direction: Direction, pixels: float) -> None: ...
    def stop(self) -> None: ...
    def move_mouse(self, point: Point) -> None: ...
    def click(self, point: Point, double: bool = False) -> None: ...
    def release_all(self) -> None: ...
    def is_foreground(self) -> bool: ...
```

`ActionExecutor` 的动作映射：

| 动作 | 调用 |
|---|---|
| `Stop` | `movement.stop()` |
| `Move(d, None)` | `movement.hold(d)` |
| `Move(d, n)` | `movement.approach(d, n)` |
| `Attack` | `CombatHandler.attack()` |
| `UseAbility(n)` | `ability_queue.use_next(n)` |
| `Press(k)` | `controls.press(keymap.resolve(k))` |
| `Click(p)` | `controls.click(p)` |

硬性规则：

- 每次注入前检查 `is_foreground()`；不在前台则整批丢弃并记录 `input_blocked`，防止误操作其他窗口。
- `ReleaseAll` 在暂停、停止、异常退出时必调；`finally` 保证。
- 按键名只能来自 `KeyMap`，策略里不允许出现 `"x"`、`"f10"` 字面量。

## 10. 按键表（core/controls/keymap.py）

```python
@dataclass(frozen=True)
class Ability:
    id: str
    keys: tuple[str, ...]                 # 单键或组合键序列
    cooldown: float
    labels: frozenset[str] = frozenset()  # 对这些目标类别才使用
    max_per_trigger: int = 1

@dataclass(frozen=True)
class KeyMap:
    move: Mapping[Direction, str]
    attack: str
    jump: str | None
    ui: Mapping[str, str]                 # "continue" / "return_town" / "pickup" / ...
    abilities: Sequence[Ability]

    def resolve(self, ui_action: str) -> str: ...   # 查 ui 表；缺失直接抛 KeyError
```

`AbilityQueue`（core）只做冷却与轮转；"遇到 boss 放两个技能"这类目标策略属于插件的 `CombatHandler` 参数。

## 11. 状态机（core/state_machine.py）

```python
Condition = Callable[[Observation], bool]
Hook = Callable[[StepContext], None]

class StateMachine(Generic[StateT]):
    def add(self, source: StateT, target: StateT, when: Condition, priority: int = 0) -> None: ...
    def on_enter(self, state: StateT, hook: Hook) -> None: ...
    def on_exit(self, state: StateT, hook: Hook) -> None: ...
    def update(self, obs: Observation, now: float) -> StateT: ...
    def force(self, state: StateT) -> None: ...
```

- 条件只接收 `Observation`，不得有副作用（条件内修改状态会导致不可预测的转移）。
- 转移按 `priority` 降序匹配，第一个命中即跳转；一帧最多跳一次。
- 进入/退出钩子由运行时调用，条件里不允许触发 IO。

## 12. 运行时（core/runtime.py）

```python
def step(self) -> None:
    frame = self.services.capture.grab(self.services.window.client_rect)
    obs = self.perception.observe(frame)
    ctx = self._context(frame, obs)

    if not self.io.is_foreground():
        self.io.release_all()
        self._telemetry.blocked(frame)
        return

    workflow = self.workflows.active(ctx)
    if workflow is not None:
        self.workflows.step(workflow, ctx)   # 内部处理 RUNNING/DONE/FAILED/超时/重试
        self._telemetry.frame(ctx, workflow=workflow.id)
        return

    previous = self._state
    self._state = self.states.update(obs, ctx.frame.captured_at)
    ctx.state = self._state
    if self._state != previous:
        self.policy.on_exit_state(previous, ctx)
        self.policy.on_enter_state(self._state, ctx)

    actions = self.policy.tick(ctx)
    self.io.execute(actions)
    self._telemetry.frame(ctx, actions=actions)
```

主循环只做：焦点守卫 → `step()` → 帧率控制 → 热键/暂停 → 停止条件检查。

停止条件：`ctx.stop_requested`、`max_consecutive_errors`、外部热键、`running=False`。停止时统一走 `finally`：`release_all()` → 关闭捕获 → 记录原因 → telemetry flush。

## 13. 遥测（core/telemetry.py）

每帧一行 JSONL，用于行为回归与事后排障：

```json
{"frame":128,"t":12.34,"state":"COMBAT","workflow":null,
 "player":[530,410],"target":{"label":"monster","center":[700,400]},
 "actions":[{"kind":"move","dir":"right","distance":90.0}],
 "input_blocked":false}
```

- 默认关闭，`debug.telemetry=true` 开启。
- 回归脚本按 `[state, workflow, actions]` 三元组做序列 diff，忽略时间与置信度。
- 该文件不参与业务逻辑，删除后程序行为不变。

## 14. 配置组合

```python
# core/config.py
class CoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str = "high"
    window: WindowSettings
    capture: CaptureSettings
    detection: DetectionSettings
    controls: ControlSettings
    debug: DebugSettings = DebugSettings()
    logging: LoggingSettings = LoggingSettings()

# app/config_loader.py
def load(path: Path, plugin: GamePlugin, profile: str | None) -> LoadedConfig:
    raw = deep_merge(yaml(default), yaml(profile_file))
    core = CoreConfig.model_validate({k: raw[k] for k in CORE_KEYS})
    game = plugin.config_model.model_validate(raw[plugin.id])
    return LoadedConfig(core=core, game=game)
```

根 YAML 结构：

```yaml
# 以下为示例：插件 id 为 dnf 时的根配置
plugin: dnf                 # 选择插件，对应 games/<id>/
profile: high               # 或由 CLI --profile 覆盖

window:   { title: "地下城与勇士：创新世纪" }
capture:  { backend: dxgi, monitor: 1 }
detection:{ device: cuda, backend: ultralytics, models: { ... } }
controls: { humanize: true, random_delay_range: [0.02, 0.08] }
debug:    { enabled: false, telemetry: false }
logging:  { level: INFO, dir: logs }

dnf:                        # 交给 games/dnf/config.py 校验
  dungeon: { ... }
  characters: { ... }
  ...
```

校验示例（写在模型里，不写在业务代码里）：

- `capture.backend ∈ {mss, dxgi}`；
- `detection.backend=onnxruntime` → `device` 必须是 `cpu`，且所有模型后缀为 `.onnx`；
- `target_fps > 0`；
- `dungeon.mode ∈ {abyss, white_map}`；
- `abilities` 的键集合非空、冷却 > 0；
- 未知字段直接报错（`extra="forbid"`），拒绝静默忽略配置错误。

## 15. 错误与生命周期

- `Perception.observe` / `Policy.tick` / `Workflow.step` 抛异常：记录完整堆栈 + 当前帧号，计数 `consecutive_errors`，超过 10 次停止。
- 单个 tick 异常不得让主循环退出，也不得被静默吞掉，否则会掩盖状态漂移。
- 暂停：停止发键、清空移动状态、暂停计时器；恢复后不补发。
- 退出：`release_all()` → 释放相机/捕获 → flush telemetry → 保存当日角色记录。
