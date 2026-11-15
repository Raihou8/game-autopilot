# 模型文件

模型权重体积大、更新频繁，**不提交到 Git**。仓库只保留本说明和配置里的文件名。

## 当前使用

```yaml
# config/games/dnf/default.yaml
detection:
  models:
    main:
      path: "models/best_10cls_v6.pt"
```

需要的权重文件放在本目录，例如：

```
models/
└── best_10cls_v6.pt
```

类别定义以 `data/classes.txt` 或模型自身的 `names` 为准。

## 正式版本

当前代码版本对应 `v0.1.0`，使用 `best_10cls_v6.pt`。

- 发布页：<https://github.com/Raihou8/game-autopilot/releases>
- Release 资产：`best_10cls_v6.pt`
- SHA256：`A4FC6618B249D85B0F786C2721FD9F4E96924BC15C7C0DD29585C684FA875AA1`
- 下载后放到 `models/best_10cls_v6.pt`

同目录的 `best_10cls_v6.pt.sha256` 可用于校验。发布新模型时优先发新的 Release，
不要把权重改回提交到 Git。

## 获取与更新

1. 从训练产物、团队共享目录或 Release 下载对应 `.pt` / `.onnx`。
2. 放到 `models/`，文件名与配置保持一致。
3. 切换到新模型时，更新 `config/games/dnf/default.yaml` 的 `detection.models.main.path`。
4. 旧模型留在共享目录或 Release 中，不放进 Git。

## 校验

Windows：

```powershell
Get-FileHash models\best_10cls_v6.pt -Algorithm SHA256
```

Linux / macOS：

```bash
sha256sum models/best_10cls_v6.pt
```

## 如果必须版本化

优先使用 Git LFS，而不是普通 Git：

```bash
git lfs install
git lfs track "models/*.pt"
```

注意：LFS 每次新增一个模型版本仍会上传完整权重，并占用 LFS 存储/流量配额。
