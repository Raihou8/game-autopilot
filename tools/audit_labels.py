"""标注审计：把“明显标错/标重”的目标找出来，输出 CSV + 核对图。

用法（数据集默认在 py-yolo-dnf 下，可改）：
    uv run python tools/audit_labels.py --data H:/AI/py-yolo-dnf/data
    uv run python tools/audit_labels.py --data ... --out data/audit
    # 额外用模型对照标注（需要装了 ultralytics 的 python 运行）
    python tools/audit_labels.py --data ... --model models/best_10cls_v12_m_10ep.pt

检查项：
- boss_on_pillar   boss 框是竖直光柱形状（门的光柱常被标成 boss）
- class_conflict   同一位置同时有 boss 和 door/door_boss 标注（重复/冲突）
- duplicate        同类框几乎重合
- wide_door        door 框过于扁平（可能是地面圆环或门图标）
- minimap_icon     标注落在右上角小地图区域（里面的图标不是场景目标）
- tiny            边长 <= 4px 的框
- model_diff       （可选）模型预测类别与标注不一致且置信度高

输出：
- <out>/suspects.csv       每条可疑标注一行
- <out>/<reason>.jpg       可疑框的实机核对图（红框=可疑）
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DATA = Path("H:/AI/py-yolo-dnf/data")
DEFAULT_NAMES = ["boss", "player", "monster", "door", "coin",
                 "door_boss", "xunli", "menu", "brand", "skip"]
# 旧数据集（label_frames..5）自带 classes.txt，按其中的顺序解释类别 id
SET_PAIRS = {
    "labels1": "label_frames",
    "labels2": "label_frames2",
    "labels3": "label_frames3",
    "labels4": "label_frames4",
    "labels5": "label_frames5",
    "labels6": "label_frames6",
    "labels7": "label_frames7",
    "labels8": "label_frames8",
    "val_labels": "val_frames",
}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")

PILLAR_RATIO = 1.7       # 高/宽
PILLAR_MIN_HEIGHT = 110  # px
PILLAR_MAX_WIDTH = 130   # px
PILLAR_MIN_BLUE = 0.40   # 光柱的蓝色像素占比（真 Boss/NPC 明显更低）
CONFLICT_IOU = 0.4
DUPLICATE_IOU = 0.85
WIDE_DOOR_RATIO = 0.9
MIN_SIZE = 4
NEIGHBOR_WINDOW = 30     # 同序列相邻多少帧内做类别一致性检查
NEIGHBOR_IOU = 0.7
NEIGHBOR_CLASSES = ("boss", "door", "door_boss", "monster")


@dataclass
class Box:
    cls: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def ratio(self) -> float:
        return self.height / max(self.width, 1)

    @property
    def center(self) -> tuple[int, int]:
        return (self.x0 + self.x1) // 2, (self.y0 + self.y1) // 2

    def iou(self, other: "Box") -> float:
        x0 = max(self.x0, other.x0)
        y0 = max(self.y0, other.y0)
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        inter = (x1 - x0) * (y1 - y0)
        union = self.width * self.height + other.width * other.height - inter
        return inter / max(union, 1)


def class_names(frame_dir: Path) -> list[str]:
    path = frame_dir / "classes.txt"
    if path.exists():
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        names = [name for name in names if name]
        if names:
            return names
    return list(DEFAULT_NAMES)


def load_boxes(label_path: Path, width: int, height: int) -> list[Box]:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        boxes.append(
            Box(
                cls=cls,
                x0=int(round((cx - w / 2) * width)),
                y0=int(round((cy - h / 2) * height)),
                x1=int(round((cx + w / 2) * width)),
                y1=int(round((cy + h / 2) * height)),
            )
        )
    return boxes


def find_image(frame_dir: Path, stem: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        path = frame_dir / f"{stem}{suffix}"
        if path.exists():
            return path
    return None


def asset_size(frame_dir: Path) -> tuple[int, int]:
    for path in sorted(frame_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.name.startswith("contact_sheet"):
            continue
        image = cv2.imread(str(path))
        if image is not None:
            return image.shape[1], image.shape[0]
    return 1064, 600


def blue_fraction(image, box: Box) -> float:
    """框内蓝色像素占比：门光柱远高于同尺寸的真 Boss/NPC。"""
    patch = image[max(0, box.y0):box.y1, max(0, box.x0):box.x1]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = (hue >= 85) & (hue <= 135) & (sat >= 60) & (val >= 60)
    return float(mask.mean())


def iou_of_same_class(boxes: list[Box], threshold: float) -> list[tuple[Box, Box]]:
    pairs = []
    for i, first in enumerate(boxes):
        for second in boxes[i + 1:]:
            if first.cls != second.cls:
                continue
            if first.iou(second) >= threshold:
                pairs.append((first, second))
    return pairs


def audit_set(
    label_dir: Path,
    frame_dir: Path,
    model=None,
    model_names: list[str] | None = None,
) -> list[dict]:
    names = class_names(frame_dir)
    index = {name: idx for idx, name in enumerate(names)}
    boss_ids = {index[name] for name in ("boss",) if name in index}
    door_ids = {index[name] for name in ("door", "door_boss") if name in index}
    width, height = asset_size(frame_dir)
    rows: list[dict] = []
    frame_boxes: dict[str, list[Box]] = {}

    def name_of(box: Box) -> str:
        return names[box.cls] if 0 <= box.cls < len(names) else str(box.cls)

    for label_path in sorted(label_dir.glob("*.txt")):
        stem = label_path.stem
        boxes = load_boxes(label_path, width, height)
        if not boxes:
            continue
        frame_boxes[stem] = boxes

        def add(box: Box, reason: str, note: str = "") -> None:
            rows.append(
                {
                    "reason": reason,
                    "set": label_dir.name,
                    "frame": stem,
                    "class": name_of(box),
                    "bbox": f"{box.x0},{box.y0},{box.x1},{box.y1}",
                    "size": f"{box.width}x{box.height}",
                    "note": note,
                }
            )

        image = None
        for box in boxes:
            if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height:
                add(box, "out_of_bounds", f"图像 {width}x{height}")
            if box.cls in boss_ids:
                pillar = (
                    box.ratio >= PILLAR_RATIO
                    and box.height >= PILLAR_MIN_HEIGHT
                    and box.width <= PILLAR_MAX_WIDTH
                )
                if pillar:
                    if image is None:
                        image_path = find_image(frame_dir, stem)
                        image = cv2.imread(str(image_path)) if image_path else None
                    blue = blue_fraction(image, box) if image is not None else 0.0
                    if blue >= PILLAR_MIN_BLUE:
                        add(box, "boss_on_pillar", f"h/w={box.ratio:.2f} 蓝色占比={blue:.2f}")
                cx, cy = box.center
                if cx > 940 and cy < 130:
                    add(box, "minimap_icon", "标注落在右上角小地图区域")
            if box.cls in door_ids and box.ratio <= WIDE_DOOR_RATIO:
                add(box, "wide_door", f"h/w={box.ratio:.2f}")
            if min(box.width, box.height) <= MIN_SIZE:
                add(box, "tiny", "边长过小")
            cx, cy = box.center
            if box.cls in door_ids and cx > 940 and cy < 130:
                add(box, "minimap_icon", "door 标注落在小地图区域")

        # 同类重复
        for first, second in iou_of_same_class(boxes, DUPLICATE_IOU):
            add(first, "duplicate", f"与 {second.x0},{second.y0},{second.x1},{second.y1} 重合")

        # 不同类冲突（boss vs 门）
        for box in boxes:
            if box.cls not in boss_ids:
                continue
            for other in boxes:
                if other.cls not in door_ids:
                    continue
                overlap = box.iou(other)
                if overlap >= CONFLICT_IOU:
                    add(box, "class_conflict",
                        f"与 {name_of(other)} 框重叠 IoU={overlap:.2f}")

        # 模型对照
        if model is not None and model_names is not None:
            image_path = find_image(frame_dir, stem)
            if image_path is not None:
                image = cv2.imread(str(image_path))
                if image is not None:
                    rows.extend(
                        model_disagreements(
                            image, boxes, names, model, model_names, label_dir.name, stem
                        )
                    )

    rows.extend(neighbor_conflicts(frame_boxes, names, label_dir.name))
    return rows


def neighbor_conflicts(
    frame_boxes: dict[str, list[Box]], names: list[str], set_name: str
) -> list[dict]:
    """同序列相邻帧里，同一个目标被标成了不同类别（门不会动，最容易暴露误标）。"""
    groups: dict[str, list[tuple[int, str]]] = {}
    for stem in frame_boxes:
        prefix, _, number = stem.rpartition("_")
        if not prefix or not number.isdigit():
            continue
        groups.setdefault(prefix, []).append((int(number), stem))

    def name_of(box: Box) -> str:
        return names[box.cls] if 0 <= box.cls < len(names) else str(box.cls)

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for items in groups.values():
        items.sort()
        for i, (number_i, stem_i) in enumerate(items):
            for number_j, stem_j in items[i + 1:]:
                if number_j - number_i > NEIGHBOR_WINDOW:
                    break
                for box in frame_boxes[stem_i]:
                    if name_of(box) not in NEIGHBOR_CLASSES:
                        continue
                    for other in frame_boxes[stem_j]:
                        if name_of(other) not in NEIGHBOR_CLASSES:
                            continue
                        if box.cls == other.cls:
                            continue
                        overlap = box.iou(other)
                        if overlap < NEIGHBOR_IOU:
                            continue
                        key = (stem_i, stem_j)
                        if key in seen:
                            continue
                        seen.add(key)
                        rows.append(
                            {
                                "reason": "neighbor_conflict",
                                "set": set_name,
                                "frame": stem_i,
                                "class": name_of(box),
                                "bbox": f"{box.x0},{box.y0},{box.x1},{box.y1}",
                                "size": f"{box.width}x{box.height}",
                                "note": f"{stem_j} 标为 {name_of(other)}，IoU={overlap:.2f}",
                            }
                        )
    return rows


def model_disagreements(
    image, boxes, names, model, model_names, set_name: str, stem: str
) -> list[dict]:
    results = model.predict(source=image, device=0, conf=0.35, iou=0.5, verbose=False)
    predictions = []
    for result in results:
        for item in result.boxes:
            x1, y1, x2, y2 = (int(v) for v in item.xyxy[0].tolist())
            predictions.append(
                (model_names[int(item.cls.item())], float(item.conf.item()),
                 Box(0, x1, y1, x2, y2))
            )
    rows = []
    for gt in boxes:
        for name, conf, pred in predictions:
            overlap = gt.iou(pred)
            if overlap < 0.5:
                continue
            gt_name = names[gt.cls] if gt.cls < len(names) else str(gt.cls)
            if name == gt_name:
                break
            if conf < 0.5:
                continue
            rows.append(
                {
                    "reason": "model_diff",
                    "set": set_name,
                    "frame": stem,
                    "class": gt_name,
                    "bbox": f"{gt.x0},{gt.y0},{gt.x1},{gt.y1}",
                    "size": f"{gt.width}x{gt.height}",
                    "note": f"模型判为 {name} conf={conf:.2f} IoU={overlap:.2f}",
                }
            )
            break
    return rows


def render_sheet(items: list[dict], data_root: Path, out_dir: Path, filename: str,
                 limit: int = 9) -> None:
    items = items[:limit]
    if not items:
        return
    tiles = []
    for row in items:
        frame_dir = data_root / SET_PAIRS.get(row["set"], "")
        if not frame_dir.exists():
            continue
        image_path = find_image(frame_dir, row["frame"])
        if image_path is None:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        x0, y0, x1, y1 = (int(v) for v in row["bbox"].split(","))
        pad = 80
        cx0 = max(0, x0 - pad)
        cy0 = max(0, y0 - pad)
        cx1 = min(image.shape[1], x1 + pad)
        cy1 = min(image.shape[0], y1 + pad)
        if cx1 - cx0 <= 4 or cy1 - cy0 <= 4:
            continue
        crop = np.ascontiguousarray(image[cy0:cy1, cx0:cx1]).copy()
        cv2.rectangle(crop, (x0 - cx0, y0 - cy0), (x1 - cx0, y1 - cy0), (0, 0, 255), 2)
        label = f"{row['frame']} {row['class']} {row['size']}"
        cv2.putText(crop, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)
        scale = 420 / max(crop.shape[1], 1)
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        canvas = np.zeros((300, 420, 3), np.uint8)
        canvas[: min(300, crop.shape[0]), : min(420, crop.shape[1])] = \
            crop[:300, :420]
        tiles.append(canvas)
    if not tiles:
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows_img = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{filename}.jpg"
    cv2.imwrite(str(path), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("  核对图:", path)


def main() -> int:
    parser = argparse.ArgumentParser(description="标注审计：找标错/标重的目标")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default="data/audit")
    parser.add_argument("--model", default="", help="可选：用该模型对照标注")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    data_root = Path(args.data)
    out_dir = Path(args.out)
    if not data_root.exists():
        print("数据集不存在:", data_root)
        return 1

    model = None
    model_names = None
    if args.model:
        from ultralytics import YOLO

        model = YOLO(args.model)
        if args.device:
            os.environ.setdefault("YOLO_DEVICE", args.device)
        model_names = [model.names[i] for i in range(len(model.names))]
        print("模型类别:", model.names)

    rows: list[dict] = []
    for label_name, frame_name in SET_PAIRS.items():
        label_dir = data_root / label_name
        frame_dir = data_root / frame_name
        if not label_dir.exists() or not frame_dir.exists():
            continue
        found = audit_set(label_dir, frame_dir, model, model_names)
        print(f"{label_name}: {len(found)} 条可疑")
        rows.extend(found)

    if not rows:
        print("没有发现可疑标注")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "suspects.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["reason", "set", "frame", "class", "bbox", "size", "note"]
        )
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["reason"]] = counts.get(row["reason"], 0) + 1
    print("\n按原因统计:", counts)
    print("清单:", csv_path)

    combos: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        combos.setdefault((row["reason"], row["set"]), []).append(row)
    for (reason, set_name), items in sorted(combos.items()):
        render_sheet(items, data_root, out_dir, f"{reason}_{set_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
