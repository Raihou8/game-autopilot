from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from ...core.logging import LOGGER_NAME

DEFAULT_PATH = "data/character_runs.json"


class DailyCharacterLog:
    """记录今天已经刷过的角色；身份用 OCR 角色名，不用坐标。"""

    def __init__(self, path: str = DEFAULT_PATH, today: Optional[str] = None, log=None):
        self.path = Path(path)
        self._today = today or date.today().isoformat()
        self._entries: list[dict] = []
        self.log = log or logging.getLogger(LOGGER_NAME)
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except Exception as error:
            self.log.warning("已刷角色记录读取失败（按空处理）：%s", error)
            return
        if not isinstance(data, dict) or data.get("date") != self._today:
            old = data.get("date") if isinstance(data, dict) else data
            self.log.info("已刷角色记录不是今天的（%s），按空重置", old)
            return
        self._entries = [entry for entry in data.get("farmed", []) if isinstance(entry, dict)]

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(
                    {"date": self._today, "farmed": self._entries},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as error:
            self.log.warning("已刷角色记录写入失败：%s", error)

    @staticmethod
    def _same(entry: dict, name: str) -> bool:
        saved = (entry.get("name") or "").strip()
        current = (name or "").strip()
        return bool(saved) and bool(current) and saved == current

    def is_farmed(self, position, name: str = "") -> bool:
        return any(self._same(entry, name) for entry in self._entries)

    def mark_farmed(self, position, name: str = "", note: str = "") -> bool:
        if self.is_farmed(position, name):
            return False
        self._entries.append(
            {
                "name": name or "",
                "position": [int(position[0]), int(position[1])] if position else None,
                "note": note,
                "time": datetime.now().strftime("%H:%M:%S"),
            }
        )
        self._save()
        self.log.info("记录今日已刷角色：%s %s", name or "未知名字", note or (position or ""))
        return True

    def count(self) -> int:
        return len(self._entries)

    def summary(self) -> str:
        if not self._entries:
            return "今天还没有已刷角色记录"
        names = [entry.get("name") or str(entry.get("position")) for entry in self._entries]
        return f"今天已刷 {len(names)} 个角色：" + "、".join(names)
