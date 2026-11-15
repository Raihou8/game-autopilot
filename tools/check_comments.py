"""检查源码里是否还有未中文化的注释和文档字符串。

用法：
  python tools/check_comments.py src
  python tools/check_comments.py tools
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

IDENTIFIER = re.compile(r"[A-Za-z]{2,}")
CJK = re.compile(r"[\u4e00-\u9fff]")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "src")
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                doc = ast.get_docstring(node, clean=False)
                if doc and IDENTIFIER.search(doc) and not CJK.search(doc):
                    first = doc.strip().splitlines()[0]
                    print(f"{path}:{getattr(node, 'lineno', 1)} 文档 {first[:90]}")
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type != tokenize.COMMENT:
                continue
            comment = token.string
            if (
                IDENTIFIER.search(comment)
                and not CJK.search(comment)
                and "noqa" not in comment
            ):
                print(f"{path}:{token.start[0]} 注释 {comment.strip()[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
