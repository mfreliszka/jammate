"""PostToolUse lifecycle hook running fast AST architecture verification on Python edits.

Follows the Antigravity `PostToolUse` JSON stdin/stdout contract:
- Input: `{"toolCall": {"name": "edit_file"|"write_file", "args": {"Path": "..."}}, ...}`
- Output: `{}` (exits 0; logs violations to stderr if detected).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_SCRIPT = (
    REPO_ROOT / ".agents" / "skills" / "pre-review-gate" / "scripts" / "check_architecture.py"
)


def main() -> int:
    raw = sys.stdin.read().strip()
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {}
        tool_call = payload.get("toolCall") or {}
        args = tool_call.get("args") or {}
        edited_path = str(args.get("Path") or "")
        if edited_path.endswith(".py") and ARCH_SCRIPT.is_file():
            spec = importlib.util.spec_from_file_location("_check_arch", ARCH_SCRIPT)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["_check_arch"] = mod
                spec.loader.exec_module(mod)
                violations = mod.check_repository(REPO_ROOT)
                for v in violations:
                    print(f"[architecture-hook] {v.file}:{v.line}: {v.detail}", file=sys.stderr)

    print("{}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
