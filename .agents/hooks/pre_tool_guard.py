"""PreToolUse lifecycle hook guarding private files and destructive shell operations.

Follows the Antigravity `PreToolUse` JSON stdin/stdout contract (`camelCase` keys):
- Input: `{"toolCall": {"name": "run_command", "args": {"CommandLine": "..."}}, ...}`
- Output: `{"decision": "allow"}` or `{"decision": "deny", "reason": "..."}`
"""

from __future__ import annotations

import json
import re
import sys

PROTECTED_FILES = (
    "job.md",
    "SHOWCASE_PLAN.md",
    "PORTFOLIO_SHOWCASE_PLAYBOOK.md",
    "PROJECT_INSPECTION_REPORT.md",
    ".env",
)
DESTRUCTIVE_GIT_PATTERNS = (
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+push\s+.*--force\b",
    r"\bgit\s+clean\s+-[a-zA-Z]*f",
)


def evaluate_command(command_line: str) -> tuple[str, str | None]:
    for pat in DESTRUCTIVE_GIT_PATTERNS:
        if re.search(pat, command_line):
            return (
                "deny",
                f"Blocked destructive git command matching `{pat}`. Ask the user explicitly first.",
            )

    if re.search(r"\bgit\s+add\b", command_line) and "-f" in command_line:
        for protected in PROTECTED_FILES:
            if protected in command_line:
                return (
                    "deny",
                    f"Blocked force-staging private gitignored file `{protected}`.",
                )
    return ("allow", None)


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"decision": "allow"}))
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print(json.dumps({"decision": "allow"}))
        return 0

    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or "")
    decision, reason = evaluate_command(cmd)
    out: dict[str, object] = {"decision": decision}
    if reason is not None:
        out["reason"] = reason
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
