"""Tests for JamMate's `.agents/` hooks, AST safety scripts, and local MCP server."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pre_tool_guard_blocks_destructive_git_and_private_force_add() -> None:
    guard = _load_mod("_pre_tool_guard", ".agents/hooks/pre_tool_guard.py")
    assert guard.evaluate_command("uv run pytest") == ("allow", None)

    decision, reason = guard.evaluate_command("git reset --hard HEAD~1")
    assert decision == "deny"
    assert reason is not None

    decision2, reason2 = guard.evaluate_command("git add -f job.md")
    assert decision2 == "deny"
    assert reason2 is not None and "job.md" in reason2


def test_post_edit_hook_emits_valid_json_stdout() -> None:
    hook_path = REPO_ROOT / ".agents" / "hooks" / "post_edit_check.py"
    payload = {
        "toolCall": {
            "name": "edit_file",
            "args": {"Path": str(REPO_ROOT / "src" / "jammate" / "config.py")},
        }
    }
    proc = subprocess.run(
        [sys.executable, str(hook_path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == {}
    assert proc.stderr == ""


def test_jammate_mcp_server_initialize_list_and_call_tools() -> None:
    mcp = _load_mod("_jammate_mcp", "tools/mcp/jammate_mcp.py")

    init_resp = mcp.handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "jammate-dev"

    # Notification returns None
    assert mcp.handle_rpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = mcp.handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {
        "inspect_audio_wav",
        "analyze_riff_timeline",
        "audit_realtime_callback",
        "evaluate_jam_render",
    }

    inspect_resp = mcp.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "inspect_audio_wav",
                "arguments": {"path": "tests/data/guitar_riff_e2_g2_a2_120bpm.wav"},
            },
        }
    )
    assert inspect_resp is not None
    assert inspect_resp["result"]["isError"] is False
    wav_info = json.loads(inspect_resp["result"]["content"][0]["text"])
    assert wav_info["sample_rate_hz"] == 48_000
    assert wav_info["duration_seconds"] > 15.0

    audit_resp = mcp.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "audit_realtime_callback", "arguments": {"blocks": 128}},
        }
    )
    assert audit_resp is not None
    assert audit_resp["result"]["isError"] is False
    audit_info = json.loads(audit_resp["result"]["content"][0]["text"])
    assert audit_info["ok"] is True
    assert audit_info["violations"] == []
