"""Automated architectural DAG, real-time callback AST, and `.agents/` integrity tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_layered_architecture_dag_and_test_determinism() -> None:
    arch = _load_script(
        "_arch_gate", ".agents/skills/pre-review-gate/scripts/check_architecture.py"
    )
    violations = arch.check_repository(REPO_ROOT)
    assert violations == [], f"Architecture violations: {violations}"


def test_realtime_callback_ast_has_zero_allocations_locks_or_logging() -> None:
    rt = _load_script(
        "_rt_safety", ".agents/skills/realtime-audio-audit/scripts/audit_realtime_safety.py"
    )
    violations = rt.audit_callback_ast(REPO_ROOT)
    assert violations == [], f"Realtime callback violations: {violations}"


def test_gemini_agents_hierarchy_and_skills_respect_context_contracts() -> None:
    gemini_md = REPO_ROOT / "GEMINI.md"
    agents_md = REPO_ROOT / "AGENTS.md"
    assert gemini_md.is_file()
    assert agents_md.exists()
    # Canonical symlink guarantees zero duplicate rule injection in Antigravity
    assert agents_md.resolve() == gemini_md.resolve()
    # Stay comfortably under the 24,000-byte per-file rule truncation cap
    assert gemini_md.stat().st_size < 16_000

    expected_subpackages = ("audio", "analysis", "music", "drums", "ai", "midi", "native", "ui")
    for sub in expected_subpackages:
        sub_agents = REPO_ROOT / "src" / "jammate" / sub / "AGENTS.md"
        assert sub_agents.is_file(), f"Missing module AGENTS.md: {sub_agents}"
        assert sub_agents.stat().st_size > 200

    skills_root = REPO_ROOT / ".agents" / "skills"
    skill_files = sorted(skills_root.glob("*/SKILL.md"))
    assert len(skill_files) >= 4
    for skill_md in skill_files:
        text = skill_md.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{skill_md} missing YAML frontmatter"
        assert "\nname:" in text or text.startswith("---\nname:")
        assert "\ndescription:" in text
